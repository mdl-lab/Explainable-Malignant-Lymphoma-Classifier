import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from network import AdMGIL
from torch_geometric.loader import DataLoader

try:
    from graph_dataset import create_dataloaders, create_dataset
except:
    from ...modules.graph_dataset import create_dataloaders, create_dataset
from sklearn.metrics import accuracy_score, f1_score, recall_score
from tqdm import tqdm
import argparse
import csv
import time
import numpy as np

# Additional imports for distributed training
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


def train(model, train_loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for iter_idx, batch in enumerate(
            tqdm(train_loader, desc=f'Epoch {epoch + 1}/Training', disable=(dist.get_rank() != 0))):
        batch = batch.to(device)

        optimizer.zero_grad()

        Y_logits, Y_prob, _ = model(batch)
        loss = criterion(Y_logits, batch.bag_label)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = Y_prob.argmax(dim=1)
        all_preds.extend(pred.cpu().numpy().tolist())
        all_labels.extend(batch.bag_label.cpu().numpy().tolist())

    # Sum and average loss across ranks
    total_loss_tensor = torch.tensor(total_loss, device=device)
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    avg_loss = (total_loss_tensor.item() / dist.get_world_size()) / len(train_loader)

    # Gather predictions and labels from all ranks
    preds_list_gather = [None for _ in range(dist.get_world_size())]
    labels_list_gather = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(preds_list_gather, all_preds)
    dist.all_gather_object(labels_list_gather, all_labels)

    if dist.get_rank() == 0:
        gathered_preds = []
        for pl in preds_list_gather:
            gathered_preds.extend(pl)
        gathered_preds = np.array(gathered_preds)

        gathered_labels = []
        for ll in labels_list_gather:
            gathered_labels.extend(ll)
        gathered_labels = np.array(gathered_labels)

        # Compute metrics
        accuracy = accuracy_score(gathered_labels, gathered_preds)
        f1 = f1_score(gathered_labels, gathered_preds, average='weighted')
        recalls = recall_score(gathered_labels, gathered_preds, average=None)

        return avg_loss, accuracy, f1, recalls
    else:
        return avg_loss, 0.0, 0.0, [0.0]


def validate(model, val_loader, criterion, device, epoch):
    model.eval()
    total_loss = 0
    tmp_all_labels = []
    tmp_all_preds = []
    all_logits = []
    slide_list = []
    labels_dict = {}

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    with torch.no_grad():
        for iter_idx, batch in enumerate(
                tqdm(val_loader, desc=f"Epoch {epoch + 1}/Validation", disable=(rank != 0))):
            batch = batch.to(device)

            Y_logits, Y_prob, _ = model(batch)
            loss = criterion(Y_logits, batch.bag_label)

            total_loss += loss.item()
            pred = Y_prob.argmax(dim=1)
            all_logits.extend(Y_logits.cpu().numpy().tolist())
            slide_id_batch = batch.slide_id
            slide_list.extend(slide_id_batch)
            bag_labels = batch.bag_label.cpu().numpy().tolist()
            tmp_all_preds.extend(pred.cpu().numpy().tolist())
            tmp_all_labels.extend(bag_labels)

            for i, slide_id in enumerate(slide_id_batch):
                if slide_id not in labels_dict:
                    labels_dict[slide_id] = bag_labels[i]

    total_loss_tensor = torch.tensor(total_loss, device=device)
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    avg_loss = (total_loss_tensor.item() / world_size) / len(val_loader)

    preds_list_gather = [None for _ in range(world_size)]
    labels_list_gather = [None for _ in range(world_size)]
    logits_list_gather = [None for _ in range(world_size)]
    slide_list_gather = [None for _ in range(world_size)]
    labels_dict_gather = [None for _ in range(world_size)]

    dist.all_gather_object(preds_list_gather, tmp_all_preds)
    dist.all_gather_object(labels_list_gather, tmp_all_labels)
    dist.all_gather_object(logits_list_gather, all_logits)
    dist.all_gather_object(slide_list_gather, slide_list)
    dist.all_gather_object(labels_dict_gather, labels_dict)

    if rank == 0:
        gathered_preds = []
        for pl in preds_list_gather:
            gathered_preds.extend(pl)
        gathered_preds = np.array(gathered_preds)

        gathered_labels = []
        for ll in labels_list_gather:
            gathered_labels.extend(ll)
        gathered_labels = np.array(gathered_labels)

        full_slide_list = []
        for sl in slide_list_gather:
            full_slide_list.extend(sl)

        full_all_logits = []
        for al in logits_list_gather:
            full_all_logits.extend(al)

        full_labels_dict = {}
        for ld in labels_dict_gather:
            full_labels_dict.update(ld)

        # Aggregate predictions per slide
        slide_id_set = list(set(full_slide_list))
        all_labels_slide = []
        all_preds_slide = []

        for slide_id in slide_id_set:
            all_labels_slide.append(full_labels_dict[slide_id])
            slide_logits = [full_all_logits[i] for i in range(len(full_all_logits)) if full_slide_list[i] == slide_id]
            slide_logits = np.array(slide_logits)
            pred_slide = np.argmax(np.sum(slide_logits, axis=0))
            all_preds_slide.append(pred_slide)

        bag_accuracy = accuracy_score(gathered_labels, gathered_preds)
        bag_f1 = f1_score(gathered_labels, gathered_preds, average='weighted')
        bag_recall = recall_score(gathered_labels, gathered_preds, average=None)

        accuracy = accuracy_score(all_labels_slide, all_preds_slide)
        f1 = f1_score(all_labels_slide, all_preds_slide, average='weighted')
        recalls = recall_score(all_labels_slide, all_preds_slide, average=None)

        return avg_loss, accuracy, f1, recalls, bag_accuracy, bag_f1, bag_recall
    else:
        return avg_loss, 0.0, 0.0, [0.0], 0.0, 0.0, [0.0]


def main(device_id=0, seed=0, world_size=10):
    # Initialize DDP
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29503'
    dist.init_process_group(backend='nccl', rank=device_id, world_size=world_size)
    torch.cuda.set_device(device_id)
    device = torch.device(f'cuda:{device_id}')
    print(f"Initializing process rank {dist.get_rank()} on device {device_id}")

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    PATCH_SIZE = 512
    CELL_INPUT_DIM = 4
    GIN_HIDDEN_DIM = 64
    NUM_CLASSES = 3
    LEARNING_RATE = 1e-3
    MILESTONES = None
    BATCH_SIZE = 16
    BAG_SIZE = 50
    NUM_EPOCHS = 10
    NUM_WORKERS = 4
    NUM_GIN_LAYERS = 4
    GIN_OUTPUT_DIM = 256
    L = 256
    DROPOUT_RATE = 0.5

    # Set output directories using generic relative paths
    MODEL_OUTPUT_DIR = f'./model_output/GIN_TransAdMIL_{PATCH_SIZE}/model/'
    LOG_OUTPUT_DIR = f'./model_output/GIN_TransAdMIL_{PATCH_SIZE}/loss_eval_log/'

    if dist.get_rank() == 0:
        os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
        os.makedirs(LOG_OUTPUT_DIR, exist_ok=True)
        csv_filename = os.path.join(LOG_OUTPUT_DIR, f'training_log_seed_{seed}.csv')
        with open(csv_filename, 'w', newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(['Epoch', 'Train Loss', 'Train Accuracy', 'Train F1', 'Train Recalls',
                                'Val Loss', 'Val Accuracy', 'Val F1', 'Val Recalls',
                                'Bag-level Val Accuracy', 'Bag-level Val F1', 'Bag-level Val Recalls',
                                'Learning Rate'])
    print(f"Loading data on process rank {dist.get_rank()} on device {device_id}")
    # Prepare data loaders
    train_dataset, val_dataset, follow_batch = create_dataset(
        bag_size=BAG_SIZE,
        seed=seed,
        exclude_edge_tissue=True,
        cell_num_threshold=100,
        use_all_instance_for_test=True,
        cross_validation=True,
    )

    torch.manual_seed(seed)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=device_id, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=device_id, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
        num_workers=NUM_WORKERS, drop_last=True, follow_batch=follow_batch
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, sampler=val_sampler,
        num_workers=NUM_WORKERS, drop_last=False, follow_batch=follow_batch
    )
    print(f"Initializing model on process rank {dist.get_rank()} on device {device_id}")
    model = AdMGIL(
        cell_input_dim=CELL_INPUT_DIM,
        gin_hidden_dim=GIN_HIDDEN_DIM,
        gin_output_dim=GIN_OUTPUT_DIM,
        num_layers=NUM_GIN_LAYERS,
        L=L,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT_RATE
    ).to(device)
    print(f"Wrapping model in DDP on process rank {dist.get_rank()} on device {device_id}")
    model = DDP(model, device_ids=[device_id])

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - 1, eta_min=1e-4)

    print(f"Starting training on process rank {dist.get_rank()} on device {device_id}")
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        # Set epoch for sampler in DDP
        train_loader.sampler.set_epoch(epoch)

        if dist.get_rank() == 0:
            print(f'Epoch {epoch + 1}/{NUM_EPOCHS}:')

        train_loss, train_acc, train_f1, train_recalls = train(model, train_loader, optimizer, criterion, device, epoch)
        val_loss, val_acc, val_f1, val_recalls, val_bag_accuracy, val_bag_f1, val_bag_recall = validate(
            model, val_loader, criterion, device, epoch)

        if dist.get_rank() == 0:
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}')
            print(f'Train Recalls: {", ".join([f"{r:.4f}" for r in train_recalls])}')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}')
            print(f'Val Recalls: {", ".join([f"{r:.4f}" for r in val_recalls])}')
            print()

            # On final epoch, print summary
            if epoch == NUM_EPOCHS - 1:
                last_time = time.time()
                elapsed_time_str = time.strftime('%H:%M:%S', time.gmtime(last_time - start_time))
                print(f"Training finished for seed {seed}.\n"
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}\n"
                      f"Train Recalls: {', '.join([f'{r:.4f}' for r in train_recalls])}\n"
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}\n"
                      f"Val Recalls: {', '.join([f'{r:.4f}' for r in val_recalls])}\n"
                      f"Elapsed time: {elapsed_time_str}"
                )

            csv_filename = os.path.join(LOG_OUTPUT_DIR, f'training_log_seed_{seed}.csv')
            with open(csv_filename, 'a', newline='') as csvfile:
                csvwriter = csv.writer(csvfile)
                csvwriter.writerow([
                    epoch + 1,
                    train_loss,
                    train_acc,
                    train_f1,
                    ','.join(map(str, train_recalls)),
                    val_loss,
                    val_acc,
                    val_f1,
                    ','.join(map(str, val_recalls)),
                    val_bag_accuracy,
                    val_bag_f1,
                    ','.join(map(str, val_bag_recall)),
                    optimizer.param_groups[0]['lr']
                ])

            torch.save(model.module.state_dict(),
                       os.path.join(MODEL_OUTPUT_DIR, f'model_seed_{seed}_epoch_{epoch}.pth'))
        scheduler.step()

    if dist.get_rank() == 0:
        torch.save(model.module.state_dict(), os.path.join(MODEL_OUTPUT_DIR, f'final_model_seed_{seed}.pth'))
        print("Saved final model")

    end_time = time.time()
    elapsed_time_str = time.strftime('%H:%M:%S', time.gmtime(end_time - start_time))
    if dist.get_rank() == 0:
        print(f'Elapsed time: {elapsed_time_str}, for seed {seed}')

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--seed', type=int, default=0, help='Random seed')
    args = parser.parse_args()
    seed = args.seed
    use_num_gpus = 8

    # Spawn DDP processes using 8 GPUs
    mp.spawn(main, nprocs=use_num_gpus, args=(seed, use_num_gpus))
