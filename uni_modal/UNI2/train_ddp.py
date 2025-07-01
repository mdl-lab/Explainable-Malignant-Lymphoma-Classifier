import os
import sys

sys.path.append('../../modules')
import torch
import torch.nn as nn
import torch.optim as optim
from network import UNI2ADMIL

try:
    from image_dataset import create_dataset, create_dataloaders
except:
    from ...modules.image_dataset import create_dataset, create_dataloaders

from sklearn.metrics import accuracy_score, f1_score, recall_score
from tqdm import tqdm
import argparse
import csv
import time
import numpy as np
from glob import glob
from natsort import natsorted

# Distributed Data Parallel (DDP) imports
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


def train(model, train_loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    # Hide progress bar for non-zero ranks
    for bag_embeddings, labels, slide_id_list in tqdm(
            train_loader, desc=f'Epoch {epoch + 1}/Training',
            disable=(dist.get_rank() != 0)):
        bag_embeddings = bag_embeddings.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        Y_logits, Y_prob, _ = model(bag_embeddings)
        loss = criterion(Y_logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = Y_prob.argmax(dim=1)
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    # ===== Aggregate results across all ranks =====
    total_loss_tensor = torch.tensor(total_loss, device=device)
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    length_tensor = torch.tensor(len(all_preds), device=device)
    dist.all_reduce(length_tensor, op=dist.ReduceOp.SUM)

    # Here, we simply use rank 0's metrics.
    avg_loss = (total_loss_tensor.item() / dist.get_world_size()) / len(train_loader)
    accuracy = accuracy_score(all_labels, all_preds) if len(all_preds) > 0 else 0.0
    f1 = f1_score(all_labels, all_preds, average='weighted') if len(all_preds) > 0 else 0.0
    recalls = recall_score(all_labels, all_preds, average=None) if len(all_preds) > 0 else [0.0]

    # Logging is performed only on rank 0 (e.g., via CSV or other means).
    if dist.get_rank() == 0:
        print(f"Epoch {epoch + 1} Training - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
    return avg_loss, accuracy, f1, recalls


def validate(model, val_loader, criterion, device, epoch):
    model.eval()
    total_loss = 0
    tmp_all_labels = []
    tmp_all_preds = []
    all_logits = []
    slide_list = []
    labels_dict = {}

    with torch.no_grad():
        for bag_embeddings, labels, slide_id_batch in tqdm(
                val_loader, desc=f"Epoch {epoch + 1}/Validation", disable=(dist.get_rank() != 0)):
            bag_embeddings = bag_embeddings.to(device)
            labels = labels.to(device)

            Y_logits, Y_prob, _ = model(bag_embeddings)
            loss = criterion(Y_logits, labels)

            total_loss += loss.item()
            pred = Y_prob.argmax(dim=1)
            all_logits.extend(Y_logits.cpu().numpy())
            slide_list.extend(slide_id_batch)
            bag_labels = labels.cpu().numpy()
            tmp_all_preds.extend(pred.cpu().numpy())
            tmp_all_labels.extend(bag_labels)
            for i in range(len(slide_id_batch)):
                slide_id = slide_id_batch[i]
                if slide_id not in labels_dict:
                    labels_dict[slide_id] = bag_labels[i]

    avg_loss = total_loss / len(val_loader)
    bag_accuracy = accuracy_score(tmp_all_labels, tmp_all_preds)
    bag_f1 = f1_score(tmp_all_labels, tmp_all_preds, average='weighted')
    bag_recall = recall_score(tmp_all_labels, tmp_all_preds, average=None)

    # Compute slide-level predictions by summing logits over patches per slide.
    all_labels = []
    all_preds = []
    for slide_id in slide_list:
        all_labels.append(labels_dict[slide_id])
        logits = [all_logits[i] for i in range(len(all_logits)) if slide_list[i] == slide_id]
        logits = np.array(logits)
        pred = np.argmax(np.sum(logits, axis=0))
        all_preds.append(pred)

    accuracy_slide = accuracy_score(all_labels, all_preds)
    f1_slide = f1_score(all_labels, all_preds, average='weighted')
    recalls_slide = recall_score(all_labels, all_preds, average=None)

    if dist.get_rank() == 0:
        print(f"Epoch {epoch + 1} Validation - Loss: {avg_loss:.4f}, Slide Acc: {accuracy_slide:.4f}, Slide F1: {f1_slide:.4f}")
    return avg_loss, accuracy_slide, f1_slide, recalls_slide, bag_accuracy, bag_f1, bag_recall


def get_trained_model_path(MODEL_OUTPUT_DIR, seed=0):
    model_path_list = glob(os.path.join(MODEL_OUTPUT_DIR, f'model_seed_{seed}_epoch_*.pth'))
    if len(model_path_list) == 0:
        return None, 0
    model_path_list = natsorted(model_path_list)
    model_path = model_path_list[-1]
    last_epoch = int(model_path.split('_')[-1].split('.')[0])
    print(f'Loaded model from {model_path}')
    return model_path, last_epoch


def main_ddp(rank, world_size=10, seed=0):
    # ===== Initialize DDP =====
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29501'
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    # Assign rank as GPU ID
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # Set seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    UNI2_EMBS_DIR = '/path/to/UNI2_embeddings/'
    MODEL_OUTPUT_DIR = '/path/to/models/'
    LOG_OUTPUT_DIR = '/path/to/logs/'
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_OUTPUT_DIR, exist_ok=True)
    NUM_CLASSES = 3
    LEARNING_RATE = 1e-3
    BATCH_SIZE = 32
    BAG_SIZE = 50
    NUM_EPOCHS = 10
    NUM_WORKERS = 4
    CNN_OUTPUT_DIM = 256
    L = CNN_OUTPUT_DIM
    DROPOUT_RATE = 0.5
    CELL_NUM_THRESHOLD = 100
    EXCLUDE_EDGE_TISSUE = True

    # Initialize logging (e.g., CSV) on rank 0
    csv_filename = os.path.join(LOG_OUTPUT_DIR, f'training_log_seed_{seed}.csv')
    if dist.get_rank() == 0 and get_trained_model_path(MODEL_OUTPUT_DIR, seed)[0] is None:
        with open(csv_filename, 'w', newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(['Epoch', 'Train Loss', 'Train Accuracy', 'Train F1', 'Train Recalls',
                                'Val Loss', 'Val Accuracy', 'Val F1', 'Val Recalls',
                                'Bag-level Val Accuracy', 'Bag-level Val F1', 'Bag-level Val Recalls',
                                'Learning Rate'])

    model_path, last_epoch = get_trained_model_path(MODEL_OUTPUT_DIR, seed)

    # ===== Create model =====
    model = UNI2ADMIL(
        cnn_output_dim=CNN_OUTPUT_DIM,
        L=L,
        num_classes=NUM_CLASSES,
        pre_embedding_input=True,
        dropout=DROPOUT_RATE
    ).to(device)
    image_transform = model.uni2_model.transform
    if model_path is not None:
        model.load_state_dict(torch.load(model_path))

    # ===== Create dataset =====
    train_dataset, val_dataset = create_dataset(
        bag_size=BAG_SIZE,
        seed=seed, exclude_edge_tissue=EXCLUDE_EDGE_TISSUE, cell_num_threshold=CELL_NUM_THRESHOLD,
        cross_validation=True, transform=image_transform,
        use_uni2_embedding_cache=True, uni2_embedding_cache_dir=UNI2_EMBS_DIR,
    )

    from torch.utils.data import DataLoader
    torch.manual_seed(seed)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
                              num_workers=NUM_WORKERS, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, sampler=val_sampler,
                            num_workers=NUM_WORKERS, drop_last=False)

    # ===== Wrap model with DDP =====
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - 1, eta_min=1e-4)

    start_time = time.time()
    if dist.get_rank() == 0:
        print("Training started.")
    for epoch in range(last_epoch, NUM_EPOCHS):
        train_loader.sampler.set_epoch(epoch)
        val_loader.sampler.set_epoch(epoch)

        if dist.get_rank() == 0:
            print(f'Epoch {epoch + 1}/{NUM_EPOCHS}:')

        train_loss, train_acc, train_f1, train_recalls = train(model, train_loader, optimizer, criterion, device, epoch)
        val_loss, val_acc, val_f1, val_recalls, val_bag_accuracy, val_bag_f1, val_bag_recall = validate(
            model, val_loader, criterion, device, epoch
        )

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        if dist.get_rank() == 0:
            with open(csv_filename, 'a', newline='') as csvfile:
                csvwriter = csv.writer(csvfile)
                csvwriter.writerow([epoch + 1, train_loss, train_acc, train_f1, ','.join(map(str, train_recalls)),
                                    val_loss, val_acc, val_f1, ','.join(map(str, val_recalls)),
                                    val_bag_accuracy, val_bag_f1, ','.join(map(str, val_bag_recall)),
                                    current_lr])
            print(f'Epoch {epoch + 1}/{NUM_EPOCHS}:')
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}')
            print(f'Train Recalls: {", ".join([f"{r:.4f}" for r in train_recalls])}')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}')
            print(f'Val Recalls: {", ".join([f"{r:.4f}" for r in val_recalls])}')
            print(f'Current Learning Rate: {current_lr}\n')

            torch.save(model.module.state_dict(),
                       os.path.join(MODEL_OUTPUT_DIR, f'model_seed_{seed}_epoch_{epoch}.pth'))

    if dist.get_rank() == 0:
        torch.save(model.module.state_dict(), os.path.join(MODEL_OUTPUT_DIR, f'final_model_seed_{seed}.pth'))
        print("Saved final model")

    end_time = time.time()
    elapsed_time = end_time - start_time
    elapsed_time_str = time.strftime('%H:%M:%S', time.gmtime(elapsed_time))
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

    world_size = 8
    mp.spawn(main_ddp, nprocs=world_size, args=(world_size, seed,))
