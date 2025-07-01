import os
import sys

sys.path.append('../../modules')
import torch
import torch.nn as nn
import torch.optim as optim
from network import UNI2ADMIL, UNI2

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


# Main function modified for DDP; rank (i.e., device ID) is passed as an argument.
def main_ddp(rank, world_size=10, use_ddp=False):
    # ===== Initialize DDP =====
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    # Set rank as GPU ID
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # Set random seed
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)

    # Replace with a generic path for UNI2 embeddings
    UNI2_EMBS_DIR = '/path/to/UNI2_embeddings/'
    os.makedirs(UNI2_EMBS_DIR, exist_ok=True)
    NUM_CLASSES = 3
    LEARNING_RATE = 1e-3
    BATCH_SIZE = 32
    BAG_SIZE = 50
    NUM_EPOCHS = 10
    NUM_WORKERS = 6
    CNN_OUTPUT_DIM = 512
    L = CNN_OUTPUT_DIM
    DROPOUT_RATE = 0.5
    CELL_NUM_THRESHOLD = 100
    EXCLUDE_EDGE_TISSUE = True

    # If using DDP, use a list of seeds; otherwise, use the rank as seed.
    if use_ddp:
        seed_list = [0, 1, 2, 3, 4]
    else:
        seed_list = [rank]

    # ===== Create model =====
    model = UNI2().to(device)
    # Freeze all model parameters.
    for param in model.parameters():
        param.requires_grad = False
    image_transform = model.transform

    # ===== Wrap model for DDP if needed =====
    # Uncomment the following line to wrap the model with DDP.
    # model = DDP(model, device_ids=[rank])
    model.eval()

    # ===== Loop over seeds =====
    for seed in tqdm(seed_list, desc='Seed Loop'):
        start_time = time.time()
        # ===== Create dataset =====
        # For DDP, use DistributedSampler to split the dataset across ranks.
        if use_ddp:
            train_dataset, val_dataset = create_dataset(
                seed=seed,
                bag_size=BAG_SIZE,
                exclude_edge_tissue=EXCLUDE_EDGE_TISSUE, cell_num_threshold=CELL_NUM_THRESHOLD,
                cross_validation=True, transform=image_transform, use_all_instance_for_test=True,
                use_uni2_embedding_cache=True,
                uni2_embedding_cache_dir=UNI2_EMBS_DIR, return_for_extract_uni2_embedding=True
            )

            # Set DistributedSampler for each dataset.
            from torch.utils.data import DataLoader
            torch.manual_seed(seed)
            train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
            val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
                                      num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
            val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, sampler=val_sampler,
                                    num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)
        else:
            try:
                train_loader, val_loader = create_dataloaders(
                    seed=seed,
                    bag_size=BAG_SIZE,
                    exclude_edge_tissue=EXCLUDE_EDGE_TISSUE, cell_num_threshold=CELL_NUM_THRESHOLD,
                    cross_validation=True, transform=image_transform, use_all_instance_for_test=True,
                    use_uni2_embedding_cache=True,
                    uni2_embedding_cache_dir=UNI2_EMBS_DIR, return_for_extract_uni2_embedding=True,
                    batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
                )
            except:
                print(f"[Warning] Seed={seed} is skipped.")
                break

        # ===== Start extraction =====
        with torch.no_grad():
            for split_name, loader in [('train', train_loader), ('val', val_loader)]:
                print(f'----------------- {split_name}, seed={seed} -----------------')
                for img_batch, save_paths in tqdm(loader, desc=f'Extracting UNI2 Embeddings ({split_name})',
                                                  disable=(rank != 0)):
                    img_batch = img_batch.to(device)
                    # Forward pass to obtain embeddings
                    embeddings = model(img_batch, return_before_fc=True)
                    embeddings = embeddings.cpu()
                    # Save embeddings to file
                    for emb, path in zip(embeddings, save_paths):
                        torch.save(emb, path)

        end_time = time.time()
        elapsed_time = end_time - start_time
        elapsed_time_str = time.strftime('%H:%M:%S', time.gmtime(elapsed_time))
        print(f'Elapsed Time: {elapsed_time_str}')

    dist.barrier()
    dist.destroy_process_group()


# Launch processes using mp.spawn; here we use world_size processes.
if __name__ == '__main__':
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--ddp', action='store_true', help='Use DistributedDataParallel')
    args = parser.parse_args()
    use_ddp = args.ddp

    # Spawn processes; set world_size (e.g., 5 processes)
    world_size = 5
    mp.spawn(main_ddp, nprocs=world_size, args=(world_size, use_ddp))
