import os
import csv
from typing import Tuple, List, Union, Any

import numpy as np
import torch
from PIL import Image
import math
import openslide

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import pickle


# Construct a patch dataset from one slide
class ImageBagDataset(Dataset):
    """Helper class to transform a slide image into a set of patches wrapped in a PyTorch dataset."""

    def __init__(
            self,
            split,
            slide_path_root='/path/to/wsi',
            patch_size=512,
            coord_csv_dir_root='/path/to/cell_graph_instance_data/',
            random_seed=0,
            use_all_instance_for_test=False,
            bag_size=100,
            dataset_transform=None,
            level=0,
            return_coord=False,
            cell_num_threshold=None,
            exclude_edge_tissue=False,
            cross_validation=False,
            use_uni2_embedding_cache=False,
            uni2_embedding_cache_dir=None,
            return_for_extract_uni2_embedding=False,
            resize_size=224
    ) -> None:
        """
        Create a dataset for a given slide and extracted instance maps with desired patches.

        Args:
            split (str): Dataset split ('train' or 'test')
            slide_path_root (str): Root directory for slide files.
            patch_size (int): Patch size to extract from the slide.
            coord_csv_dir_root (str): Root directory for coordinate CSV files.
            random_seed (int): Random seed.
            use_all_instance_for_test (bool): Whether to use all instances during testing.
            bag_size (int): Number of patches in each bag.
            dataset_transform: Transformations to apply to the extracted patches.
            level (int): Level of the slide to extract patches.
            return_coord (bool): Whether to return coordinates.
            cell_num_threshold: Optional cell number threshold.
            exclude_edge_tissue (bool): Whether to exclude edge tissue.
            cross_validation (bool): Whether to use cross validation.
            use_uni2_embedding_cache (bool): If True, use cached uni2 embeddings.
            uni2_embedding_cache_dir (str): Directory for uni2 embedding caches.
            return_for_extract_uni2_embedding (bool): If True, return image and save path for uni2 embedding extraction.
            resize_size (int): Resize dimension for the patch (e.g., 224).
        """
        assert split in ['train', 'test'], f'Invalid split: {split}'
        # When use_uni2_embedding_cache is True, uni2_embedding_cache_dir must be specified.
        assert not (
                use_uni2_embedding_cache and uni2_embedding_cache_dir is None), 'uni2_embedding_cache_dir must be specified when use_uni2_embedding_cache is True'
        self.split = split
        self.random_seed = random_seed
        self.bag_num_per_slide = 30
        self.cell_num_threshold = cell_num_threshold
        self.exclude_edge_tissue = exclude_edge_tissue
        self.slide_path_root = slide_path_root
        self.use_all_instance_for_test = use_all_instance_for_test
        self.subtype_names = ['DLBCL', 'FL', 'Reactive']
        self.coord_csv_dir = os.path.join(coord_csv_dir_root, split)
        self.cross_validation = cross_validation
        self.use_uni2_embedding_cache = use_uni2_embedding_cache
        self.uni2_embedding_cache_dir = uni2_embedding_cache_dir
        if self.uni2_embedding_cache_dir is not None:
            os.makedirs(self.uni2_embedding_cache_dir, exist_ok=True)
        self.return_for_extract_uni2_embedding = return_for_extract_uni2_embedding
        self.slide_id_coord_to_uni2_embedding_base_path_dict = {}
        self.slide_id_coord_for_extract_uni2_embedding_list = []
        self.embedding_base_path_list = []
        self.resize_size = resize_size
        if dataset_transform is None:
            # Resize to (resize_size, resize_size) and convert to tensor.
            self.dataset_transform = transforms.Compose(
                [
                    transforms.Resize((self.resize_size, self.resize_size)),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.dataset_transform = dataset_transform
        self.level = level
        if self.level == 0:
            self.patch_size = patch_size
        elif self.level == 1:
            self.patch_size = patch_size // 4
        else:
            raise ValueError(f'Invalid level: {self.level}')

        self.bag_size = bag_size
        self.bag_list, self.slide_id_set = self._process_file_list()
        self.return_coord = return_coord
        # Ensure that uni2 embedding caches exist unless we are in extraction mode.
        assert self.return_for_extract_uni2_embedding or self.exist_all_uni2_embedding(), 'Some uni2 embedding caches do not exist'

    def _process_file_list(self):
        instance_slide_id_array = []
        instance_bag_idx_array = []
        instance_coord_array = []
        instance_subtype_id_array = []

        for subtype in self.subtype_names:
            subtype_idx = self.subtype_names.index(subtype)
            if self.exclude_edge_tissue:
                if self.cell_num_threshold is None:
                    instance_coord_csv = os.path.join(self.coord_csv_dir,
                                                      f'{subtype}_{"cv" if self.cross_validation else ""}{self.random_seed}_exclude_edge_instance_coords.csv')
                else:
                    instance_coord_csv = os.path.join(self.coord_csv_dir,
                                                      f'{subtype}_{"cv" if self.cross_validation else ""}{self.random_seed}_exclude_edge_thr{self.cell_num_threshold}_instance_coords_and_cellnum_and_edge.csv')
            else:
                if self.cell_num_threshold is None:
                    instance_coord_csv = os.path.join(self.coord_csv_dir,
                                                      f'{subtype}_{"cv" if self.cross_validation else ""}{self.random_seed}_instance_coords.csv')
                else:
                    instance_coord_csv = os.path.join(self.coord_csv_dir,
                                                      f'{subtype}_{"cv" if self.cross_validation else ""}{self.random_seed}_thr{self.cell_num_threshold}_instance_coords_and_cellnum_and_edge.csv')
            with open(instance_coord_csv, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if self.cell_num_threshold is None:
                        slide_id, bag_idx, x, y = row
                    else:
                        slide_id, bag_idx, x, y, _, _, _ = row
                    instance_slide_id_array.append(slide_id)
                    instance_bag_idx_array.append(int(bag_idx))
                    instance_coord_array.append([int(x), int(y)])
                    instance_subtype_id_array.append(subtype_idx)
        slide_id_set = list(set(instance_slide_id_array))
        instance_slide_id_array = np.array(instance_slide_id_array)
        instance_bag_idx_array = np.array(instance_bag_idx_array)
        instance_coord_array = np.array(instance_coord_array)
        instance_subtype_id_array = np.array(instance_subtype_id_array)

        if not self.use_all_instance_for_test:
            to_remain_idx_list = []
            for slide_id in slide_id_set:
                idx = np.where(instance_slide_id_array == slide_id)[0]
                bag_idx_list = np.unique(instance_bag_idx_array[idx])
                if len(bag_idx_list) > self.bag_num_per_slide:
                    bag_idx_list = bag_idx_list[:self.bag_num_per_slide]
                    for bag_idx in bag_idx_list:
                        to_remain_idx_list.extend(
                            np.where((instance_slide_id_array == slide_id) & (instance_bag_idx_array == bag_idx))[0])
                else:
                    to_remain_idx_list.extend(idx)
            to_remain_idx_list = np.array(to_remain_idx_list)
            instance_slide_id_array = instance_slide_id_array[to_remain_idx_list]
            instance_bag_idx_array = instance_bag_idx_array[to_remain_idx_list]
            instance_coord_array = instance_coord_array[to_remain_idx_list]
            instance_subtype_id_array = instance_subtype_id_array[to_remain_idx_list]

        bag_list = []
        # Group by bag_idx and append a tuple (slide_id, instance_coords, subtype_id)
        for bag_idx in tqdm(np.unique(instance_bag_idx_array), desc='Creating bags', disable=True):
            idx = np.where(instance_bag_idx_array == bag_idx)[0]
            num_instances = len(idx)
            assert self.bag_size == num_instances, f'bag_size: {self.bag_size}, num_instances: {num_instances}'
            bag_slide_id = instance_slide_id_array[idx]
            bag_instance_coord = instance_coord_array[idx]
            bag_subtype_id = instance_subtype_id_array[idx]
            assert np.all(
                bag_slide_id == instance_slide_id_array[idx]), f'{bag_slide_id}, {instance_slide_id_array[idx]}'
            bag_slide_id = bag_slide_id[0]
            assert np.all(
                bag_subtype_id == instance_subtype_id_array[idx]), f'{bag_subtype_id}, {instance_subtype_id_array[idx]}'
            bag_subtype_id = bag_subtype_id[0]
            bag_list.append((bag_slide_id, bag_instance_coord, bag_subtype_id))

        if self.use_uni2_embedding_cache:
            for bag in bag_list:
                slide_id, instance_coord_array, _ = bag
                for instance_coord in instance_coord_array:
                    base_path = f'{slide_id}_{instance_coord[0]}_{instance_coord[1]}.pt'
                    path = os.path.join(self.uni2_embedding_cache_dir, base_path)
                    if os.path.exists(path) and self.return_for_extract_uni2_embedding:
                        continue
                    else:
                        self.slide_id_coord_to_uni2_embedding_base_path_dict[
                            (slide_id, instance_coord[0], instance_coord[1])] = base_path
            self.slide_id_coord_for_extract_uni2_embedding_list = list(
                self.slide_id_coord_to_uni2_embedding_base_path_dict.keys())
            self.embedding_base_path_list = list(self.slide_id_coord_to_uni2_embedding_base_path_dict.values())
        return bag_list, slide_id_set

    def exist_all_uni2_embedding(self):
        not_exist_base_path_list = [base_path for base_path in self.embedding_base_path_list if
                                    not os.path.exists(os.path.join(self.uni2_embedding_cache_dir, base_path))]
        if len(not_exist_base_path_list) > 0:
            print(f'{len(not_exist_base_path_list)} uni2 embeddings do not exist')
            return False
        else:
            return True

    def get_for_extract_uni2_embedding(self, idx):
        slide_id, x, y = self.slide_id_coord_for_extract_uni2_embedding_list[idx]
        save_path = os.path.join(self.uni2_embedding_cache_dir, self.embedding_base_path_list[idx])
        svs = openslide.OpenSlide(os.path.join(self.slide_path_root, f'{slide_id}.svs'))
        instance_img = svs.read_region((x, y), self.level, (self.patch_size, self.patch_size)).convert('RGB')
        instance_img = self.dataset_transform(instance_img)
        return instance_img, save_path

    def __getitem__(self, idx: int):
        if self.return_for_extract_uni2_embedding:
            return self.get_for_extract_uni2_embedding(idx)

        bag = self.bag_list[idx]
        slide_id, instance_coord_array, subtype_id = bag
        if self.use_uni2_embedding_cache:
            instance_features = []
            for instance_coord in instance_coord_array:
                cache_file_path = os.path.join(self.uni2_embedding_cache_dir,
                                               f'{slide_id}_{instance_coord[0]}_{instance_coord[1]}.pt')
                assert os.path.exists(cache_file_path), f'{cache_file_path} does not exist'
                instance_features.append(torch.load(cache_file_path, map_location='cpu'))
            instance_features = torch.stack(instance_features)
            if self.return_coord:
                return instance_features, subtype_id, slide_id, torch.tensor(instance_coord_array)
            else:
                return instance_features, subtype_id, slide_id

        svs = openslide.OpenSlide(os.path.join(self.slide_path_root, f'{slide_id}.svs'))
        bag_imgs = torch.empty(len(instance_coord_array), 3, self.resize_size, self.resize_size, dtype=torch.float)
        for i, instance_coord in enumerate(instance_coord_array):
            instance_img = svs.read_region((instance_coord[0], instance_coord[1]), self.level,
                                           (self.patch_size, self.patch_size)).convert('RGB')
            instance_img = self.dataset_transform(instance_img)
            bag_imgs[i] = instance_img
        label = subtype_id
        if self.return_coord:
            return bag_imgs, label, slide_id, torch.tensor(instance_coord_array)
        else:
            return bag_imgs, label, slide_id

    def __len__(self) -> int:
        """Returns the length of the dataset."""
        if self.return_for_extract_uni2_embedding:
            return len(self.embedding_base_path_list)
        else:
            return len(self.bag_list)

    def print_dataset_spec(self):
        print(f'split: {self.split}')
        print('Number of bags:', len(self.bag_list))
        print('Bag size:', self.bag_size)
        print('Number of bags in each class:')
        for i in range(len(self.subtype_names)):
            print(self.subtype_names[i], ':', len([slide_id for slide_id, _, subtype in self.bag_list if subtype == i]))
        print('All bags:', len(self.bag_list))
        print('Number of slides in each class:')
        for i in range(len(self.subtype_names)):
            print(self.subtype_names[i], ':',
                  len(set([slide_id for slide_id, _, subtype in self.bag_list if subtype == i])))


def create_dataloaders(batch_size, num_workers, bag_size=50, seed=0, use_only_test=False,
                       use_all_instance_for_test=False, transform=None, level=0, return_coord=False, pin_memory=False,
                       exclude_edge_tissue=False, cell_num_threshold=None, cross_validation=False,
                       use_uni2_embedding_cache=False, uni2_embedding_cache_dir=None,
                       return_for_extract_uni2_embedding=False):
    train_loader = None
    if not use_only_test:
        train_dataset = ImageBagDataset(split='train', random_seed=seed, bag_size=bag_size, dataset_transform=transform,
                                        level=level, return_coord=return_coord, cell_num_threshold=cell_num_threshold,
                                        exclude_edge_tissue=exclude_edge_tissue,
                                        cross_validation=cross_validation,
                                        use_uni2_embedding_cache=use_uni2_embedding_cache,
                                        uni2_embedding_cache_dir=uni2_embedding_cache_dir,
                                        return_for_extract_uni2_embedding=return_for_extract_uni2_embedding)
        train_dataset.print_dataset_spec()
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                  pin_memory=pin_memory)

    test_dataset = ImageBagDataset(split='test', random_seed=seed if cross_validation else 0,
                                   bag_size=bag_size,
                                   use_all_instance_for_test=use_all_instance_for_test, dataset_transform=transform,
                                   level=level, return_coord=return_coord, cell_num_threshold=cell_num_threshold,
                                   exclude_edge_tissue=exclude_edge_tissue,
                                   cross_validation=cross_validation,
                                   use_uni2_embedding_cache=use_uni2_embedding_cache,
                                   uni2_embedding_cache_dir=uni2_embedding_cache_dir,
                                   return_for_extract_uni2_embedding=return_for_extract_uni2_embedding)
    test_dataset.print_dataset_spec()
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=pin_memory)

    return train_loader, test_loader


def create_dataset(bag_size=50, seed=0, use_only_test=False,
                   use_all_instance_for_test=False, transform=None, level=0, return_coord=False,
                   exclude_edge_tissue=False, cell_num_threshold=None, cross_validation=False,
                   use_uni2_embedding_cache=False, uni2_embedding_cache_dir=None,
                   return_for_extract_uni2_embedding=False, resize_size=224):
    train_dataset = None
    if not use_only_test:
        train_dataset = ImageBagDataset(split='train', random_seed=seed, bag_size=bag_size, dataset_transform=transform,
                                        level=level, return_coord=return_coord, cell_num_threshold=cell_num_threshold,
                                        exclude_edge_tissue=exclude_edge_tissue,
                                        cross_validation=cross_validation,
                                        use_uni2_embedding_cache=use_uni2_embedding_cache,
                                        uni2_embedding_cache_dir=uni2_embedding_cache_dir,
                                        return_for_extract_uni2_embedding=return_for_extract_uni2_embedding,
                                        resize_size=resize_size)
        train_dataset.print_dataset_spec()

    test_dataset = ImageBagDataset(split='test', random_seed=seed if cross_validation else 0,
                                   bag_size=bag_size,
                                   use_all_instance_for_test=use_all_instance_for_test, dataset_transform=transform,
                                   level=level, return_coord=return_coord, cell_num_threshold=cell_num_threshold,
                                   exclude_edge_tissue=exclude_edge_tissue,
                                   cross_validation=cross_validation,
                                   use_uni2_embedding_cache=use_uni2_embedding_cache,
                                   uni2_embedding_cache_dir=uni2_embedding_cache_dir,
                                   return_for_extract_uni2_embedding=return_for_extract_uni2_embedding,
                                   resize_size=resize_size)
    test_dataset.print_dataset_spec()

    return train_dataset, test_dataset
