import os
import torch
import numpy as np
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
from torchvision import transforms
from tqdm import tqdm
import openslide
from graph_dataset import GraphInstanceData
import pickle


class ImageGraphInstanceDataset(Dataset):
    def __init__(self, root, split='train', transform=None, pre_transform=None,
                 use_all_instance_for_test=False, use_cell_details=False,
                 use_edge_weight=False,
                 use_edge_attr=False,
                 edge_weight_epsilon=1e-3,
                 edge_max_distance=60,
                 bag_size=128, rand_seed=0,
                 instance_size=512,
                 slide_path_root='/path/to/wsi',  # Changed from local path to generic placeholder
                 dataset_transform=None, resize_size=224, level=0,
                 cell_num_threshold=None,
                 exclude_edge_tissue=False
                 ):
        # Basic settings for instance size and bag parameters
        self.instance_size = instance_size
        self.bag_num_per_slide = 30
        self.bag_size = bag_size
        self.split = split
        self.graph_type = 'radius_60'
        self.subtype_names = ['DLBCL', 'FL', 'Reactive']
        self.use_all_instance_for_test = use_all_instance_for_test
        self.use_cell_details = use_cell_details
        self.use_edge_weight = use_edge_weight
        self.use_edge_attr = use_edge_attr
        if self.use_edge_weight and self.use_edge_attr:
            raise ValueError('Both use_edge_weight and use_edge_attr are True')
        self.edge_weight_epsilon = edge_weight_epsilon
        self.edge_max_distance = edge_max_distance

        # Set dataset root directory for the given split
        self.root = os.path.join(root, split)
        self.cell_num_threshold = cell_num_threshold
        self.slide_to_filename_to_cell_num_dict = None
        self.exclude_edge_tissue = exclude_edge_tissue

        # Use generic filenames for cell count pkl (local details removed)
        self.cell_num_pkl_path = os.path.join(root,
                                              'slide_id_to_filename_to_cell_num_exclude_edge_tissue.pkl'
                                              if self.exclude_edge_tissue else 'slide_id_to_filename_to_cell_num.pkl')
        if self.cell_num_threshold is not None:
            with open(self.cell_num_pkl_path, 'rb') as f:
                self.slide_to_filename_to_cell_num_dict = pickle.load(f)

        # Set the slide path root to a generic placeholder
        self.slide_path_root = slide_path_root
        self.resize_size = resize_size
        self.level = level
        if self.level == 0:
            self.patch_size = instance_size
        elif self.level == 1:
            self.patch_size = instance_size // 4
        else:
            raise ValueError(f'Invalid level: {self.level}')

        if dataset_transform is None:
            # Convert to a tensor resized to (resize_size x resize_size)
            self.dataset_transform = transforms.Compose(
                [
                    transforms.Resize((self.resize_size, self.resize_size)),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.dataset_transform = dataset_transform

        self.slide_id_to_subtype = {}
        self.bag_list = []
        self.rand_seed = rand_seed
        self._process_file_list()

        super(ImageGraphInstanceDataset, self).__init__(self.root, transform, pre_transform)

    def _process_file_list(self):
        # Collect valid slide instances and slide IDs per subtype
        valid_slide_instances = {}
        subtype_to_slide_ids = {}  # Keep slide IDs for each subtype

        # 1. Collect slide IDs for each subtype
        for subtype_id, subtype_name in enumerate(self.subtype_names):
            tmp_slide_id_subtype_pair_list = []
            if self.exclude_edge_tissue:
                file_names_list = os.listdir(os.path.join(self.root, subtype_name))
                # Keep only files ending with '.pt'
                file_names_list = [file_name for file_name in file_names_list if file_name.endswith('.pt')]
            else:
                # Recursively retrieve files under subtype directory using os.walk
                file_names_list = []
                for root_dir, _, files in os.walk(os.path.join(self.root, subtype_name)):
                    for file in files:
                        if file.endswith('.pt'):
                            file_names_list.append(file)

            for filename in file_names_list:
                slide_id = filename.split('_')[0]
                if self.cell_num_threshold is not None:
                    if self.slide_to_filename_to_cell_num_dict[slide_id][filename] < self.cell_num_threshold:
                        continue
                if slide_id not in valid_slide_instances:
                    valid_slide_instances[slide_id] = []
                valid_slide_instances[slide_id].append(filename)
                tmp_slide_id_subtype_pair_list.append((slide_id, subtype_id))

            # Collect slide IDs for each subtype
            slide_ids = list(set([slide_id for slide_id, _ in tmp_slide_id_subtype_pair_list]))
            subtype_to_slide_ids[subtype_id] = slide_ids

        # 2. Calculate the minimum number of slides among subtypes
        min_num_slides = min([len(slide_ids) for slide_ids in subtype_to_slide_ids.values()])

        # Sort slide IDs for each subtype
        for subtype_id, slide_ids in subtype_to_slide_ids.items():
            subtype_to_slide_ids[subtype_id] = sorted(slide_ids)

        # 3. Sample slides for each subtype using the minimum count
        sampled_slide_ids = {}
        for subtype_id, slide_ids in subtype_to_slide_ids.items():
            sampled_slide_ids[subtype_id] = slide_ids[:min_num_slides]

        for subtype_id, slide_ids in sampled_slide_ids.items():
            for slide_id in slide_ids:
                self.slide_id_to_subtype[slide_id] = subtype_id

        # 4. Retain only slides in the current split in valid_slide_instances
        valid_slide_instances = {slide_id: valid_slide_instances[slide_id] for slide_id in self.slide_id_to_subtype}

        if self.split == 'train':
            # For training, create bags by shuffling instances and ensuring bag_size is met
            for slide_id in self.slide_id_to_subtype.keys():
                all_instance = valid_slide_instances[slide_id]
                if not isinstance(all_instance, list):
                    all_instance = [all_instance]
                num_instance = len(all_instance)

                np.random.seed(self.rand_seed)
                np.random.shuffle(all_instance)

                if num_instance < self.bag_size:
                    num_add_instance = self.bag_size - num_instance
                    np.random.seed(self.rand_seed)
                    for _ in range(num_add_instance):
                        all_instance.append(all_instance[np.random.randint(num_instance)])
                    num_instance = len(all_instance)
                valid_slide_instances[slide_id] = []
                for i in range(self.bag_num_per_slide):
                    start_idx = i * self.bag_size
                    end_idx = (i + 1) * self.bag_size
                    if end_idx > num_instance:
                        break
                    valid_slide_instances[slide_id].append(all_instance[start_idx:end_idx])

            for slide_id, bag_list in valid_slide_instances.items():
                for bag in bag_list:
                    if not isinstance(bag, list):
                        continue
                    self.bag_list.append((bag, slide_id, self.slide_id_to_subtype[slide_id]))
        else:
            # For testing, process bags similarly without limiting to a fixed number per slide
            for slide_id in self.slide_id_to_subtype.keys():
                all_instance = valid_slide_instances[slide_id]
                num_instance = len(all_instance)
                np.random.seed(self.rand_seed)
                np.random.shuffle(all_instance)

                if num_instance < self.bag_size:
                    num_add_instance = self.bag_size - num_instance
                    np.random.seed(self.rand_seed)
                    for _ in range(num_add_instance):
                        all_instance.append(all_instance[np.random.randint(num_instance)])
                for bag_idx in range(len(all_instance) // self.bag_size):
                    if not self.use_all_instance_for_test and bag_idx == self.bag_num_per_slide:
                        break
                    start_idx = bag_idx * self.bag_size
                    end_idx = (bag_idx + 1) * self.bag_size
                    self.bag_list.append(
                        (all_instance[start_idx:end_idx], slide_id, self.slide_id_to_subtype[slide_id]))

        for bag, slide_id, subtype in self.bag_list:
            if bag is None or not bag:
                print(f'Invalid bag in slide {slide_id}, subtype {subtype}')
                exit()

    @property
    def processed_file_names(self):
        # Concatenate file names from valid_slide_instances
        return [filename for filenames, _, _ in self.bag_list for filename in filenames]

    def len(self):
        # Total number of bags
        return len(self.bag_list)

    def _transform_edge_weight(self, edge_weight):
        # Transform original edge weights from [0, 60] to the range [1+epsilon, epsilon]
        edge_weight = 1 - (edge_weight / self.edge_max_distance) + self.edge_weight_epsilon
        return edge_weight

    def get(self, bag_idx):
        try:
            bag, slide_id, subtype = self.bag_list[bag_idx]
            if not bag:
                raise ValueError(f'Bag is empty at bag_idx {bag_idx}, slide_id {slide_id}')
            x_list = []
            edge_index_list = []
            y_list = []
            pos_list = []
            cell_id_list = []
            bbox_list = []
            cell_to_instance_list = []
            instance_id_list = []
            instance_coord_list = []
            edge_weight_list = [] if self.use_edge_weight else None
            edge_attr_list = [] if self.use_edge_attr else None
            path_base_names = []

            svs = openslide.OpenSlide(os.path.join(self.slide_path_root, f'{slide_id}.svs'))
            bag_imgs = torch.empty(len(bag), 3, self.resize_size, self.resize_size, dtype=torch.float)
            # Process each instance in the bag, updating an increment to shift indices
            increment = 0
            for instance_idx, instance in enumerate(bag):
                data_path = os.path.join(self.root, self.subtype_names[subtype], instance)
                try:
                    data = torch.load(data_path)
                except Exception as e:
                    print(f'Error loading data from {data_path}: {e}')
                    exit()

                # Check for empty data.x
                if data.x is None or data.x.numel() == 0:
                    raise ValueError(
                        f'data.x is empty or None in instance {instance}, slide_id {slide_id}, subtype {subtype}')
                x_list.append(data.x)
                edge_index_list.append(data.edge_index + increment)
                if self.use_edge_weight:
                    edge_weight = data.edge_attr
                    edge_weight = self._transform_edge_weight(edge_weight)
                    edge_weight_list.append(edge_weight)
                if self.use_edge_attr:
                    edge_attr = data.edge_attr
                    edge_attr = self._transform_edge_attr(edge_attr)
                    edge_attr_list.append(edge_attr)
                if self.use_cell_details:
                    y_list.append(data.y)
                    pos_list.append(data.pos)
                    cell_id_list.append(data.cell_id + increment)
                    bbox_list.append(data.bbox)
                    instance_coord_list.append(data.instance_coord)
                # Append a tensor with the instance index for the length of data.x
                cell_to_instance_list.append(torch.tensor([instance_idx] * data.x.size(0)))
                instance_id_list.append(instance_idx)

                # Read patch image from slide using instance coordinates
                instance_img = svs.read_region((data.instance_coord[0], data.instance_coord[1]), self.level,
                                               (self.patch_size, self.patch_size)).convert('RGB')
                instance_img = self.dataset_transform(instance_img)
                bag_imgs[instance_idx] = instance_img
                path_base_names.append(os.path.basename(data_path))
                increment += data.x.size(0)
            if self.use_cell_details:
                return bag_imgs, GraphInstanceData(
                    x_list=x_list,
                    edge_index_list=edge_index_list,
                    cell_to_instance_list=cell_to_instance_list,
                    instance_id_list=instance_id_list,
                    slide_id=slide_id,
                    subtype=subtype,
                    bag_idx=bag_idx,
                    edge_weight_list=edge_weight_list,
                    y_list=y_list,
                    pos_list=pos_list,
                    cell_id_list=cell_id_list,
                    bbox_list=bbox_list,
                    instance_coord=instance_coord_list,
                    edge_attr_list=edge_attr_list,
                    path_base_names=path_base_names
                )
            else:
                return bag_imgs, GraphInstanceData(
                    x_list=x_list,
                    edge_index_list=edge_index_list,
                    cell_to_instance_list=cell_to_instance_list,
                    instance_id_list=instance_id_list,
                    slide_id=slide_id,
                    subtype=subtype,
                    bag_idx=bag_idx,
                    edge_weight_list=edge_weight_list,
                    edge_attr_list=edge_attr_list,
                    path_base_names=path_base_names
                )

        except Exception as e:
            print(f'Exception in get method at bag_idx {bag_idx}: {e}', flush=True)
            raise

    def print_dataset_spec(self):
        print(f'split: {self.split}')
        print('Number of bags:', len(self.bag_list))
        print('Bag size:', self.bag_size)
        print('Number of bags in each class:')
        for i in range(len(self.subtype_names)):
            print(self.subtype_names[i], ':', len([slide_id for _, slide_id, subtype in self.bag_list if subtype == i]))
        print('All bags:', len(self.bag_list))
        print('Number of slides in each class:')
        for i in range(len(self.subtype_names)):
            print(self.subtype_names[i], ':',
                  len(set([slide_id for _, slide_id, subtype in self.bag_list if subtype == i])))
        # print('All slides:', set([slide_id for _, slide_id, _ in self.bag_list]))


def create_dataloaders(batch_size, num_workers=4,
                       root='/path/to/cell_graph_instance_data', bag_size=100,
                       use_all_instance_for_test=False, use_only_test=False, use_cell_details=False, seed=0,
                       valid_batch_scale=1, use_edge_weight=False):
    if use_cell_details:
        follow_batch = ['x', 'edge_index', 'y', 'pos', 'cell_id', 'bbox', 'cell_to_instance', 'instance_idx',
                        'instance_coord', 'edge_weight']
    else:
        follow_batch = ['x', 'edge_index', 'y', 'cell_to_instance', 'instance_idx', 'edge_weight']

    if not use_only_test:
        train_dataset = ImageGraphInstanceDataset(root, split='train', bag_size=bag_size,
                                                  use_cell_details=use_cell_details,
                                                  rand_seed=seed, use_edge_weight=use_edge_weight)
        train_dataset.print_dataset_spec()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            follow_batch=follow_batch
        )
    test_dataset = ImageGraphInstanceDataset(root, split='test', bag_size=bag_size,
                                             use_all_instance_for_test=use_all_instance_for_test,
                                             use_cell_details=use_cell_details,
                                             rand_seed=0, use_edge_weight=use_edge_weight)  # Test rand_seed fixed to 0
    test_dataset.print_dataset_spec()

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * valid_batch_scale,
        shuffle=False,
        num_workers=num_workers,
        follow_batch=follow_batch
    )
    if use_only_test:
        return None, test_loader
    else:
        return train_loader, test_loader
