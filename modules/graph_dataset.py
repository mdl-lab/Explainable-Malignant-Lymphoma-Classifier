import os
import torch
import numpy as np
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import subgraph
from tqdm import tqdm
import pickle
from icecream import ic


class SubGraphInstanceData(Data):
    def __init__(self, x=None, edge_index=None, edge_weight=None,
                 edge_attr=None, y=None, pos=None,
                 cell_id=None, bbox=None, cell_to_instance=None,
                 instance_id=None, slide_id=None, subtype=None, bag_idx=None,
                 instance_coord=None,
                 path_base_names=None,
                 uni_embedding=None):
        super().__init__()
        if x is not None:
            self.x = x
            self.edge_index = edge_index
            self.edge_weight = edge_weight if edge_weight is not None else None
            self.edge_attr = edge_attr if edge_attr is not None else None
            self.y = y if y is not None else None
            self.pos = pos if pos is not None else None
            self.cell_id = cell_id if cell_id is not None else None
            self.bbox = bbox if bbox is not None else None
            self.slide_id = slide_id
            self.bag_label = subtype
            self.bag_idx = bag_idx
            self.cell_to_instance = cell_to_instance
            self.instance_idx = instance_id
            self.instance_coord = instance_coord if instance_coord is not None else None
            self.instance_filename = path_base_names if path_base_names is not None else None
            self.uni_embedding = uni_embedding if uni_embedding is not None else None
        else:
            self.x = None
            self.edge_index = None
            self.edge_weight = None
            self.edge_attr = None
            self.y = None
            self.pos = None
            self.cell_id = None
            self.bbox = None
            self.slide_id = None
            self.bag_label = None
            self.bag_idx = None
            self.cell_to_instance = None
            self.instance_idx = None
            self.instance_coord = None
            self.instance_filename = None
            self.uni_embedding = None

    def __inc__(self, key, value, *args, **kwargs):
        if key == 'edge_index':
            return self.x.size(0)
        elif key == 'cell_to_instance':
            return self.instance_idx.size(0)
        elif key == 'cell_id':
            return self.x.size(0)
        elif key == 'instance_idx':
            return self.instance_idx.size(0)
        else:
            return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == 'y':
            return None
        elif key == 'path_base_names':
            return None
        return super().__cat_dim__(key, value, *args, **kwargs)


class GraphInstanceData(Data):
    def __init__(self, x_list=None, edge_index_list=None, edge_weight_list=None,
                 edge_attr_list=None, y_list=None, pos_list=None,
                 cell_id_list=None, bbox_list=None, cell_to_instance_list=None,
                 instance_id_list=None, slide_id=None, subtype=None, bag_idx=None,
                 instance_coord=None,
                 path_base_names=None,
                 uni_embedding_list=None):
        super().__init__()
        if x_list is not None:
            if not x_list:
                raise ValueError(f'x_list is empty in bag_idx {bag_idx}')

            self.x = torch.cat(x_list, dim=0)
            self.edge_index = torch.cat(edge_index_list, dim=1).long()
            self.edge_weight = torch.cat(edge_weight_list, dim=0) if edge_weight_list is not None else None
            self.edge_attr = torch.cat(edge_attr_list, dim=0) if edge_attr_list is not None else None

            self.edge_index = torch.cat([self.edge_index, self.edge_index[[1, 0]]], dim=1)
            self.edge_weight = torch.cat([self.edge_weight, self.edge_weight],
                                         dim=0) if self.edge_weight is not None else None
            self.edge_attr = torch.cat([self.edge_attr, self.edge_attr],
                                       dim=0) if self.edge_attr is not None else None
            self.y = torch.tensor(y_list, dtype=torch.long) if y_list is not None else None
            self.pos = torch.cat(pos_list, dim=0) if pos_list is not None else None
            self.cell_id = torch.cat(cell_id_list, dim=0).long() if cell_id_list is not None else None
            self.bbox = torch.cat(bbox_list, dim=0) if bbox_list is not None else None
            self.slide_id = slide_id
            self.bag_label = torch.tensor([subtype], dtype=torch.long)
            self.bag_idx = torch.tensor([bag_idx], dtype=torch.long)
            self.cell_to_instance = torch.cat(cell_to_instance_list, dim=0).long()
            self.instance_idx = torch.tensor(instance_id_list, dtype=torch.long)
            self.instance_coord = torch.stack(instance_coord) if instance_coord is not None else None
            self.instance_filename = path_base_names if path_base_names is not None else None
            self.uni_embedding = torch.stack(uni_embedding_list) if uni_embedding_list is not None else None
        else:
            self.x = None
            self.edge_index = None
            self.edge_weight = None
            self.edge_attr = None
            self.y = None
            self.pos = None
            self.cell_id = None
            self.bbox = None
            self.slide_id = None
            self.bag_label = None
            self.bag_idx = None
            self.cell_to_instance = None
            self.instance_idx = None
            self.instance_coord = None
            self.instance_filename = None
            self.uni_embedding = None

    def __inc__(self, key, value, *args, **kwargs):
        if key == 'edge_index':
            return self.x.size(0)
        elif key == 'cell_to_instance':
            return self.instance_idx.size(0)
        elif key == 'cell_id':
            return self.x.size(0)
        elif key == 'instance_idx':
            return self.instance_idx.size(0)
        else:
            return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == 'y':
            return None
        elif key == 'path_base_names':
            return None
        return super().__cat_dim__(key, value, *args, **kwargs)


class GraphInstanceDataset(Dataset):
    def __init__(self, root, split='train', transform=None, pre_transform=None,
                 use_all_instance_for_test=False, use_cell_details=False,
                 use_edge_weight=False,
                 use_edge_attr=False,
                 edge_weight_epsilon=1e-3,
                 edge_max_distance=60,
                 bag_size=128,
                 rand_seed=0,
                 cell_num_threshold=None,
                 exclude_edge_tissue=False,
                 divide_graph=False,
                 splitting_valid=False,
                 valid_ratio=0.1,
                 cross_validation=False,
                 cross_valid_rate=0.2,
                 use_uni_embedding=False):
        """
        Class for creating a cell graph dataset.

        Parameters:
        - root (str): Root directory of the dataset.
        - split (str): 'train', 'test', or 'val'.
        - transform (callable): Data transformation function.
        - pre_transform (callable): Data pre-processing function.
        - use_all_instance_for_test (bool): Whether to use all instances during testing.
        - use_cell_details (bool): Whether to use detailed cell information.
        - use_edge_weight (bool): Whether to use inter-cell distance as edge weight.
        - use_edge_attr (bool): Whether to use inter-cell distance as edge attribute.
        - edge_weight_epsilon (float): Minimum value for edge weight.
        - edge_max_distance (float): Maximum distance for edges.
        - bag_size (int): Size of each bag.
        - rand_seed (int): Random seed.
        - cell_num_threshold (int): Cell count threshold.
        - exclude_edge_tissue (bool): Whether to exclude edge tissue.
        - divide_graph (bool): Whether to divide the graph into subgraphs based on cell types.
        - splitting_valid (bool): Whether to create a validation dataset (not allowed for test split).
        - valid_ratio (float): Ratio for the validation dataset.
        - cross_validation (bool): Whether to perform cross-validation.
        - cross_valid_rate (float): Cross-validation rate.
        - use_uni_embedding (bool): Whether to use unified embeddings.
        """
        assert split in ['train', 'test', 'val'], f'Invalid split: {split}'
        assert not (split == 'test' and splitting_valid), 'splitting_valid is not allowed in test split'

        self.instance_size = 512
        self.bag_num_per_slide = 30
        self.bag_size = bag_size
        self.split = split
        self.graph_type = 'radius_60'
        self.subtype_names = ['DLBCL', 'FL', 'Reactive']
        self.cell_type_names = ['other', 'lbc', 'cc', 'rm']
        self.use_all_instance_for_test = use_all_instance_for_test
        self.use_cell_details = use_cell_details
        self.use_edge_weight = use_edge_weight
        self.use_edge_attr = use_edge_attr
        if self.use_edge_weight and self.use_edge_attr:
            raise ValueError('Both use_edge_weight and use_edge_attr are True')
        self.edge_weight_epsilon = edge_weight_epsilon
        self.edge_max_distance = edge_max_distance
        self.cross_validation = cross_validation
        self.cross_valid_rate = cross_valid_rate
        self.slide_to_filename_to_cell_num_dict = None
        self.exclude_edge_tissue = exclude_edge_tissue
        self.cell_num_threshold = cell_num_threshold
        self.cell_num_pkl_path = os.path.join(root,
                                              'slide_id_to_filename_to_cell_num_exclude_edge_tissue.pkl'
                                              if self.exclude_edge_tissue else 'slide_id_to_filename_to_cell_num.pkl')
        if not cross_validation:
            self.root = os.path.join(root, split if split != 'val' else 'train')
        else:
            self.root = [os.path.join(root, split) for split in ['train', 'test']]

        if self.cell_num_threshold is not None:
            with open(self.cell_num_pkl_path, 'rb') as f:
                self.slide_to_filename_to_cell_num_dict = pickle.load(f)

        self.slide_id_to_subtype = {}
        self.bag_list = []
        self.rand_seed = rand_seed
        self.divide_graph = divide_graph
        self.splitting_valid = splitting_valid
        self.valid_ratio = valid_ratio
        self.use_uni_embedding = use_uni_embedding
        # Set a generic path for unified embeddings relative to the provided root.
        self.uni2_embedding_dir = os.path.join(root, 'UNI2_embeddings')
        self._process_file_list()

        self.cell_subgraph_dict = {
            'o': [0], 'l': [1], 'c': [2], 'r': [3], 'ol': [0, 1],
            'oc': [0, 2], 'or': [0, 3], 'lc': [1, 2], 'lr': [1, 3],
            'cr': [2, 3], 'olc': [0, 1, 2], 'olr': [0, 1, 3],
            'ocr': [0, 2, 3], 'lcr': [1, 2, 3], 'olcr': [0, 1, 2, 3],
        }

        super(GraphInstanceDataset, self).__init__(self.root, transform, pre_transform)

    def _process_file_list(self):
        valid_slide_instances = {}
        subtype_to_slide_ids = {}

        for subtype_id, subtype_name in enumerate(self.subtype_names):
            tmp_slide_id_subtype_pair_list = []
            if self.exclude_edge_tissue:
                if not self.cross_validation:
                    file_names_list = os.listdir(os.path.join(self.root, subtype_name))
                else:
                    file_names_list = []
                    for _root in self.root:
                        file_names_list += os.listdir(os.path.join(_root, subtype_name))
                file_names_list = [file_name for file_name in file_names_list if file_name.endswith('.pt')]
            else:
                file_names_list = []
                if not self.cross_validation:
                    for root_dir, _, files in os.walk(os.path.join(self.root, subtype_name)):
                        for file in files:
                            if file.endswith('.pt'):
                                file_names_list.append(file)
                else:
                    for _root in self.root:
                        for root_dir, _, files in os.walk(os.path.join(_root, subtype_name)):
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

            slide_ids = list(set([slide_id for slide_id, _ in tmp_slide_id_subtype_pair_list]))
            subtype_to_slide_ids[subtype_id] = slide_ids

        min_num_slides = min([len(slide_ids) for slide_ids in subtype_to_slide_ids.values()])

        for subtype_id, slide_ids in subtype_to_slide_ids.items():
            subtype_to_slide_ids[subtype_id] = sorted(slide_ids)

        sampled_slide_ids = {}
        for subtype_id, slide_ids in subtype_to_slide_ids.items():
            sampled_slide_ids[subtype_id] = slide_ids[:min_num_slides]

        if self.cross_validation:
            for subtype_id, slide_ids in sampled_slide_ids.items():
                num_valid = int(len(slide_ids) * self.valid_ratio)
                val_start_idx = self.rand_seed * num_valid
                val_end_idx = (self.rand_seed + 1) * num_valid
                val_end_idx = min(val_end_idx, len(slide_ids))
                if self.split == 'train' or self.split == 'val':
                    sampled_slide_ids[subtype_id] = slide_ids[:val_start_idx] + slide_ids[val_end_idx:]
                else:
                    assert self.split == 'test'
                    sampled_slide_ids[subtype_id] = slide_ids[val_start_idx:val_end_idx]

        if (self.split == 'train' and self.splitting_valid) or self.split == 'val':
            for subtype_id, slide_ids in sampled_slide_ids.items():
                num_valid = int(len(slide_ids) * self.valid_ratio)
                val_start_idx = self.rand_seed * num_valid
                val_end_idx = (self.rand_seed + 1) * num_valid
                val_end_idx = min(val_end_idx, len(slide_ids))
                if self.split == 'train':
                    sampled_slide_ids[subtype_id] = slide_ids[:val_start_idx] + slide_ids[val_end_idx:]
                else:
                    assert self.split == 'val'
                    sampled_slide_ids[subtype_id] = slide_ids[val_start_idx:val_end_idx]

        for subtype_id, slide_ids in sampled_slide_ids.items():
            for slide_id in slide_ids:
                self.slide_id_to_subtype[slide_id] = subtype_id

        valid_slide_instances = {slide_id: valid_slide_instances[slide_id] for slide_id in self.slide_id_to_subtype}

        if self.split == 'train':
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
        return [filename for filenames, _, _ in self.bag_list for filename in filenames]

    def len(self):
        return len(self.bag_list)

    def __len__(self):
        return self.len()

    def _transform_edge_weight(self, edge_weight):
        edge_weight = 1 - (edge_weight / self.edge_max_distance) + self.edge_weight_epsilon
        return edge_weight

    def _transform_edge_attr(self, edge_attr):
        edge_attr = edge_attr / self.edge_max_distance
        return edge_attr

    def _get_data_path(self, _subtype, _instance):
        if not self.cross_validation:
            data_path = os.path.join(self.root, self.subtype_names[_subtype], _instance)
            if not os.path.exists(data_path):
                data_path = os.path.join(self.root, self.subtype_names[_subtype], 'edge_tissue_instance', _instance)
        else:
            data_path = None
            for _root in self.root:
                data_path = os.path.join(_root, self.subtype_names[_subtype], _instance)
                if os.path.exists(data_path):
                    break
                data_path = os.path.join(_root, self.subtype_names[_subtype], 'edge_tissue_instance', _instance)
                if os.path.exists(data_path):
                    break
        return data_path

    def get(self, bag_idx):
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
        uni_embedding_list = [] if self.use_uni_embedding else None

        increment = 0
        for instance_idx, instance in enumerate(bag):
            data_path = self._get_data_path(subtype, instance)
            try:
                data = torch.load(data_path)
            except Exception as e:
                print(f'Error loading data from {data_path}: {e}')
                exit()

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
            y_list.append(data.y)
            pos_list.append(data.pos)
            cell_id_list.append(data.cell_id + increment)
            bbox_list.append(data.bbox)

            cell_to_instance_list.append(torch.tensor([instance_idx] * data.x.size(0)))
            instance_id_list.append(instance_idx)
            instance_coord_list.append(data.instance_coord)
            path_base_names.append(os.path.basename(data_path))
            if self.use_uni_embedding:
                embedding_file_path = os.path.join(self.uni2_embedding_dir,
                                                   f'{slide_id}_{data.instance_coord[0]}_{data.instance_coord[1]}.pt')
                assert os.path.exists(embedding_file_path), f'Embedding file not found: {embedding_file_path}'
                uni_embedding = torch.load(embedding_file_path, map_location='cpu')
                uni_embedding_list.append(uni_embedding)
            increment += data.x.size(0)

        graph_instance_data = self.define_graph_instance(x_list, edge_index_list, y_list, pos_list, cell_id_list,
                                                         bbox_list, cell_to_instance_list, instance_id_list,
                                                         slide_id,
                                                         subtype, bag_idx, instance_coord_list, edge_weight_list,
                                                         edge_attr_list, path_base_names, uni_embedding_list)

        if not self.divide_graph:
            return graph_instance_data
        else:
            return self._divide_graph(graph_instance_data)

    def _divide_graph(self, graph):
        """
        Divide the graph into subgraphs based on cell types.
        Optimized for performance.
        """
        result_dict = {}
        total_nodes = graph.x.size(0)

        masks = {
            key: (graph.x[:, type_indices].sum(dim=1) > 0)
            for key, type_indices in self.cell_subgraph_dict.items()
        }

        for key, mask in masks.items():
            if mask.sum() == 0:
                result_dict[key] = None
                continue

            node_idx = mask.nonzero(as_tuple=False).view(-1)

            sub_edge_index, sub_edge_weight, sub_edge_attr = None, None, None

            if graph.edge_weight is not None:
                sub_edge_index, sub_edge_weight = subgraph(
                    node_idx, graph.edge_index, graph.edge_weight,
                    relabel_nodes=True, num_nodes=total_nodes
                )
            elif graph.edge_attr is not None:
                sub_edge_index, sub_edge_attr = subgraph(
                    node_idx, graph.edge_index, graph.edge_attr,
                    relabel_nodes=True, num_nodes=total_nodes
                )
            else:
                sub_edge_index, _ = subgraph(
                    node_idx, graph.edge_index,
                    relabel_nodes=True, num_nodes=total_nodes
                )

            result_dict[key] = SubGraphInstanceData(
                x=graph.x[node_idx],
                edge_index=sub_edge_index,
                edge_weight=sub_edge_weight if sub_edge_weight is not None else None,
                edge_attr=sub_edge_attr if sub_edge_attr is not None else None,
                y=graph.get('y', None),
                pos=graph.pos[node_idx] if graph.get('pos', None) is not None else None,
                cell_id=graph.cell_id[node_idx] if graph.get('cell_id', None) is not None else None,
                bbox=graph.bbox[node_idx] if graph.get('bbox', None) is not None else None,
                cell_to_instance=graph.cell_to_instance[node_idx] if graph.get('cell_to_instance', None) is not None else None,
                instance_id=graph.get('instance_idx', None),
                slide_id=graph.slide_id,
                subtype=graph.bag_label.item() if graph.get('bag_label', None) is not None else None,
                bag_idx=graph.bag_idx.item() if graph.get('bag_idx', None) is not None else None,
                instance_coord=graph.instance_coord if graph.get('instance_coord', None) is not None else None,
                path_base_names=graph.instance_filename if graph.get('instance_filename', None) is not None else None,
                uni_embedding=graph.uni_embedding if graph.get('uni_embedding', None) is not None else None
            )
        return result_dict

    def define_graph_instance(self, x_list, edge_index_list, y_list, pos_list, cell_id_list, bbox_list,
                              cell_to_instance_list, instance_id_list, slide_id, subtype, bag_idx, instance_coord_list,
                              edge_weight_list, edge_attr_list, path_base_names, uni_embedding_list):
        if self.use_cell_details:
            return GraphInstanceData(
                x_list=x_list,
                edge_index_list=edge_index_list,
                y_list=y_list,
                pos_list=pos_list,
                cell_id_list=cell_id_list,
                bbox_list=bbox_list,
                cell_to_instance_list=cell_to_instance_list,
                instance_id_list=instance_id_list,
                slide_id=slide_id,
                subtype=subtype,
                bag_idx=bag_idx,
                instance_coord=instance_coord_list,
                edge_weight_list=edge_weight_list,
                edge_attr_list=edge_attr_list,
                path_base_names=path_base_names,
                uni_embedding_list=uni_embedding_list
            )
        else:
            return GraphInstanceData(
                x_list=x_list,
                edge_index_list=edge_index_list,
                cell_to_instance_list=cell_to_instance_list,
                instance_id_list=instance_id_list,
                slide_id=slide_id,
                subtype=subtype,
                bag_idx=bag_idx,
                edge_weight_list=edge_weight_list,
                edge_attr_list=edge_attr_list,
                uni_embedding_list=uni_embedding_list
            )

    def print_dataset_spec(self):
        print('------------------')
        print(f'split: {self.split}')
        print('Number of bags:', len(self.bag_list))
        print('Bag size:', self.bag_size)
        print('Number of bags in each class:')
        for i in range(len(self.subtype_names)):
            print(self.subtype_names[i], ':', len([slide_id for _, slide_id, subtype in self.bag_list if subtype == i]))
        print('all bags:', len(self.bag_list))
        print('Number of slides in each class:')
        for i in range(len(self.subtype_names)):
            print(self.subtype_names[i], ':',
                  len(set([slide_id for _, slide_id, subtype in self.bag_list if subtype == i])))
        print('------------------')


def create_dataset(root='/path/to/cell_graph_instance_data', bag_size=50,
                   use_all_instance_for_test=False, use_only_test=False, use_cell_details=False, seed=0,
                   use_edge_weight=False, use_edge_attr=False, cell_num_threshold=None,
                   exclude_edge_tissue=False, divide_graph=False,
                   use_valid=False, cross_validation=False, use_uni_embedding=False):
    if use_cell_details:
        follow_batch = ['x', 'edge_index', 'y', 'pos', 'cell_id', 'bbox', 'cell_to_instance', 'instance_idx',
                        'instance_coord', 'edge_weight']
    else:
        follow_batch = ['x', 'edge_index', 'y', 'cell_to_instance', 'instance_idx', 'edge_weight']
    if not use_only_test:
        train_dataset = GraphInstanceDataset(root, split='train', bag_size=bag_size,
                                             use_cell_details=use_cell_details,
                                             rand_seed=seed, use_edge_weight=use_edge_weight,
                                             use_edge_attr=use_edge_attr,
                                             cell_num_threshold=cell_num_threshold,
                                             exclude_edge_tissue=exclude_edge_tissue,
                                             divide_graph=divide_graph,
                                             splitting_valid=use_valid,
                                             cross_validation=cross_validation,
                                             use_uni_embedding=use_uni_embedding)
        train_dataset.print_dataset_spec()
        if use_valid:
            val_dataset = GraphInstanceDataset(root, split='val', bag_size=bag_size,
                                               use_all_instance_for_test=use_all_instance_for_test,
                                               use_cell_details=use_cell_details,
                                               rand_seed=seed, use_edge_weight=use_edge_weight,
                                               use_edge_attr=use_edge_attr,
                                               cell_num_threshold=cell_num_threshold,
                                               exclude_edge_tissue=exclude_edge_tissue,
                                               divide_graph=divide_graph,
                                               splitting_valid=use_valid,
                                               cross_validation=cross_validation,
                                               use_uni_embedding=use_uni_embedding)
            val_dataset.print_dataset_spec()

    test_dataset = GraphInstanceDataset(root, split='test', bag_size=bag_size,
                                        use_all_instance_for_test=use_all_instance_for_test,
                                        use_cell_details=use_cell_details,
                                        rand_seed=seed if cross_validation else 0, use_edge_weight=use_edge_weight,
                                        use_edge_attr=use_edge_attr,
                                        cell_num_threshold=cell_num_threshold,
                                        exclude_edge_tissue=exclude_edge_tissue,
                                        divide_graph=divide_graph,
                                        cross_validation=cross_validation,
                                        use_uni_embedding=use_uni_embedding)
    test_dataset.print_dataset_spec()

    if not use_valid:
        if use_only_test:
            return None, test_dataset, follow_batch
        else:
            return train_dataset, test_dataset, follow_batch
    else:
        return train_dataset, val_dataset, test_dataset, follow_batch


def create_dataloaders(batch_size, num_workers=4,
                       root=None, bag_size=100,
                       use_all_instance_for_test=False, use_only_test=False, use_cell_details=False, seed=0,
                       valid_batch_scale=1, use_edge_weight=False, use_edge_attr=False, cell_num_threshold=None,
                       use_valid=False,
                       exclude_edge_tissue=False, divide_graph=False, cross_validation=False, use_uni_embedding=False):
    assert not (use_valid and use_only_test), 'use_valid and use_only_test cannot be True at the same time'

    if use_cell_details:
        follow_batch = ['x', 'edge_index', 'y', 'pos', 'cell_id', 'bbox', 'cell_to_instance', 'instance_idx',
                        'instance_coord', 'edge_weight']
    else:
        follow_batch = ['x', 'edge_index', 'y', 'cell_to_instance', 'instance_idx', 'edge_weight']

    if not use_only_test:
        train_dataset = GraphInstanceDataset(root, split='train', bag_size=bag_size,
                                             use_cell_details=use_cell_details,
                                             rand_seed=seed, use_edge_weight=use_edge_weight,
                                             use_edge_attr=use_edge_attr,
                                             cell_num_threshold=cell_num_threshold,
                                             exclude_edge_tissue=exclude_edge_tissue,
                                             divide_graph=divide_graph,
                                             splitting_valid=use_valid,
                                             cross_validation=cross_validation,
                                             use_uni_embedding=use_uni_embedding)
        train_dataset.print_dataset_spec()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            follow_batch=follow_batch
        )

        if use_valid:
            val_dataset = GraphInstanceDataset(root, split='val', bag_size=bag_size,
                                               use_all_instance_for_test=use_all_instance_for_test,
                                               use_cell_details=use_cell_details,
                                               rand_seed=seed, use_edge_weight=use_edge_weight,
                                               use_edge_attr=use_edge_attr,
                                               cell_num_threshold=cell_num_threshold,
                                               exclude_edge_tissue=exclude_edge_tissue,
                                               divide_graph=divide_graph,
                                               splitting_valid=True,
                                               cross_validation=cross_validation,
                                               use_uni_embedding=use_uni_embedding)
            val_dataset.print_dataset_spec()
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                follow_batch=follow_batch
            )

    test_dataset = GraphInstanceDataset(root, split='test', bag_size=bag_size,
                                        use_all_instance_for_test=use_all_instance_for_test,
                                        use_cell_details=use_cell_details,
                                        rand_seed=seed if cross_validation else 0, use_edge_weight=use_edge_weight,
                                        use_edge_attr=use_edge_attr,
                                        cell_num_threshold=cell_num_threshold,
                                        exclude_edge_tissue=exclude_edge_tissue,
                                        divide_graph=divide_graph,
                                        cross_validation=cross_validation,
                                        use_uni_embedding=use_uni_embedding)
    test_dataset.print_dataset_spec()

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        follow_batch=follow_batch
    )
    if not use_valid:
        if use_only_test:
            return None, test_loader
        else:
            return train_loader, test_loader
    else:
        return train_loader, val_loader, test_loader
