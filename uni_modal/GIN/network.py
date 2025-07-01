import sys

sys.path.append('../../modules')
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import models, global_mean_pool

try:
    from TransAdditiveModel import AdditiveTransMIL
except:
    from ...modules.TransAdditiveModel import AdditiveTransMIL


class AdMGIL(nn.Module):
    def __init__(self, cell_input_dim, gin_hidden_dim, gin_output_dim, num_layers, L, num_classes, dropout=0.5):
        super(AdMGIL, self).__init__()

        # Graph Isomorphism Network for cell feature extraction
        self.gin = models.GIN(
            in_channels=cell_input_dim,
            hidden_channels=gin_hidden_dim,
            num_layers=num_layers,
            out_channels=gin_output_dim,
            dropout=dropout,
            act='relu',
            norm='batch_norm',
            jk='cat'
        )
        self.L = L

        # Additive Transformer MIL module for patch-level aggregation
        self.trans_additive_model = AdditiveTransMIL(
            n_classes=num_classes,
            additive_hidden_dims=[L, L],
            input_dims=gin_output_dim,
            wo_ppeg=False
        )

    def forward(self, batch, return_mask_applied_attention=False, sigmoid=False):
        # Extract features from cell graphs using GIN
        cell_features = self.gin(batch.x, batch.edge_index)

        # Aggregate cell features for each tissue via global mean pooling using cell-to-instance mapping
        instance_features = global_mean_pool(cell_features, batch.cell_to_instance)

        # Determine the number of unique tissues for each sample in the batch
        instance_counts = torch.bincount(batch.instance_idx_batch)
        max_tissues = instance_counts.max().item()
        batch_size = instance_counts.size(0)

        # Create a padded tensor for tissue features
        padded_tissue_features = torch.zeros(batch_size, max_tissues, instance_features.size(1),
                                             device=instance_features.device)

        start = 0
        for i, count in enumerate(instance_counts):
            end = start + count
            padded_tissue_features[i, :count] = instance_features[start:end]
            start = end

        # Obtain patch-wise logits via the AdditiveTransMIL module
        patch_wise_logits = self.trans_additive_model(padded_tissue_features)

        # Optionally apply a sigmoid activation to the logits
        if sigmoid:
            patch_wise_logits = torch.sigmoid(patch_wise_logits)

        # Sum the patch-wise logits to form the final prediction
        Y_logits = patch_wise_logits.sum(dim=1)

        # Compute class probabilities using softmax
        Y_prob = F.softmax(Y_logits, dim=1)

        if return_mask_applied_attention:
            ret_A = [patch_wise_logits[i].cpu().tolist() for i in range(patch_wise_logits.size(0))]
            return Y_logits, Y_prob, ret_A
        else:
            return Y_logits, Y_prob, patch_wise_logits
