import sys

sys.path.append('../modules')
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import models, global_mean_pool
from icecream import ic

ic.disable()
try:
    from TransAdditiveModel import AdditiveTransMIL
except:
    from ..modules.TransAdditiveModel import AdditiveTransMIL


class AdMGILMoEGatingByGraph(nn.Module):
    def __init__(
            self,
            cell_input_dim,
            gin_hidden_dim,
            gin_output_dim,
            num_layers,
            L,
            num_classes,
            dropout=0.5,
            trans_hidden_dim=512,
            warm_start=True,
            seed=None,
    ):

        super().__init__()
        # -------------------------
        # 1. GIN (Graph Encoder)
        # -------------------------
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

        # -------------------------
        # 2. UNI_FC (Image Encoder)
        # -------------------------
        self.uni_fc = nn.Sequential(
            nn.Linear(1536, (gin_output_dim + 1536) * 2 // 3),
            nn.BatchNorm1d((gin_output_dim + 1536) * 2 // 3),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear((gin_output_dim + 1536) * 2 // 3, (gin_output_dim + 1536) // 3),
            nn.BatchNorm1d((gin_output_dim + 1536) // 3),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear((gin_output_dim + 1536) // 3, gin_output_dim),
        )

        # -------------------------
        # 3. Experts (AdditiveTransMIL) x 2
        # -------------------------
        self.trans_hidden_dim = trans_hidden_dim
        self.graph_transmil = AdditiveTransMIL(n_classes=num_classes, additive_hidden_dims=[L, L],
                                               input_dims=gin_output_dim,
                                               trans_hidden_dim=self.trans_hidden_dim,
                                               wo_ppeg=False)

        # Image側Expert
        self.image_transmil = AdditiveTransMIL(n_classes=num_classes, additive_hidden_dims=[L, L],
                                               input_dims=gin_output_dim,
                                               trans_hidden_dim=self.trans_hidden_dim,
                                               wo_ppeg=False)

        # -------------------------
        # 4. Gating Network
        # -------------------------
        self.gating_net = nn.Sequential(
            nn.Linear(self.trans_hidden_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 2),
        )

        self.num_classes = num_classes
        self.gin_output_dim = gin_output_dim
        self.warm_start = warm_start
        self.seed = seed

        if self.warm_start:
            assert seed is not None, "When warm_start is True, seed must be specified."
            self._warm_load_gin_and_uni()

        self.graph_expert_mlp = self.graph_transmil.model
        self.image_expert_mlp = self.image_transmil.model

    def _warm_load_gin_and_uni(self):
        """Load pre-trained GIN and UNI_FC models."""
        GNN_ORIGINAL_MODEL_PATH = f'../trained_weight/GIN/model.pth'
        UNI_FC_MODEL_PATH = f'../trained_weight/UNI2/model.pth'

        gin_state_dict = torch.load(GNN_ORIGINAL_MODEL_PATH)
        uni2_state_dict = torch.load(UNI_FC_MODEL_PATH)

        # --- self.gin, self.graph_expert ---
        gin_weights = {}
        graph_expert_weights = {}
        for key, val in gin_state_dict.items():
            if key.startswith('gin.'):
                new_key = key.replace('gin.', '')
                gin_weights[new_key] = val
            if key.startswith('trans_additive_model.'):
                new_key = key.replace('trans_additive_model.', '')
                graph_expert_weights[new_key] = val
        self.gin.load_state_dict(gin_weights, strict=True)
        self.graph_transmil.load_state_dict(graph_expert_weights, strict=True)

        # --- self.uni_fc, self.image_expert ---
        uni_fc_weights = {}
        image_expert_weights = {}
        for key, val in uni2_state_dict.items():
            if key.startswith('uni2_model.fc.'):
                new_key = key.replace('uni2_model.fc.', '')
                uni_fc_weights[new_key] = val
            if key.startswith('trans_additive_model.'):
                new_key = key.replace('trans_additive_model.', '')
                image_expert_weights[new_key] = val
        self.uni_fc.load_state_dict(uni_fc_weights, strict=True)
        self.image_transmil.load_state_dict(image_expert_weights, strict=True)

        for param in self.gin.parameters():
            param.requires_grad = False
        for param in self.uni_fc.parameters():
            param.requires_grad = False
        for param in self.graph_transmil.parameters():
            param.requires_grad = False
        for param in self.image_transmil.parameters():
            param.requires_grad = False

    def forward(self, batch, return_mask_applied_attention=False):
        """
        batch:
          - batch.x           : (sum of num_cells, num_node_features)
          - batch.edge_index  : (2, E)
          - batch.cell_to_instance: idx of instance for each cell
          - batch.instance_idx_batch: idx of instance for each batch
          - batch.uni_embedding: (batch_size * max_tissues, 1536)
          - batch.bag_label   : (batch_size)
          - etc.
        """

        device = batch.x.device

        # -------------------------
        # Step 1. Feature Extraction (GIN)
        # -------------------------
        cell_features = self.gin(batch.x, batch.edge_index)
        instance_features = global_mean_pool(cell_features, batch.cell_to_instance)
        instance_counts = torch.bincount(batch.instance_idx_batch)
        max_tissues = instance_counts.max().item()
        batch_size = instance_counts.size(0)

        padded_tissue_features = torch.zeros(
            batch_size, max_tissues, instance_features.size(1), device=device
        )
        start = 0
        for i, count in enumerate(instance_counts):
            end = start + count
            padded_tissue_features[i, :count] = instance_features[start:end]
            start = end

        # -------------------------
        # Step 2. Feature Projection (UNI_FC)
        # -------------------------
        if not self.training:
            uni2_embeddings = batch.uni_embedding  # (B*max_tissues, 1536)
            uni2_features = self.uni_fc(uni2_embeddings)  # (B*max_tissues, gin_output_dim)
            uni2_features = uni2_features.reshape(batch_size, max_tissues,
                                                  -1)  # (B, max_tissues=bag_size, gin_output_dim)

        # -------------------------
        # Step 3. Graph Expert / Image Expert
        # -------------------------
        graph_patch_hidden = self.graph_transmil(
            padded_tissue_features, return_hidden=True, return_only_hidden=True
        )  # (B, max_tissues, num_classes), (B, max_tissues, gin_output_dim)
        # Only using graph patch hidden as gating network input
        graph_patch_logits = self.graph_expert_mlp(graph_patch_hidden)

        if not self.training:
            image_patch_hidden = self.image_transmil(
                uni2_features, return_hidden=True, return_only_hidden=True
            )  # (B, max_tissues, num_classes), (B, max_tissues, gin_output_dim)
            image_patch_logits = self.image_expert_mlp(image_patch_hidden)
        else:
            image_patch_logits = torch.zeros_like(graph_patch_logits)

        # -------------------------
        # Step 4. Fusion by Gating Network
        # -------------------------

        # shape = (B, max_tissues, 2)
        gating_logits = self.gating_net(graph_patch_hidden)

        # shape = (B, max_tissues, 2),
        gating_weights = F.softmax(gating_logits, dim=-1)

        mixture_patch_logits = (
                gating_weights[..., 0:1] * graph_patch_logits
                + gating_weights[..., 1:2] * image_patch_logits
        )

        # -------------------------
        # Step 5. patch-wise logits
        # -------------------------
        Y_logits = mixture_patch_logits.sum(dim=1)  # (B, num_classes)
        Y_prob = F.softmax(Y_logits, dim=1)

        if return_mask_applied_attention:
            ret_gating_weight = []
            ret_patch_logits = []
            for i in range(mixture_patch_logits.size(0)):
                ret_gating_weight.append(gating_weights[i].cpu().tolist())
                ret_patch_logits.append(mixture_patch_logits[i].cpu().tolist())
            return Y_logits, ret_patch_logits, ret_gating_weight
        else:
            return Y_logits, Y_prob, mixture_patch_logits
