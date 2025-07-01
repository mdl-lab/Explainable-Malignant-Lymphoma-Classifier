import torch
import math
from math import ceil
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, reduce
import numpy as np
from torchtune.modules import RotaryPositionalEmbeddings  # if needed

# Helper functions

def exists(val):
    return val is not None


def moore_penrose_iter_pinv(x, iters=6):
    device = x.device
    abs_x = torch.abs(x)
    col = abs_x.sum(dim=-1)
    row = abs_x.sum(dim=-2)
    z = rearrange(x, '... i j -> ... j i') / (torch.max(col) * torch.max(row))
    I = torch.eye(x.shape[-1], device=device)
    I = rearrange(I, 'i j -> () i j')
    for _ in range(iters):
        xz = x @ z
        z = 0.25 * z @ (13 * I - (xz @ (15 * I - (xz @ (7 * I - xz))))
                         )
    return z


class NystromAttention(nn.Module):
    def __init__(
            self,
            dim,
            dim_head=64,
            heads=8,
            num_landmarks=256,
            pinv_iterations=6,
            residual=True,
            residual_conv_kernel=33,
            eps=1e-8,
            dropout=0.0,
    ):
        super().__init__()
        self.eps = eps
        inner_dim = heads * dim_head
        self.num_landmarks = num_landmarks
        self.pinv_iterations = pinv_iterations
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        self.residual = residual
        if residual:
            kernel_size = residual_conv_kernel
            padding = residual_conv_kernel // 2
            self.res_conv = nn.Conv2d(heads, heads, (kernel_size, 1), padding=(padding, 0), groups=heads, bias=False)

    def forward(self, x, mask=None, return_attn=False):
        b, n, _, h, m, iters, eps = *x.shape, self.heads, self.num_landmarks, self.pinv_iterations, self.eps
        # Pad so that the sequence can be evenly divided into m landmarks
        remainder = n % m
        if remainder > 0:
            padding = m - (n % m)
            x = F.pad(x, (0, 0, padding, 0), value=0)
            if exists(mask):
                mask = F.pad(mask, (padding, 0), value=False)
        # Derive queries, keys, values
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (q, k, v))
        # Set masked positions to 0 in queries, keys, and values
        if exists(mask):
            mask = rearrange(mask, 'b n -> b () n')
            q, k, v = map(lambda t: t * mask[..., None], (q, k, v))
        q = q * self.scale
        # Generate landmarks by sum reduction, then calculate mean using the mask
        l = ceil(n / m)
        landmark_einops_eq = '... (n l) d -> ... n d'
        q_landmarks = reduce(q, landmark_einops_eq, 'sum', l=l)
        k_landmarks = reduce(k, landmark_einops_eq, 'sum', l=l)
        # Calculate landmark mask and sum of non-masked elements for a masked mean
        divisor = l
        if exists(mask):
            mask_landmarks_sum = reduce(mask, '... (n l) -> ... n', 'sum', l=l)
            divisor = mask_landmarks_sum[..., None] + eps
            mask_landmarks = mask_landmarks_sum > 0
        # Compute masked mean (if mask exists)
        q_landmarks /= divisor
        k_landmarks /= divisor
        # Similarities
        einops_eq = '... i d, ... j d -> ... i j'
        sim1 = einsum(einops_eq, q, k_landmarks)
        sim2 = einsum(einops_eq, q_landmarks, k_landmarks)
        sim3 = einsum(einops_eq, q_landmarks, k)
        # Masking
        if exists(mask):
            mask_value = -torch.finfo(q.dtype).max
            sim1.masked_fill_(~(mask[..., None] * mask_landmarks[..., None, :]), mask_value)
            sim2.masked_fill_(~(mask_landmarks[..., None] * mask_landmarks[..., None, :]), mask_value)
            sim3.masked_fill_(~(mask_landmarks[..., None] * mask[..., None, :]), mask_value)
        # Equation (15) in the paper and aggregate values
        attn1, attn2, attn3 = map(lambda t: t.softmax(dim=-1), (sim1, sim2, sim3))
        attn2_inv = moore_penrose_iter_pinv(attn2, iters)
        out = (attn1 @ attn2_inv) @ (attn3 @ v)
        # Add depth-wise convolution residual of values
        if self.residual:
            out += self.res_conv(v)
        # Merge and combine heads
        out = rearrange(out, 'b h n d -> b n (h d)', h=h)
        out = self.to_out(out)
        out = out[:, -n:]
        if return_attn:
            attn = attn1 @ attn2_inv @ attn3
            return out, attn
        return out


class TransLayer(torch.nn.Module):
    def __init__(self, norm_layer=nn.LayerNorm, dim=512):
        super().__init__()
        self.norm = norm_layer(dim)
        self.attn = NystromAttention(
            dim=dim,
            dim_head=dim // 8,
            heads=8,
            num_landmarks=dim // 2,  # number of landmarks
            pinv_iterations=6,        # number of Moore-Penrose iterations for approximating the pseudoinverse (6 as per paper)
            residual=True,            # whether to use an extra residual connection with the value (faster convergence if True)
            dropout=0.1,
        )

    def forward(self, x):
        x = x + self.attn(self.norm(x))
        return x


class PPEG(torch.nn.Module):
    def __init__(self, dim=512, has_cls=True):
        super(PPEG, self).__init__()
        self._has_cls = has_cls
        self.proj = nn.Conv2d(dim, dim, 7, 1, 7 // 2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5 // 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3 // 2, groups=dim)

    def forward(self, x, H, W):
        B, _, C = x.shape
        feat_token = x
        if self._has_cls:
            cls_token, feat_token = x[:, 0], x[:, 1:]
        cnn_feat = feat_token.transpose(1, 2).view(B, C, H, W)
        x = self.proj(cnn_feat) + cnn_feat + self.proj1(cnn_feat) + self.proj2(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        if self._has_cls:
            x = torch.cat((cls_token.unsqueeze(1), x), dim=1)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class AdditiveTransMIL(torch.nn.Module):
    def __init__(self, n_classes, additive_hidden_dims, trans_hidden_dim=512, input_dims=512, wo_ppeg=False,
                 max_seq_len=100, return_hidden_of_last_mlp=False):
        super().__init__()
        self.wo_ppeg = wo_ppeg
        if not wo_ppeg:
            self.pos_layer = PPEG(dim=trans_hidden_dim, has_cls=False)
        else:
            # Use basic positional encoding
            # self.pos_layer = RotaryPositionalEmbeddings(dim=trans_hidden_dim, max_seq_len=max_seq_len)
            self.pos_layer = PositionalEncoding(d_model=trans_hidden_dim, max_len=max_seq_len)
        self._fc1 = nn.Sequential(nn.Linear(input_dims, trans_hidden_dim), nn.ReLU())
        self.n_classes = n_classes
        self.layer1 = TransLayer(dim=trans_hidden_dim)
        self.layer2 = TransLayer(dim=trans_hidden_dim)
        self.norm = nn.LayerNorm(trans_hidden_dim)
        self.trans_hidden_dim = trans_hidden_dim
        self.hidden_dims = additive_hidden_dims
        self.hidden_activation = torch.nn.ReLU()
        self.model = self.build_model(trans_hidden_dim)
        self.return_hidden_of_last_mlp = return_hidden_of_last_mlp

    def build_model(self, input_dims):
        nodes_by_layer = [input_dims] + list(self.hidden_dims) + [self.n_classes]
        layers = []
        for i, (nodes_in, nodes_out) in enumerate(zip(nodes_by_layer[:-1], nodes_by_layer[1:])):
            layer = torch.nn.Linear(in_features=nodes_in, out_features=nodes_out)
            layers.append(layer)
            if i < len(self.hidden_dims):
                layers.append(self.hidden_activation)
        model = torch.nn.Sequential(*layers)
        return model

    def forward(self, features, return_hidden=False, return_only_hidden=False):
        bag_size = features.shape[1]
        h = self._fc1(features)  # [B, n, 512]

        if not self.wo_ppeg:
            # ----> Padding: compute H and W such that H*W >= sequence length, then pad extra tokens
            H = h.shape[1]
            _H, _W = int(np.ceil(np.sqrt(H))), int(np.ceil(np.sqrt(H)))
            add_length = _H * _W - H
            h = torch.cat([h, h[:, :add_length, :]], dim=1)  # [B, N, 512]
            h = self.layer1(h)  # [B, N, 512]
            h = self.pos_layer(h, _H, _W)  # [B, N, 512]
        else:
            # ----> For basic positional encoding, apply it before the transformer layer
            h = rearrange(h, 'b n d -> n b d')
            h = self.pos_layer(x=h)
            h = rearrange(h, 'n b d -> b n d')
            h = self.layer1(h)  # [B, N, 512]

        # ----> Apply second transformer layer
        h = self.layer2(h)  # [B, N, 512]
        # Use only the first bag_size tokens
        h = h[:, :bag_size, :]
        h = self.norm(h)

        if return_only_hidden:
            return h

        if self.return_hidden_of_last_mlp:
            # Split self.model into the final layer and the preceding layers
            last_mlp = self.model[-2:]
            middle_mlp = self.model[:-2]
            h = middle_mlp(h)
            ret_h = h
            # ----> Predict
            patch_logits = last_mlp(h)
        else:
            ret_h = h
            patch_logits = self.model(h)

        if return_hidden:
            return patch_logits, ret_h
        else:
            return patch_logits
