import os
import sys

sys.path.append('../../modules')
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import timm
from huggingface_hub import hf_hub_download  # Login removed to avoid exposing tokens

try:
    from TransAdditiveModel import AdditiveTransMIL
except:
    from ...modules.TransAdditiveModel import AdditiveTransMIL


class UNI2(nn.Module):
    def __init__(self, out_channels=256, pre_embedding_input=False, dropout=0.25):
        super(UNI2, self).__init__()
        self.pre_embedding_input = pre_embedding_input
        self.uni = None
        if not self.pre_embedding_input:
            # Removed token reading and login to ensure double-blind compliance.
            # Use a generic local directory for checkpoint storage.
            local_dir = "/path/to/ckpts/uni2-h/"
            os.makedirs(local_dir, exist_ok=True)

            # Download model checkpoint from HuggingFace hub (placeholder command)
            hf_hub_download("SomeOrg/UNI2-h", filename="pytorch_model.bin", local_dir=local_dir)
            timm_kwargs = {
                'model_name': 'vit_giant_patch14_224',
                'img_size': 224,
                'patch_size': 14,
                'depth': 24,
                'num_heads': 24,
                'init_values': 1e-5,
                'embed_dim': 1536,
                'mlp_ratio': 2.66667 * 2,
                'num_classes': 0,
                'no_embed_class': True,
                'mlp_layer': timm.layers.SwiGLUPacked,
                'act_layer': torch.nn.SiLU,
                'reg_tokens': 8,
                'dynamic_img_size': True
            }
            self.uni = timm.create_model(**timm_kwargs)
            self.uni.load_state_dict(
                torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"),
                strict=True
            )
        self.transform = transforms.Compose(
            [
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

        # A three-layer fully-connected network with BatchNorm, Dropout, and ReLU,
        # gradually reducing the dimension from 1536 to out_channels.
        self.fc = nn.Sequential(
            nn.Linear(1536, (out_channels + 1536) * 2 // 3),
            nn.BatchNorm1d((out_channels + 1536) * 2 // 3),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear((out_channels + 1536) * 2 // 3, (out_channels + 1536) // 3),
            nn.BatchNorm1d((out_channels + 1536) // 3),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear((out_channels + 1536) // 3, out_channels),
        )

    def forward(self, x, return_before_fc=False):
        # Error: return_before_fc=True with pre_embedding_input=True is not allowed.
        assert not (return_before_fc and self.pre_embedding_input), \
            'Error: return_before_fc=True with pre_embedding_input=True causes error'
        if not self.pre_embedding_input:
            x = self.uni(x)
            if return_before_fc:
                return x
        batch_size, bag_size, feature_dim = x.size()
        x = self.fc(x.reshape(-1, feature_dim))
        x = x.reshape(batch_size, bag_size, -1)
        return x


class UNI2ADMIL(nn.Module):
    def __init__(self, cnn_output_dim, L, num_classes, dropout=0.25, pre_embedding_input=False):
        super(UNI2ADMIL, self).__init__()

        self.uni2_model = UNI2(cnn_output_dim, pre_embedding_input, dropout=dropout)
        self.transforms = self.uni2_model.transform
        self.cnn_output_dim = cnn_output_dim
        self.pre_embedding_input = pre_embedding_input

        self.trans_additive_model = AdditiveTransMIL(
            n_classes=num_classes, additive_hidden_dims=[L, L], input_dims=cnn_output_dim
        )

    def forward(self, x, sigmoid=False):
        original_size = x.size()
        if not self.pre_embedding_input:
            x = x.reshape(x.size(0) * x.size(1), x.size(2), x.size(3), x.size(4))
        x = self.uni2_model(x)
        x = x.reshape(original_size[0], original_size[1], -1)

        patch_wise_logits = self.trans_additive_model(x)

        if sigmoid:
            patch_wise_logits = F.sigmoid(patch_wise_logits)
        Y_logits = patch_wise_logits.sum(dim=1)

        # Calculate probabilities from logits
        Y_prob = F.softmax(Y_logits, dim=1)

        return Y_logits, Y_prob, patch_wise_logits


if __name__ == '__main__':
    # Print the model architecture
    model = UNI2ADMIL(cnn_output_dim=3, L=256, num_classes=3)
    print(model)
