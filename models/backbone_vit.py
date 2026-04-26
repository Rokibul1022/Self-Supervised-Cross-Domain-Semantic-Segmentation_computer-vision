import torch
import torch.nn as nn
import timm
from einops import rearrange

class DinoViTBackbone(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224.dino', img_size=224, patch_size=16):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # Load pretrained DINO ViT
        self.vit = timm.create_model(model_name, pretrained=True)
        self.embed_dim = self.vit.embed_dim
        
        # Remove classification head
        self.vit.head = nn.Identity()
        
        # Freeze backbone initially
        for param in self.vit.parameters():
            param.requires_grad = False
            
    def forward(self, x):
        B = x.shape[0]
        
        # Extract features from ViT
        x = self.vit.patch_embed(x)
        cls_token = self.vit.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.vit.pos_drop(x + self.vit.pos_embed)
        
        # Store intermediate features for multi-scale fusion
        features = []
        for i, blk in enumerate(self.vit.blocks):
            x = blk(x)
            if i in [3, 7, 11]:  # Early, mid, late features
                features.append(x[:, 1:])  # Remove CLS token
        
        # Final features
        x = self.vit.norm(x)
        patch_features = x[:, 1:]  # Remove CLS token
        
        # Reshape to spatial format
        H = W = int(self.num_patches ** 0.5)
        patch_features = rearrange(patch_features, 'b (h w) d -> b d h w', h=H, w=W)
        
        # Reshape intermediate features
        reshaped_features = []
        for feat in features:
            feat = rearrange(feat, 'b (h w) d -> b d h w', h=H, w=W)
            reshaped_features.append(feat)
        
        return patch_features, reshaped_features
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning"""
        for param in self.vit.parameters():
            param.requires_grad = True