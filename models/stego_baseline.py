import torch
import torch.nn as nn
import torch.nn.functional as F
from models.backbone_vit import DinoViTBackbone

class STEGOBaseline(nn.Module):
    def __init__(self, img_size=224, patch_size=16, num_clusters=15):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_clusters = num_clusters
        
        # Backbone
        self.backbone = DinoViTBackbone(img_size=img_size, patch_size=patch_size)
        embed_dim = self.backbone.embed_dim
        
        # Simplified upsampling
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Clustering head
        self.cluster_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_clusters, kernel_size=1)
        )
        
    def forward(self, img1, img2=None, return_features=False):
        B, C, H, W = img1.shape
        
        # Extract features
        patch_features1, _ = self.backbone(img1)
        pixel_features1 = self.upsample(patch_features1)
        pixel_features1 = F.interpolate(pixel_features1, size=(H, W), mode='bilinear', align_corners=False)
        
        # Get cluster logits
        cluster_logits1 = self.cluster_head(pixel_features1)
        labels1 = torch.argmax(cluster_logits1, dim=1)
        
        if return_features:
            return pixel_features1
        
        if img2 is not None:
            # Process second image
            patch_features2, _ = self.backbone(img2)
            pixel_features2 = self.upsample(patch_features2)
            pixel_features2 = F.interpolate(pixel_features2, size=(H, W), mode='bilinear', align_corners=False)
            
            cluster_logits2 = self.cluster_head(pixel_features2)
            labels2 = torch.argmax(cluster_logits2, dim=1)
            
            # Simplified consistency loss
            consistency_loss = F.mse_loss(
                F.normalize(pixel_features1, dim=1), 
                F.normalize(pixel_features2, dim=1)
            )
            
            # Cluster diversity loss (encourage different clusters)
            cluster_probs1 = F.softmax(cluster_logits1, dim=1)
            cluster_probs2 = F.softmax(cluster_logits2, dim=1)
            
            # Entropy loss to encourage cluster diversity
            entropy_loss1 = -torch.mean(torch.sum(cluster_probs1 * torch.log(cluster_probs1 + 1e-8), dim=1))
            entropy_loss2 = -torch.mean(torch.sum(cluster_probs2 * torch.log(cluster_probs2 + 1e-8), dim=1))
            
            total_loss = consistency_loss + 0.1 * (entropy_loss1 + entropy_loss2)
            
            return {
                'labels1': labels1,
                'labels2': labels2,
                'features1': pixel_features1,
                'features2': pixel_features2,
                'consistency_loss': total_loss,
                'n_clusters': self.num_clusters
            }
        
        return {
            'labels': labels1,
            'features': pixel_features1,
            'n_clusters': self.num_clusters
        }
    
    def predict(self, img):
        """Inference mode"""
        self.eval()
        with torch.no_grad():
            result = self.forward(img)
            return result['labels']