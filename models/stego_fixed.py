import torch
import torch.nn as nn
import torch.nn.functional as F
from models.backbone_vit import DinoViTBackbone

class STEGOFixed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, num_clusters=27):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_clusters = num_clusters
        
        # Backbone
        self.backbone = DinoViTBackbone(img_size=img_size, patch_size=patch_size)
        embed_dim = self.backbone.embed_dim
        
        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Conv2d(embed_dim, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # Upsampling
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Clustering head with proper initialization
        self.cluster_head = nn.Conv2d(32, num_clusters, kernel_size=1)
        
        # Initialize cluster head to encourage diversity
        nn.init.xavier_uniform_(self.cluster_head.weight)
        nn.init.constant_(self.cluster_head.bias, 0)
        
    def forward(self, img1, img2=None, return_features=False):
        B, C, H, W = img1.shape
        
        # Extract features
        patch_features1, _ = self.backbone(img1)
        
        # Project and upsample
        features1 = self.feature_proj(patch_features1)
        pixel_features1 = self.upsample(features1)
        pixel_features1 = F.interpolate(pixel_features1, size=(H, W), mode='bilinear', align_corners=False)
        
        # Get cluster logits
        cluster_logits1 = self.cluster_head(pixel_features1)
        
        if return_features:
            return pixel_features1
        
        if img2 is not None:
            # Process second image
            patch_features2, _ = self.backbone(img2)
            features2 = self.feature_proj(patch_features2)
            pixel_features2 = self.upsample(features2)
            pixel_features2 = F.interpolate(pixel_features2, size=(H, W), mode='bilinear', align_corners=False)
            
            cluster_logits2 = self.cluster_head(pixel_features2)
            
            # STEGO losses
            loss = self.compute_stego_loss(
                pixel_features1, pixel_features2,
                cluster_logits1, cluster_logits2
            )
            
            # Get predictions
            labels1 = torch.argmax(cluster_logits1, dim=1)
            labels2 = torch.argmax(cluster_logits2, dim=1)
            
            return {
                'labels1': labels1,
                'labels2': labels2,
                'features1': pixel_features1,
                'features2': pixel_features2,
                'consistency_loss': loss,
                'n_clusters': self.num_clusters
            }
        
        # Inference mode
        labels = torch.argmax(cluster_logits1, dim=1)
        return {
            'labels': labels,
            'features': pixel_features1,
            'logits': cluster_logits1,
            'n_clusters': self.num_clusters
        }
    
    def compute_stego_loss(self, feat1, feat2, logits1, logits2):
        """Compute STEGO loss with proper cluster diversity"""
        
        # 1. Feature consistency loss
        feat1_norm = F.normalize(feat1, dim=1)
        feat2_norm = F.normalize(feat2, dim=1)
        consistency_loss = F.mse_loss(feat1_norm, feat2_norm)
        
        # 2. Cluster assignment consistency
        prob1 = F.softmax(logits1, dim=1)
        prob2 = F.softmax(logits2, dim=1)
        
        # Cross-entropy between probability distributions
        assignment_loss = F.kl_div(
            F.log_softmax(logits1, dim=1),
            F.softmax(logits2.detach(), dim=1),
            reduction='batchmean'
        )
        
        # 3. Cluster diversity loss (prevent collapse)
        # Encourage uniform cluster distribution
        mean_prob1 = prob1.mean(dim=[0, 2, 3])  # Average over batch and spatial dims
        mean_prob2 = prob2.mean(dim=[0, 2, 3])
        
        # Entropy of cluster distribution (higher = more diverse)
        entropy1 = -torch.sum(mean_prob1 * torch.log(mean_prob1 + 1e-8))
        entropy2 = -torch.sum(mean_prob2 * torch.log(mean_prob2 + 1e-8))
        
        # Encourage high entropy (diverse clusters)
        diversity_loss = -0.1 * (entropy1 + entropy2)
        
        # 4. Spatial smoothness (encourage spatial coherence)
        def spatial_loss(logits):
            # Penalize rapid changes in cluster assignments
            diff_h = torch.abs(logits[:, :, 1:, :] - logits[:, :, :-1, :])
            diff_w = torch.abs(logits[:, :, :, 1:] - logits[:, :, :, :-1])
            return diff_h.mean() + diff_w.mean()
        
        smooth_loss = 0.01 * (spatial_loss(logits1) + spatial_loss(logits2))
        
        # Combine losses
        total_loss = consistency_loss + 0.5 * assignment_loss + diversity_loss + smooth_loss
        
        return total_loss
    
    def predict(self, img):
        """Inference with post-processing"""
        self.eval()
        with torch.no_grad():
            result = self.forward(img)
            logits = result['logits']
            
            # Apply temperature scaling for sharper predictions
            temperature = 0.1
            sharp_logits = logits / temperature
            labels = torch.argmax(sharp_logits, dim=1)
            
            return labels