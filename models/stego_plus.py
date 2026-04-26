import torch
import torch.nn as nn
import torch.nn.functional as F
from models.backbone_vit import DinoViTBackbone

class STEGOPlus(nn.Module):
    def __init__(self, img_size=224, patch_size=16, adaptive_clusters=False):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.adaptive_clusters = adaptive_clusters
        self.num_clusters = 20  # More clusters for STEGO++
        
        # Backbone
        self.backbone = DinoViTBackbone(img_size=img_size, patch_size=patch_size)
        embed_dim = self.backbone.embed_dim
        
        # Multi-scale projections
        self.early_proj = nn.Conv2d(embed_dim, 128, 1)
        self.mid_proj = nn.Conv2d(embed_dim, 128, 1)
        self.late_proj = nn.Conv2d(embed_dim, 128, 1)
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(384, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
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
        
        # Clustering head
        self.cluster_head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, self.num_clusters, kernel_size=1)
        )
        
    def multi_scale_fusion(self, patch_features, intermediate_features):
        """Fuse multi-scale features"""
        early_feat = self.early_proj(intermediate_features[0])
        mid_feat = self.mid_proj(intermediate_features[1])
        late_feat = self.late_proj(patch_features)
        
        fused = torch.cat([early_feat, mid_feat, late_feat], dim=1)
        fused = self.fusion(fused)
        
        return fused, [early_feat, mid_feat, late_feat]
    
    def contrastive_loss(self, feat1, feat2):
        """Simplified contrastive loss"""
        # Normalize features
        feat1_norm = F.normalize(feat1, dim=1)
        feat2_norm = F.normalize(feat2, dim=1)
        
        # Positive pairs (same spatial location)
        pos_sim = F.cosine_similarity(feat1_norm, feat2_norm, dim=1)
        pos_loss = -torch.mean(torch.log(torch.sigmoid(pos_sim) + 1e-8))
        
        return pos_loss
    
    def forward(self, img1, img2=None, return_features=False):
        B, C, H, W = img1.shape
        
        # Extract multi-scale features
        patch_features1, intermediate_features1 = self.backbone(img1)
        fused_features1, scale_features1 = self.multi_scale_fusion(patch_features1, intermediate_features1)
        
        # Upsample
        pixel_features1 = self.upsample(fused_features1)
        pixel_features1 = F.interpolate(pixel_features1, size=(H, W), mode='bilinear', align_corners=False)
        
        # Clustering
        cluster_logits1 = self.cluster_head(pixel_features1)
        labels1 = torch.argmax(cluster_logits1, dim=1)
        
        if return_features:
            return pixel_features1
        
        if img2 is not None:
            # Process second image
            patch_features2, intermediate_features2 = self.backbone(img2)
            fused_features2, scale_features2 = self.multi_scale_fusion(patch_features2, intermediate_features2)
            
            pixel_features2 = self.upsample(fused_features2)
            pixel_features2 = F.interpolate(pixel_features2, size=(H, W), mode='bilinear', align_corners=False)
            
            cluster_logits2 = self.cluster_head(pixel_features2)
            labels2 = torch.argmax(cluster_logits2, dim=1)
            
            # Consistency loss
            consistency_loss = F.mse_loss(
                F.normalize(pixel_features1, dim=1),
                F.normalize(pixel_features2, dim=1)
            )
            
            # Multi-scale contrastive loss
            contrastive_loss = 0
            for f1, f2 in zip(scale_features1, scale_features2):
                contrastive_loss += self.contrastive_loss(f1, f2)
            contrastive_loss /= len(scale_features1)
            
            # Entropy loss for diversity
            cluster_probs1 = F.softmax(cluster_logits1, dim=1)
            cluster_probs2 = F.softmax(cluster_logits2, dim=1)
            
            entropy_loss1 = -torch.mean(torch.sum(cluster_probs1 * torch.log(cluster_probs1 + 1e-8), dim=1))
            entropy_loss2 = -torch.mean(torch.sum(cluster_probs2 * torch.log(cluster_probs2 + 1e-8), dim=1))
            
            total_loss = consistency_loss + 0.5 * contrastive_loss + 0.1 * (entropy_loss1 + entropy_loss2)
            
            return {
                'labels1': labels1,
                'labels2': labels2,
                'features1': pixel_features1,
                'features2': pixel_features2,
                'consistency_loss': total_loss,
                'contrastive_loss': contrastive_loss,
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