import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.backbone_vit import DinoViTBackbone

class STEGOAdaptive(nn.Module):
    """Domain-adaptive STEGO with per-domain clustering"""
    
    def __init__(self, img_size=224, patch_size=16):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # Backbone
        self.backbone = DinoViTBackbone(img_size=img_size, patch_size=patch_size)
        embed_dim = self.backbone.embed_dim
        
        # Shared feature projection
        self.feature_proj = nn.Sequential(
            nn.Conv2d(embed_dim, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # Shared upsampling
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Domain-specific cluster heads
        self.cluster_heads = nn.ModuleDict({
            'cityscapes': nn.Conv2d(32, 19, 1),  # 19 Cityscapes classes
            'deepglobe': nn.Conv2d(32, 7, 1),    # 7 satellite classes
            'brats': nn.Conv2d(32, 5, 1),        # 5 MRI tissue types
            'coco': nn.Conv2d(32, 27, 1)         # 27 COCO-Stuff classes
        })
        
        # Domain classifier (for automatic domain detection)
        self.domain_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4)  # 4 domains
        )
        
        # Initialize
        for head in self.cluster_heads.values():
            nn.init.xavier_uniform_(head.weight)
            nn.init.constant_(head.bias, 0)
    
    def detect_domain(self, features):
        """Automatically detect input domain"""
        domain_logits = self.domain_classifier(features)
        domain_idx = torch.argmax(domain_logits, dim=1)
        domain_names = ['cityscapes', 'deepglobe', 'brats', 'coco']
        return [domain_names[idx] for idx in domain_idx]
    
    def forward(self, img1, img2=None, domain='cityscapes', auto_detect=False):
        B, C, H, W = img1.shape
        
        # Extract features
        patch_features1, _ = self.backbone(img1)
        features1 = self.feature_proj(patch_features1)
        
        # Auto-detect domain if requested
        if auto_detect:
            detected_domains = self.detect_domain(features1)
            domain = detected_domains[0]  # Use first batch item
        
        # Upsample
        pixel_features1 = self.upsample(features1)
        pixel_features1 = F.interpolate(pixel_features1, size=(H, W), mode='bilinear', align_corners=False)
        
        # Get domain-specific cluster logits
        cluster_head = self.cluster_heads[domain]
        cluster_logits1 = cluster_head(pixel_features1)
        
        if img2 is not None:
            # Training mode
            patch_features2, _ = self.backbone(img2)
            features2 = self.feature_proj(patch_features2)
            pixel_features2 = self.upsample(features2)
            pixel_features2 = F.interpolate(pixel_features2, size=(H, W), mode='bilinear', align_corners=False)
            
            cluster_logits2 = cluster_head(pixel_features2)
            
            loss = self.compute_loss(pixel_features1, pixel_features2, cluster_logits1, cluster_logits2)
            
            return {
                'labels1': torch.argmax(cluster_logits1, dim=1),
                'labels2': torch.argmax(cluster_logits2, dim=1),
                'logits1': cluster_logits1,
                'logits2': cluster_logits2,
                'loss': loss,
                'domain': domain
            }
        
        # Inference mode - return logits for CRF refinement
        return {
            'labels': torch.argmax(cluster_logits1, dim=1),
            'logits': cluster_logits1,
            'domain': domain,
            'n_clusters': cluster_logits1.shape[1]
        }
    
    def compute_loss(self, feat1, feat2, logits1, logits2):
        """Compute training loss"""
        # Feature consistency
        consistency_loss = F.mse_loss(F.normalize(feat1, dim=1), F.normalize(feat2, dim=1))
        
        # Cluster diversity (STRONG to prevent collapse)
        prob1 = F.softmax(logits1, dim=1).mean(dim=[0, 2, 3])
        entropy = -torch.sum(prob1 * torch.log(prob1 + 1e-8))
        diversity_loss = -3.0 * entropy  # Changed from -0.1 to -3.0
        
        # Spatial smoothness
        diff_h = torch.abs(logits1[:, :, 1:, :] - logits1[:, :, :-1, :]).mean()
        diff_w = torch.abs(logits1[:, :, :, 1:] - logits1[:, :, :, :-1]).mean()
        smooth_loss = 0.01 * (diff_h + diff_w)
        
        return consistency_loss + diversity_loss + smooth_loss
    
    def predict(self, img, domain='cityscapes', auto_detect=True):
        """Inference with domain detection"""
        self.eval()
        with torch.no_grad():
            result = self.forward(img, domain=domain, auto_detect=auto_detect)
            return result['labels']

# Domain-specific class names
DOMAIN_LABELS = {
    'cityscapes': [
        'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
        'traffic light', 'traffic sign', 'vegetation', 'terrain',
        'sky', 'person', 'rider', 'car', 'truck', 'bus',
        'train', 'motorcycle', 'bicycle'
    ],
    'deepglobe': [
        'urban', 'agriculture', 'rangeland', 'forest',
        'water', 'barren', 'road'
    ],
    'brats': [
        'background', 'necrotic core', 'edema',
        'enhancing tumor', 'non-enhancing tumor'
    ],
    'coco': [
        'person', 'vehicle', 'outdoor', 'animal', 'accessory',
        'sports', 'kitchen', 'food', 'furniture', 'electronic',
        'appliance', 'indoor', 'building', 'sky', 'ground',
        'plant', 'wall', 'floor', 'ceiling', 'window',
        'door', 'table', 'chair', 'shelf', 'light',
        'textile', 'other'
    ]
}


# ==============================
# Visualization Helper Functions
# ==============================

def generate_colormap(n_clusters):
    """Generate random colors for clusters"""
    np.random.seed(42)
    return np.random.randint(0, 255, size=(n_clusters, 3), dtype=np.uint8)


def apply_colormap(label_map, n_clusters):
    """Convert label map to colored visualization"""
    if isinstance(label_map, torch.Tensor):
        label_map = label_map.cpu().numpy()
    
    H, W = label_map.shape
    colors = generate_colormap(n_clusters)
    colored = np.zeros((H, W, 3), dtype=np.uint8)
    
    for label in range(n_clusters):
        colored[label_map == label] = colors[label]
    
    return colored


def overlay_segmentation(original_img, segmentation, alpha=0.6):
    """Blend original image with segmentation"""
    return (alpha * original_img + (1 - alpha) * segmentation).astype(np.uint8)


def predict_and_visualize(model, img_tensor, original_image):
    """
    Full inference with visualization
    
    Args:
        model: STEGOAdaptive model
        img_tensor: [1,3,H,W] normalized tensor
        original_image: [H,W,3] numpy array (RGB)
    
    Returns:
        colored_seg: [H,W,3] colored segmentation
        overlay: [H,W,3] blended result
    """
    model.eval()
    with torch.no_grad():
        output = model(img_tensor, auto_detect=True)
        labels = output['labels'][0]
        n_clusters = output['n_clusters']
    
    colored_seg = apply_colormap(labels, n_clusters)
    overlay = overlay_segmentation(original_image, colored_seg)
    
    return colored_seg, overlay
