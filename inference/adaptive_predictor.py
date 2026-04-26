import torch
import torch.nn.functional as F
import numpy as np
from skimage.segmentation import slic, watershed
from skimage.filters import sobel
from skimage.morphology import closing, square
from scipy import ndimage

class AdaptiveSTEGOPredictor:
    """Content-adaptive segmentation with variable number of segments"""
    
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
    
    @torch.no_grad()
    def predict(self, img_tensor, original_image, n_segments=25):
        """
        Careful pixel aggregation using watershed on learned features
        Preserves object boundaries while grouping similar pixels
        
        Args:
            img_tensor: [1,3,H,W] normalized tensor
            original_image: PIL Image (RGB)
            n_segments: Target segments (15-30)
            
        Returns:
            segments: [H,W] with object-level boundaries
            n_segments: Actual number of segments
        """
        B, C, H, W = img_tensor.shape
        img_tensor = img_tensor.to(self.device)
        
        # Get RGB image
        img_rgb = np.array(original_image.resize((W, H))) / 255.0
        
        # Extract learned features
        patch_features, _ = self.model.backbone(img_tensor)
        features = self.model.feature_proj(patch_features)
        pixel_features = self.model.upsample(features)
        pixel_features = F.interpolate(pixel_features, size=(H, W), mode='bilinear', align_corners=False)
        pixel_features = F.normalize(pixel_features, dim=1)
        feat_map = pixel_features[0].cpu().numpy()  # [C,H,W]
        
        # Compute feature distance map (for watershed)
        feat_magnitude = np.linalg.norm(feat_map, axis=0)
        
        # Get edge map from RGB
        edges = sobel(img_rgb.mean(axis=2))
        
        # Combine feature distance + edges for watershed elevation
        elevation = edges + 0.3 * (1 - feat_magnitude / feat_magnitude.max())
        
        # Create markers using SLIC (seeds for watershed)
        markers = slic(img_rgb, n_segments=n_segments, compactness=20, 
                      sigma=1, start_label=1, channel_axis=2)
        
        # Refine markers using learned features
        markers_refined = self._refine_markers(markers, feat_map, threshold=0.3)
        
        # Watershed segmentation (careful pixel aggregation)
        segments = watershed(elevation, markers_refined, compactness=0.001)
        
        # Post-process: merge very small regions
        segments = self._merge_small_regions(segments, min_size=50)
        
        n_final = len(np.unique(segments))
        
        return segments, n_final
    
    def _refine_markers(self, markers, feat_map, threshold=0.3):
        """Merge markers with very similar features"""
        unique_labels = np.unique(markers)
        
        # Compute centroids
        centroids = {}
        for label in unique_labels:
            if label == 0:
                continue
            mask = markers == label
            centroids[label] = feat_map[:, mask].mean(axis=1)
        
        # Merge similar markers
        merged = markers.copy()
        for i, label_i in enumerate(unique_labels):
            if label_i == 0:
                continue
            for label_j in unique_labels:
                if label_j <= label_i or label_j == 0:
                    continue
                sim = np.dot(centroids[label_i], centroids[label_j])
                if sim > (1 - threshold):
                    merged[merged == label_j] = label_i
        
        # Relabel
        unique_merged = np.unique(merged)
        for new_label, old_label in enumerate(unique_merged):
            merged[merged == old_label] = new_label
        
        return merged
    
    def _merge_small_regions(self, segments, min_size=50):
        """Merge regions smaller than min_size into neighbors"""
        unique_labels = np.unique(segments)
        
        for label in unique_labels:
            if label == 0:
                continue
            mask = segments == label
            if mask.sum() < min_size:
                # Find neighbor with most similar label
                dilated = ndimage.binary_dilation(mask)
                boundary = dilated & ~mask
                neighbors = segments[boundary]
                if len(neighbors) > 0:
                    neighbor_label = np.bincount(neighbors[neighbors != label]).argmax()
                    segments[mask] = neighbor_label
        
        # Relabel
        unique_final = np.unique(segments)
        for new_label, old_label in enumerate(unique_final):
            segments[segments == old_label] = new_label
        
        return segments
    

    
    def visualize(self, segments, n_segments):
        """Generate colored visualization"""
        np.random.seed(42)
        colors = np.random.randint(0, 255, size=(n_segments, 3), dtype=np.uint8)
        
        H, W = segments.shape
        colored = np.zeros((H, W, 3), dtype=np.uint8)
        
        for label in range(n_segments):
            colored[segments == label] = colors[label]
        
        return colored
