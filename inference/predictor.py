import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import median_filter

from models.stego_baseline import STEGOBaseline
from models.stego_plus import STEGOPlus
from models.stego_fixed import STEGOFixed
from models.stego_adaptive import STEGOAdaptive, DOMAIN_LABELS
from utils.crf_refine import crf_refine, simple_edge_refine, CRF_AVAILABLE

class STEGOPredictor:
    def __init__(self, model_type='baseline', checkpoint_path=None, img_size=224, device=None, domain='auto'):
        self.model_type = model_type
        self.img_size = img_size
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.domain = domain
        
        # Load model
        if model_type == 'baseline':
            self.model = STEGOBaseline(img_size=img_size)
        elif model_type == 'stego_plus':
            self.model = STEGOPlus(img_size=img_size, adaptive_clusters=True)
        elif model_type == 'fixed':
            self.model = STEGOFixed(img_size=img_size, num_clusters=27)
        elif model_type == 'adaptive':
            self.model = STEGOAdaptive(img_size=img_size)
        else:
            self.model = STEGOFixed(img_size=img_size, num_clusters=27)
        
        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Color palette for visualization
        self.colors = self._generate_colors(50)
    
    def _generate_colors(self, num_colors):
        """Generate distinct colors for clusters"""
        colors = []
        for i in range(num_colors):
            hue = i / num_colors
            color = mcolors.hsv_to_rgb([hue, 0.8, 0.9])
            colors.append(color)
        return colors
    
    def preprocess_image(self, image):
        """Preprocess image for inference"""
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Store original size
        original_size = image.size
        
        # Apply transforms
        img_tensor = self.transform(image).unsqueeze(0)
        
        return img_tensor, original_size
    
    def segment_image(self, image, use_crf=True):
        """
        Segment image and return segmentation mask with edge refinement
        
        Args:
            image: PIL Image, numpy array, or path to image
            use_crf: Apply CRF refinement for better edges
            
        Returns:
            dict: Contains segmentation mask, colored mask, and metadata
        """
        # Store original image for CRF
        if isinstance(image, str):
            original_image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            original_image = Image.fromarray(image)
        else:
            original_image = image
        
        img_tensor, original_size = self.preprocess_image(original_image)
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad():
            # Get segmentation with logits for CRF
            if self.model_type == 'adaptive':
                auto_detect = (self.domain == 'auto')
                domain = 'cityscapes' if self.domain == 'auto' else self.domain
                result = self.model.forward(img_tensor, domain=domain, auto_detect=auto_detect)
                logits = result['logits']
                detected_domain = result['domain']
                n_clusters = result['n_clusters']
            else:
                result = self.model.forward(img_tensor)
                logits = result.get('logits', None)
                detected_domain = None
                n_clusters = logits.shape[1] if logits is not None else 27
            
            # Get probabilities
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()  # (C, H, W)
            
            # Resize probabilities to original size
            probs_resized = np.zeros((n_clusters, original_size[1], original_size[0]))
            for c in range(n_clusters):
                prob_img = Image.fromarray((probs[c] * 255).astype(np.uint8))
                prob_resized = prob_img.resize(original_size, Image.BILINEAR)
                probs_resized[c] = np.array(prob_resized) / 255.0
            
            # Normalize probabilities
            probs_resized = probs_resized / (probs_resized.sum(axis=0, keepdims=True) + 1e-8)
            
            # Apply CRF refinement for edge-aware segmentation
            original_array = np.array(original_image)
            if use_crf and CRF_AVAILABLE:
                pred_labels_resized = crf_refine(original_array, probs_resized, n_clusters, iterations=5)
            else:
                # Fallback: argmax + median filter
                pred_labels_resized = np.argmax(probs_resized, axis=0)
                pred_labels_resized = median_filter(pred_labels_resized, size=3)
            
            # Create colored visualization
            colored_mask = self._colorize_mask(pred_labels_resized)
            
            # Get cluster statistics
            unique_labels = np.unique(pred_labels_resized)
            n_clusters_actual = len(unique_labels)
            
            # Get semantic labels if using adaptive model
            semantic_labels = None
            if self.model_type == 'adaptive' and detected_domain:
                semantic_labels = self._get_semantic_labels(unique_labels, detected_domain)
            
            return {
                'segmentation_mask': pred_labels_resized,
                'colored_mask': colored_mask,
                'n_clusters': n_clusters_actual,
                'unique_labels': unique_labels.tolist(),
                'semantic_labels': semantic_labels,
                'domain': detected_domain,
                'model_type': self.model_type,
                'crf_used': use_crf and CRF_AVAILABLE
            }
    
    def _colorize_mask(self, mask):
        """Convert segmentation mask to colored visualization"""
        h, w = mask.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)
        
        unique_labels = np.unique(mask)
        for i, label in enumerate(unique_labels):
            if i < len(self.colors):
                color = np.array(self.colors[i]) * 255
                colored[mask == label] = color.astype(np.uint8)
        
        return colored
    
    def create_overlay(self, original_image, segmentation_result, alpha=0.6):
        """Create overlay of original image and segmentation"""
        if isinstance(original_image, str):
            original_image = Image.open(original_image).convert('RGB')
        elif isinstance(original_image, np.ndarray):
            original_image = Image.fromarray(original_image)
        
        # Resize original to match segmentation
        colored_mask = segmentation_result['colored_mask']
        original_resized = original_image.resize((colored_mask.shape[1], colored_mask.shape[0]))
        original_array = np.array(original_resized)
        
        # Create overlay
        overlay = (1 - alpha) * original_array + alpha * colored_mask
        overlay = overlay.astype(np.uint8)
        
        return overlay
    
    def _get_semantic_labels(self, cluster_ids, domain):
        """Map cluster IDs to semantic labels"""
        if domain not in DOMAIN_LABELS:
            return None
        
        labels = DOMAIN_LABELS[domain]
        semantic_map = {}
        for cluster_id in cluster_ids:
            if cluster_id < len(labels):
                semantic_map[int(cluster_id)] = labels[cluster_id]
            else:
                semantic_map[int(cluster_id)] = f'cluster_{cluster_id}'
        return semantic_map
    
    def batch_segment(self, image_list):
        """Segment multiple images"""
        results = []
        for image in image_list:
            result = self.segment_image(image)
            results.append(result)
        return results

# Factory function for easy model loading
def load_predictor(model_type='baseline', checkpoint_path=None, img_size=224):
    """Load STEGO predictor"""
    return STEGOPredictor(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        img_size=img_size
    )