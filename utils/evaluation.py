import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score
import torch.nn.functional as F

def hungarian_matching(pred_labels, gt_labels):
    """Hungarian algorithm for optimal label matching"""
    pred_labels = pred_labels.cpu().numpy().flatten()
    gt_labels = gt_labels.cpu().numpy().flatten()
    
    # Get unique labels
    pred_unique = np.unique(pred_labels)
    gt_unique = np.unique(gt_labels)
    
    # Create cost matrix
    cost_matrix = np.zeros((len(pred_unique), len(gt_unique)))
    
    for i, pred_label in enumerate(pred_unique):
        for j, gt_label in enumerate(gt_unique):
            # Intersection over Union as cost (negative for minimization)
            pred_mask = (pred_labels == pred_label)
            gt_mask = (gt_labels == gt_label)
            
            intersection = np.sum(pred_mask & gt_mask)
            union = np.sum(pred_mask | gt_mask)
            
            if union > 0:
                iou = intersection / union
                cost_matrix[i, j] = -iou  # Negative for minimization
            else:
                cost_matrix[i, j] = 0
    
    # Solve assignment problem
    row_indices, col_indices = linear_sum_assignment(cost_matrix)
    
    # Create mapping
    label_mapping = {}
    for i, j in zip(row_indices, col_indices):
        label_mapping[pred_unique[i]] = gt_unique[j]
    
    # Apply mapping
    matched_pred = np.copy(pred_labels)
    for pred_label, gt_label in label_mapping.items():
        matched_pred[pred_labels == pred_label] = gt_label
    
    return matched_pred

def compute_miou(pred_labels, gt_labels, num_classes=None):
    """Compute mean Intersection over Union"""
    if isinstance(pred_labels, torch.Tensor):
        pred_labels = pred_labels.cpu().numpy()
    if isinstance(gt_labels, torch.Tensor):
        gt_labels = gt_labels.cpu().numpy()
    
    # Apply Hungarian matching
    matched_pred = hungarian_matching(torch.from_numpy(pred_labels), torch.from_numpy(gt_labels))
    
    if num_classes is None:
        num_classes = max(np.max(matched_pred), np.max(gt_labels)) + 1
    
    ious = []
    for class_id in range(num_classes):
        pred_mask = (matched_pred == class_id)
        gt_mask = (gt_labels == class_id)
        
        intersection = np.sum(pred_mask & gt_mask)
        union = np.sum(pred_mask | gt_mask)
        
        if union > 0:
            iou = intersection / union
            ious.append(iou)
    
    return np.mean(ious) if ious else 0.0

def compute_pixel_accuracy(pred_labels, gt_labels):
    """Compute pixel accuracy after Hungarian matching"""
    if isinstance(pred_labels, torch.Tensor):
        pred_labels = pred_labels.cpu().numpy()
    if isinstance(gt_labels, torch.Tensor):
        gt_labels = gt_labels.cpu().numpy()
    
    # Apply Hungarian matching
    matched_pred = hungarian_matching(torch.from_numpy(pred_labels), torch.from_numpy(gt_labels))
    
    accuracy = np.mean(matched_pred == gt_labels)
    return accuracy

def compute_nmi(pred_labels, gt_labels):
    """Compute Normalized Mutual Information"""
    if isinstance(pred_labels, torch.Tensor):
        pred_labels = pred_labels.cpu().numpy().flatten()
    if isinstance(gt_labels, torch.Tensor):
        gt_labels = gt_labels.cpu().numpy().flatten()
    
    return normalized_mutual_info_score(gt_labels, pred_labels)

class SegmentationEvaluator:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_miou = 0.0
        self.total_pixel_acc = 0.0
        self.total_nmi = 0.0
        self.count = 0
    
    def update(self, pred_labels, gt_labels):
        """Update metrics with new predictions"""
        miou = compute_miou(pred_labels, gt_labels)
        pixel_acc = compute_pixel_accuracy(pred_labels, gt_labels)
        nmi = compute_nmi(pred_labels, gt_labels)
        
        self.total_miou += miou
        self.total_pixel_acc += pixel_acc
        self.total_nmi += nmi
        self.count += 1
    
    def get_metrics(self):
        """Get average metrics"""
        if self.count == 0:
            return {'mIoU': 0.0, 'Pixel_Acc': 0.0, 'NMI': 0.0}
        
        return {
            'mIoU': self.total_miou / self.count,
            'Pixel_Acc': self.total_pixel_acc / self.count,
            'NMI': self.total_nmi / self.count
        }