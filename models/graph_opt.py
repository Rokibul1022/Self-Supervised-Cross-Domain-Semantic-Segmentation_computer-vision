import torch
import torch.nn as nn
import torch.nn.functional as F

class SinkhornGraphOptimization(nn.Module):
    def __init__(self, temperature=0.1, sinkhorn_iterations=10):
        super().__init__()
        self.temperature = temperature
        self.sinkhorn_iterations = sinkhorn_iterations
        
    def sinkhorn_knopp(self, cost_matrix, num_iters=10):
        """Sinkhorn-Knopp algorithm for optimal transport"""
        # Convert cost to similarity
        similarity = torch.exp(-cost_matrix / self.temperature)
        
        # Iterative normalization
        for _ in range(num_iters):
            # Row normalization
            similarity = similarity / (similarity.sum(dim=1, keepdim=True) + 1e-8)
            # Column normalization  
            similarity = similarity / (similarity.sum(dim=0, keepdim=True) + 1e-8)
            
        return similarity
    
    def compute_cross_image_consistency(self, features1, features2, labels1, labels2):
        """Compute cross-image consistency using Sinkhorn matching"""
        B, D, H, W = features1.shape
        
        # Flatten features
        feat1_flat = features1.view(B, D, -1).permute(0, 2, 1)  # [B, HW, D]
        feat2_flat = features2.view(B, D, -1).permute(0, 2, 1)  # [B, HW, D]
        
        labels1_flat = labels1.view(B, -1)  # [B, HW]
        labels2_flat = labels2.view(B, -1)  # [B, HW]
        
        total_loss = 0
        
        for b in range(B):
            # Get features for this batch
            feat1_b = feat1_flat[b]  # [HW, D]
            feat2_b = feat2_flat[b]  # [HW, D]
            
            # Subsample to reduce memory usage
            num_pixels = feat1_b.shape[0]
            if num_pixels > 1024:  # Limit to 1024 pixels
                indices = torch.randperm(num_pixels)[:1024]
                feat1_b = feat1_b[indices]
                feat2_b = feat2_b[indices]
                labels1_b = labels1_flat[b][indices]
                labels2_b = labels2_flat[b][indices]
            else:
                labels1_b = labels1_flat[b]
                labels2_b = labels2_flat[b]
            
            # Cosine distance matrix
            feat1_norm = F.normalize(feat1_b, dim=1)
            feat2_norm = F.normalize(feat2_b, dim=1)
            
            # Compute in chunks to avoid memory issues
            chunk_size = 256
            cost_matrix = torch.zeros(feat1_norm.shape[0], feat2_norm.shape[0], device=feat1_norm.device)
            
            for i in range(0, feat1_norm.shape[0], chunk_size):
                end_i = min(i + chunk_size, feat1_norm.shape[0])
                for j in range(0, feat2_norm.shape[0], chunk_size):
                    end_j = min(j + chunk_size, feat2_norm.shape[0])
                    cost_matrix[i:end_i, j:end_j] = 1 - torch.mm(feat1_norm[i:end_i], feat2_norm[j:end_j].t())
            
            # Apply Sinkhorn-Knopp
            transport_matrix = self.sinkhorn_knopp(cost_matrix, self.sinkhorn_iterations)
            
            # Compute consistency loss
            max_label = max(labels1_b.max(), labels2_b.max()) + 1
            labels1_onehot = F.one_hot(labels1_b.long(), num_classes=max_label).float()
            labels2_onehot = F.one_hot(labels2_b.long(), num_classes=max_label).float()
            
            # Consistency loss using transport matrix
            consistency_loss = torch.sum(transport_matrix * torch.mm(labels1_onehot, labels2_onehot.t()))
            total_loss += consistency_loss
            
        return total_loss / B
    
    def forward(self, features1, features2, labels1, labels2):
        """
        Args:
            features1, features2: [B, D, H, W] feature maps
            labels1, labels2: [B, H, W] cluster labels
        """
        consistency_loss = self.compute_cross_image_consistency(
            features1, features2, labels1, labels2
        )
        
        return consistency_loss