import torch
import torch.nn as nn
import torch.nn.functional as F

class PixelContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        
    def forward(self, features1, features2):
        """
        Pixel-level contrastive loss using InfoNCE
        Args:
            features1, features2: [B, D, H, W] normalized feature maps from augmented pairs
        """
        B, D, H, W = features1.shape
        
        # Flatten spatial dimensions
        feat1 = features1.view(B, D, -1).permute(0, 2, 1)  # [B, HW, D]
        feat2 = features2.view(B, D, -1).permute(0, 2, 1)  # [B, HW, D]
        
        # Normalize features
        feat1 = F.normalize(feat1, dim=2)
        feat2 = F.normalize(feat2, dim=2)
        
        total_loss = 0
        
        for b in range(B):
            # Get features for this batch
            f1 = feat1[b]  # [HW, D]
            f2 = feat2[b]  # [HW, D]
            
            # Compute similarity matrices
            # Positive pairs: same spatial location
            pos_sim = torch.sum(f1 * f2, dim=1)  # [HW]
            
            # Negative pairs: different spatial locations within same image
            neg_sim1 = torch.mm(f1, f1.t())  # [HW, HW]
            neg_sim2 = torch.mm(f2, f2.t())  # [HW, HW]
            
            # Remove diagonal (self-similarity)
            mask = torch.eye(H*W, device=f1.device).bool()
            neg_sim1.masked_fill_(mask, -float('inf'))
            neg_sim2.masked_fill_(mask, -float('inf'))
            
            # Compute InfoNCE loss for each pixel
            pixel_losses = []
            
            for i in range(H*W):
                # Positive logit
                pos_logit = pos_sim[i] / self.temperature
                
                # Negative logits
                neg_logits1 = neg_sim1[i] / self.temperature
                neg_logits2 = neg_sim2[i] / self.temperature
                
                # Combine all logits
                logits = torch.cat([pos_logit.unsqueeze(0), neg_logits1, neg_logits2])
                
                # InfoNCE loss (positive is at index 0)
                labels = torch.zeros(1, dtype=torch.long, device=f1.device)
                loss = F.cross_entropy(logits.unsqueeze(0), labels)
                pixel_losses.append(loss)
            
            batch_loss = torch.stack(pixel_losses).mean()
            total_loss += batch_loss
            
        return total_loss / B

class MultiScaleContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.pixel_contrastive = PixelContrastiveLoss(temperature)
        
    def forward(self, features1_list, features2_list):
        """
        Multi-scale contrastive loss
        Args:
            features1_list, features2_list: List of feature maps at different scales
        """
        total_loss = 0
        
        for feat1, feat2 in zip(features1_list, features2_list):
            loss = self.pixel_contrastive(feat1, feat2)
            total_loss += loss
            
        return total_loss / len(features1_list)