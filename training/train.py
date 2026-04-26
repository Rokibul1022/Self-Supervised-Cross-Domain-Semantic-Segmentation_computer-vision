import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
import argparse
from tqdm import tqdm
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import models and datasets
from models.stego_baseline import STEGOBaseline
from models.stego_plus import STEGOPlus
from datasets.cityscapes_loader import CityscapesDataset
from utils.evaluation import SegmentationEvaluator

def train_epoch(model, dataloader, optimizer, device, model_type='baseline'):
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f'Training {model_type}')
    
    for batch in pbar:
        img1 = batch['img1'].to(device)
        img2 = batch['img2'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(img1, img2)
        
        # Compute loss
        loss = outputs['consistency_loss']
        
        if model_type == 'stego_plus':
            # Add contrastive loss for STEGO++
            loss += 0.5 * outputs['contrastive_loss']
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
    
    return total_loss / len(dataloader)

def validate(model, dataloader, device):
    model.eval()
    evaluator = SegmentationEvaluator()
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validation'):
            img = batch['img1'].to(device)
            mask = batch['mask']
            
            if mask is not None:
                mask = mask.to(device)
                
                # Get predictions
                pred_labels = model.predict(img)
                
                # Update metrics
                for i in range(pred_labels.shape[0]):
                    if mask[i] is not None:
                        evaluator.update(pred_labels[i], mask[i])
    
    return evaluator.get_metrics()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', choices=['baseline', 'stego_plus'], default='baseline')
    parser.add_argument('--data_root', default='dataset/cityscapes dataset')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--save_dir', default='checkpoints')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Dataset
    train_dataset = CityscapesDataset(
        root_dir=args.data_root,
        split='train',
        img_size=args.img_size,
        use_augmentation=True
    )
    
    val_dataset = CityscapesDataset(
        root_dir=args.data_root,
        split='val',
        img_size=args.img_size,
        use_augmentation=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Model
    if args.model_type == 'baseline':
        model = STEGOBaseline(img_size=args.img_size)
    else:
        model = STEGOPlus(img_size=args.img_size, adaptive_clusters=True)
    
    model = model.to(device)
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    best_miou = 0.0
    
    for epoch in range(args.epochs):
        print(f'\\nEpoch {epoch+1}/{args.epochs}')
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device, args.model_type)
        
        # Validate
        if (epoch + 1) % 5 == 0:  # Validate every 5 epochs
            metrics = validate(model, val_loader, device)
            
            print(f'Train Loss: {train_loss:.4f}')
            print(f'Val mIoU: {metrics["mIoU"]:.4f}')
            print(f'Val Pixel Acc: {metrics["Pixel_Acc"]:.4f}')
            print(f'Val NMI: {metrics["NMI"]:.4f}')
            
            # Save best model
            if metrics['mIoU'] > best_miou:
                best_miou = metrics['mIoU']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_miou': best_miou,
                    'metrics': metrics
                }, os.path.join(args.save_dir, f'{args.model_type}_best.pth'))
        
        scheduler.step()
    
    print(f'\\nTraining completed. Best mIoU: {best_miou:.4f}')

if __name__ == '__main__':
    main()