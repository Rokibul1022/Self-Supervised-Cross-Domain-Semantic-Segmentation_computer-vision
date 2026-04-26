import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import argparse
from tqdm import tqdm
import numpy as np

from models.stego_baseline import STEGOBaseline
from models.stego_plus import STEGOPlus
from datasets.cityscapes_loader import CityscapesDataset
from datasets.deepglobe_loader import DeepGlobeDataset
from datasets.brats_loader import BraTSDataset
from utils.evaluation import SegmentationEvaluator

def evaluate_dataset(model, dataloader, device, dataset_name):
    """Evaluate model on a specific dataset"""
    model.eval()
    evaluator = SegmentationEvaluator()
    
    print(f'\\nEvaluating on {dataset_name}...')
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f'Evaluating {dataset_name}'):
            if 'img' in batch:
                img = batch['img'].to(device)
            else:
                img = batch['img1'].to(device)
            
            mask = batch['mask']
            
            # Get predictions
            pred_labels = model.predict(img)
            
            # Update metrics for samples with masks
            for i in range(pred_labels.shape[0]):
                if mask is not None and mask[i] is not None:
                    evaluator.update(pred_labels[i], mask[i])
    
    metrics = evaluator.get_metrics()
    
    print(f'{dataset_name} Results:')
    print(f'  mIoU: {metrics["mIoU"]:.4f}')
    print(f'  Pixel Accuracy: {metrics["Pixel_Acc"]:.4f}')
    print(f'  NMI: {metrics["NMI"]:.4f}')
    
    return metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', choices=['baseline', 'stego_plus'], required=True)
    parser.add_argument('--checkpoint_path', required=True)
    parser.add_argument('--cityscapes_root', default='dataset/cityscapes dataset')
    parser.add_argument('--deepglobe_root', default='dataset/DeepGlobe Road Extraction')
    parser.add_argument('--brats_root', default='dataset/Brain Tumor MRI')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--datasets', nargs='+', choices=['cityscapes', 'deepglobe', 'brats'], 
                       default=['cityscapes', 'deepglobe', 'brats'])
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load model
    if args.model_type == 'baseline':
        model = STEGOBaseline(img_size=args.img_size)
    else:
        model = STEGOPlus(img_size=args.img_size, adaptive_clusters=True)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f'Loaded {args.model_type} model from {args.checkpoint_path}')
    print(f'Best training mIoU: {checkpoint.get("best_miou", "N/A")}')
    
    # Results storage
    all_results = {}
    
    # Evaluate on each dataset
    if 'cityscapes' in args.datasets:
        # Cityscapes validation set
        cityscapes_dataset = CityscapesDataset(
            root_dir=args.cityscapes_root,
            split='val',
            img_size=args.img_size,
            use_augmentation=False
        )
        
        cityscapes_loader = DataLoader(
            cityscapes_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4
        )
        
        cityscapes_results = evaluate_dataset(model, cityscapes_loader, device, 'Cityscapes')
        all_results['Cityscapes'] = cityscapes_results
    
    if 'deepglobe' in args.datasets:
        # DeepGlobe test set
        deepglobe_dataset = DeepGlobeDataset(
            root_dir=args.deepglobe_root,
            split='test',
            img_size=args.img_size
        )
        
        deepglobe_loader = DataLoader(
            deepglobe_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4
        )
        
        deepglobe_results = evaluate_dataset(model, deepglobe_loader, device, 'DeepGlobe')
        all_results['DeepGlobe'] = deepglobe_results
    
    if 'brats' in args.datasets:
        # BraTS dataset
        try:
            brats_dataset = BraTSDataset(
                root_dir=args.brats_root,
                split='Training',
                img_size=args.img_size,
                slice_range=(60, 90)  # Focus on middle slices
            )
            
            brats_loader = DataLoader(
                brats_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=2  # Reduce workers for memory
            )
            
            brats_results = evaluate_dataset(model, brats_loader, device, 'BraTS')
            all_results['BraTS'] = brats_results
            
        except Exception as e:
            print(f'Error loading BraTS dataset: {e}')
            print('Skipping BraTS evaluation')
    
    # Print summary
    print('\\n' + '='*50)
    print('EVALUATION SUMMARY')
    print('='*50)
    print(f'Model: {args.model_type.upper()}')
    print('-'*50)
    
    for dataset_name, results in all_results.items():
        print(f'{dataset_name:12} | mIoU: {results["mIoU"]:.4f} | Acc: {results["Pixel_Acc"]:.4f} | NMI: {results["NMI"]:.4f}')
    
    # Save results
    results_file = f'evaluation_results_{args.model_type}.txt'
    with open(results_file, 'w') as f:
        f.write(f'Model: {args.model_type}\\n')
        f.write(f'Checkpoint: {args.checkpoint_path}\\n\\n')
        
        for dataset_name, results in all_results.items():
            f.write(f'{dataset_name}:\\n')
            f.write(f'  mIoU: {results["mIoU"]:.4f}\\n')
            f.write(f'  Pixel Accuracy: {results["Pixel_Acc"]:.4f}\\n')
            f.write(f'  NMI: {results["NMI"]:.4f}\\n\\n')
    
    print(f'\\nResults saved to {results_file}')

if __name__ == '__main__':
    main()