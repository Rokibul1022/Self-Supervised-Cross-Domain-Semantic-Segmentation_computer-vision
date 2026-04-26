"""
COCO 2017 Dataset Loader for STEGO Training
118K training images with 80 object categories
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import numpy as np

class COCODataset(Dataset):
    """COCO 2017 dataset for self-supervised training"""
    
    def __init__(self, root_dir='dataset/coco2017/train2017', img_size=224, use_augmentation=True, max_images=None):
        """
        Args:
            root_dir: Path to COCO train2017 folder
            img_size: Image size for training
            use_augmentation: Apply data augmentation
            max_images: Limit number of images (None = use all)
        """
        self.root_dir = root_dir
        self.img_size = img_size
        self.use_augmentation = use_augmentation
        
        # Get all COCO images
        if os.path.exists(root_dir):
            all_images = sorted([f for f in os.listdir(root_dir) if f.endswith('.jpg')])
            if max_images:
                self.images = all_images[:max_images]
            else:
                self.images = all_images
        else:
            self.images = []
            print(f"⚠️ COCO directory not found: {root_dir}")
        
        # Base transform
        self.base_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Augmentation transform
        self.aug_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.root_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            # If image fails to load, return a black image
            image = Image.new('RGB', (self.img_size, self.img_size))
        
        # Apply transforms
        if self.use_augmentation:
            img1 = self.aug_transform(image)
            img2 = self.aug_transform(image)
        else:
            img1 = self.base_transform(image)
            img2 = img1.clone()
        
        return {
            'img1': img1,
            'img2': img2,
            'img': img1,
            'mask': None,  # No labels for self-supervised learning
            'img_path': img_path
        }


class COCOValDataset(Dataset):
    """COCO 2017 validation dataset"""
    
    def __init__(self, root_dir='dataset/coco2017/val2017', img_size=224):
        self.root_dir = root_dir
        self.img_size = img_size
        
        if os.path.exists(root_dir):
            self.images = sorted([f for f in os.listdir(root_dir) if f.endswith('.jpg')])
        else:
            self.images = []
        
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.root_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
            img_tensor = self.transform(image)
        except:
            img_tensor = torch.zeros(3, self.img_size, self.img_size)
        
        return {
            'img': img_tensor,
            'mask': None,
            'img_path': img_path
        }
