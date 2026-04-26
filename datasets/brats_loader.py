import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import numpy as np

class BraTSDataset(Dataset):
    """Brain Tumor MRI Dataset - JPG format"""
    def __init__(self, root_dir, split='Training', img_size=224, use_augmentation=False):
        self.root_dir = os.path.join(root_dir, split)
        self.img_size = img_size
        self.use_augmentation = use_augmentation
        
        # Get all subdirectories (glioma, meningioma, notumor, pituitary)
        self.images = []
        if os.path.exists(self.root_dir):
            for subdir in os.listdir(self.root_dir):
                subdir_path = os.path.join(self.root_dir, subdir)
                if os.path.isdir(subdir_path):
                    for img_file in os.listdir(subdir_path):
                        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                            self.images.append({
                                'path': os.path.join(subdir_path, img_file),
                                'category': subdir
                            })
        
        self.base_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.aug_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_data = self.images[idx]
        img_path = img_data['path']
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.use_augmentation:
            img1 = self.aug_transform(image)
            img2 = self.aug_transform(image)
        else:
            img1 = self.base_transform(image)
            img2 = img1.clone()
        
        # Create dummy mask (category as label)
        category_map = {'glioma': 1, 'meningioma': 2, 'notumor': 0, 'pituitary': 3}
        label = category_map.get(img_data['category'], 0)
        mask = torch.ones(self.img_size, self.img_size, dtype=torch.long) * label
        
        return {
            'img1': img1,
            'img2': img2,
            'img': img1,
            'mask': mask,
            'category': img_data['category'],
            'img_path': img_path
        }
