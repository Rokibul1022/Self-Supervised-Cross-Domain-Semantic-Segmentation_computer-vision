import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import numpy as np

class CityscapesDataset(Dataset):
    def __init__(self, root_dir, split='train', img_size=224, use_augmentation=True):
        self.img_dir = os.path.join(root_dir, split, 'img')
        self.label_dir = os.path.join(root_dir, split, 'label')
        self.img_size = img_size
        self.use_augmentation = use_augmentation
        
        # Get all image files (train*.png format)
        if os.path.exists(self.img_dir):
            self.images = sorted([f for f in os.listdir(self.img_dir) if f.endswith('.png')])
        else:
            self.images = []
        
        # Base transforms
        self.base_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Augmentation transforms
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
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.use_augmentation:
            img1 = self.aug_transform(image)
            img2 = self.aug_transform(image)
        else:
            img1 = self.base_transform(image)
            img2 = img1.clone()
        
        # Load mask if exists
        mask = None
        if os.path.exists(label_path):
            mask = Image.open(label_path).convert('L')
            mask = T.Resize((self.img_size, self.img_size), interpolation=T.InterpolationMode.NEAREST)(mask)
            mask = torch.from_numpy(np.array(mask)).long()
        
        return {
            'img1': img1,
            'img2': img2,
            'img': img1,
            'mask': mask,
            'img_path': img_path
        }
