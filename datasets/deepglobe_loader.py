import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import numpy as np

class DeepGlobeDataset(Dataset):
    def __init__(self, root_dir, split='test', img_size=224, use_augmentation=False):
        self.root_dir = os.path.join(root_dir, split)
        self.img_size = img_size
        self.use_augmentation = use_augmentation
        
        self.images = sorted([f for f in os.listdir(self.root_dir) if f.endswith('_sat.jpg')])
        
        self.base_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.aug_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.root_dir, img_name)
        mask_path = os.path.join(self.root_dir, img_name.replace('_sat.jpg', '_mask.png'))
        
        image = Image.open(img_path).convert('RGB')
        
        if self.use_augmentation:
            img1 = self.aug_transform(image)
            img2 = self.aug_transform(image)
        else:
            img1 = self.base_transform(image)
            img2 = img1.clone()
        
        mask = None
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
            mask = T.Resize((self.img_size, self.img_size), interpolation=T.InterpolationMode.NEAREST)(mask)
            mask = torch.from_numpy(np.array(mask)).long()
        
        return {
            'img1': img1,
            'img2': img2,
            'img': img1,
            'mask': mask,
            'img_path': img_path
        }