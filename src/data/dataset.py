import torch
from torch.utils.data import Dataset
import numpy as np
import os
import glob
from PIL import Image

class ImageFileDataset(Dataset):
    """
    A standard dataset for reading image files (e.g., PNG)
    from a 'benign' and 'malignant' folder structure.
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        
        self.benign_files = glob.glob(os.path.join(data_dir, 'benign', '*.*'))
        self.malignant_files = glob.glob(os.path.join(data_dir, 'malignant', '*.*'))
        
        self.files = self.benign_files + self.malignant_files
        self.labels = [0] * len(self.benign_files) + [1] * len(self.malignant_files)
        
        print(f"Loaded {len(self.files)} files from {data_dir}")
        print(f"Benign: {len(self.benign_files)}, Malignant: {len(self.malignant_files)}")
        
    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        label = self.labels[idx]
        
        # Open image and ensure it's RGB
        # The PNGs are grayscale, so .convert('RGB') will stack them into 3 channels
        image_pil = Image.open(file_path).convert("RGB")
        
        if self.transform:
            image_pil = self.transform(image_pil)
            
        return {'image': image_pil, 'label': torch.tensor(label, dtype=torch.long)}