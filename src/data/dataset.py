import torch
from torch.utils.data import Dataset
import numpy as np
import os
import glob
from PIL import Image

class LidcPatchDataset(Dataset):
    """
    Loads 3D .npy patches from our preprocessed LIDC data
    and creates a 3-channel 2D image from the 3 central slices.
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        
        self.benign_files = glob.glob(os.path.join(data_dir, 'benign', '*.npy'))
        self.malignant_files = glob.glob(os.path.join(data_dir, 'malignant', '*.npy'))
        
        self.files = self.benign_files + self.malignant_files
        self.labels = [0] * len(self.benign_files) + [1] * len(self.malignant_files)
        
        print(f"Loaded {len(self.files)} files from {data_dir}")
        print(f"Benign: {len(self.benign_files)}, Malignant: {len(self.malignant_files)}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        patch_3d = np.load(file_path).astype(np.float32)
        label = self.labels[idx]

        # Get the 3 central slices (Axial, Sagittal, Coronal)
        patch_size = patch_3d.shape[0]
        center_idx = patch_size // 2
        
        slice_axial = patch_3d[:, :, center_idx]
        slice_sagittal = patch_3d[center_idx, :, :]
        slice_coronal = patch_3d[:, center_idx, :]
        
        # Stack them into a 3-channel image (as floats in [0, 1])
        image = np.stack([slice_axial, slice_sagittal, slice_coronal], axis=0) # (3, H, W)
        
        # Convert to a PIL Image so it can work with standard torchvision transforms
        # We need to convert (C, H, W) -> (H, W, C) for PIL
        # and scale to [0, 255] as uint8
        image_pil = Image.fromarray((np.transpose(image, (1, 2, 0)) * 255).astype(np.uint8))
        
        if self.transform:
            image_pil = self.transform(image_pil)
            
        return {'image': image_pil, 'label': torch.tensor(label, dtype=torch.long)}