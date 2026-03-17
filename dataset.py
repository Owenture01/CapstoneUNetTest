import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import monai.transforms as transforms

class ProstateNpzDataset(Dataset):
    """
    PyTorch Dataset to load the 2D MRI slices and masks from .npz files.
    """
    def __init__(self, data_dir: str, augment: bool = False):
        self.data_dir = Path(data_dir)
        self.file_paths = sorted(list(self.data_dir.glob("*.npz")))
        
        if not self.file_paths:
            raise FileNotFoundError(f"No .npz files found in {self.data_dir}")

        # Basic transforms: 
        # 1. Resize everything to a standard (256, 256) so batches can stack
        # 2. Convert to tensor with standard channel dim
        self.transforms = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.EnsureType(dtype=torch.float32)
        ])

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        file_path = self.file_paths[idx]
        data = np.load(file_path)
        
        # NPZ keys from preprocess.py: 'image', 'mask'
        # Shape is (H, W). We need to add channel dim -> (1, H, W)
        image = data['image']
        mask = data['mask']

        # Add channel dimension
        image = np.expand_dims(image, axis=0) # (1, H, W)
        mask = np.expand_dims(mask, axis=0)   # (1, H, W)

        # Apply transforms
        image_tensor = self.transforms(image)
        mask_tensor = self.transforms(mask)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "path": str(file_path) # Return path to help with visualization identifying
        }

if __name__ == "__main__":
    # Quick test
    dataset = ProstateNpzDataset("data/prostate_npz/prostate_npz_val")
    sample = dataset[0]
    print(f"Dataset size: {len(dataset)}")
    print(f"Image shape: {sample['image'].shape}, dtype: {sample['image'].dtype}")
    print(f"Mask shape: {sample['mask'].shape}, dtype: {sample['mask'].dtype}")
    print(f"File path: {sample['path']}")
