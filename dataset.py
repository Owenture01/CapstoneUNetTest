import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from monai.transforms import AsDiscrete # ADDED
import monai.transforms as transforms

class ProstateNpzDataset(Dataset):
    """
    PyTorch Dataset to load the 2D MRI slices and masks from .npz files.
    """
    def __init__(self, data_dir: str, augment: bool = False, num_classes: int = 7):
        self.data_dir = Path(data_dir)
        self.file_paths = sorted(list(self.data_dir.glob("*.npz")))
        self.num_classes = num_classes
        
        if not self.file_paths:
            raise FileNotFoundError(f"No .npz files found in {self.data_dir}")

        # Basic transforms for images: resize and type conversion
        self.img_transforms = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.EnsureType(dtype=torch.float32)
        ])

        # Transforms for masks:
        # Resize using nearest neighbor so we don't interpolate class integers!
        self.mask_transforms = transforms.Compose([
            transforms.Resize((256, 256), mode="nearest"),
            transforms.EnsureType(dtype=torch.int64) # required dtype for one-hot
        ])
        
        # We define a dedicated MONAI transform to convert the 1-channel integer mask 
        # into a C-channel one-hot encoded mask
        self.one_hot_transform = AsDiscrete(to_onehot=num_classes)

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        file_path = self.file_paths[idx]
        data = np.load(file_path)
        
        # Shape is (H, W). We need to add channel dim -> (1, H, W)
        image = data['image']
        mask = data['mask']

        # Add channel dimension
        image = np.expand_dims(image, axis=0) # (1, H, W)
        mask = np.expand_dims(mask, axis=0)   # (1, H, W)

        # Apply transforms separately (images need floats, masks need ints)
        image_tensor = self.img_transforms(image)
        mask_tensor = self.mask_transforms(mask)
        
        # Convert the integer label tensor (1, H, W) to a one-hot mapping (C, H, W)
        # where C = 7 (background + 6 foreground items)
        # AsDiscrete expects the class channel to be first, so it transforms [1, H, W] to [7, H, W]
        mask_one_hot = self.one_hot_transform(mask_tensor)

        return {
            "image": image_tensor,
            "mask": mask_one_hot,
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
