"""
GreenAI Dataset Loader & Preprocessing
=======================================
Project: GreenAI - AI-Powered Sustainable Organic Farming and Crop Health Monitoring

This module handles:
1. Data discovery and verification for the 38 PlantVillage classes.
2. Data augmentation and normalization (train vs. validation/test).
3. PyTorch DataLoaders with train/val/test splits (80/10/10).
4. Helper functions to retrieve sample leaf images for live inference in the Web App.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision import transforms
from PIL import Image

import config


# ==============================================================================
# 1. Image Augmentations & Transforms
# ==============================================================================
def get_data_transforms() -> Dict[str, transforms.Compose]:
    """
    Returns separate transformation pipelines for training and validation/testing.
    Training uses robust agricultural augmentations (rotation, flips, color jitter)
    to simulate diverse field lighting and camera angles.
    """
    train_transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
    ])

    return {"train": train_transform, "val": eval_transform, "test": eval_transform}


# ==============================================================================
# 2. Custom PlantVillage Dataset Class
# ==============================================================================
class PlantVillageDataset(Dataset):
    """
    Custom PyTorch Dataset for PlantVillage.
    Scans the directory structure: <dataset_root>/<class_name>/<image_file>
    Maps class folder names to the standardized 38 class indices.
    """

    def __init__(
        self,
        root_dir: Optional[Path] = None,
        transform: Optional[transforms.Compose] = None,
        max_samples_per_class: Optional[int] = None,
    ):
        self.root_dir = Path(root_dir) if root_dir else config.resolve_dataset_path()
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        self.class_counts: Dict[str, int] = {cls: 0 for cls in config.ALL_38_CLASSES}

        self._scan_dataset(max_samples_per_class)

    def _scan_dataset(self, max_samples_per_class: Optional[int]):
        """Finds all valid images in the 38 class folders."""
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}

        if not self.root_dir.exists():
            print(f"[Warning] Dataset path not found: {self.root_dir}")
            return

        # Scan for each of the 38 classes
        for class_name in config.ALL_38_CLASSES:
            class_folder = self.root_dir / class_name
            if not class_folder.exists() or not class_folder.is_dir():
                # Try case-insensitive matching
                matched = None
                for d in self.root_dir.iterdir():
                    if d.is_dir() and d.name.lower() == class_name.lower():
                        matched = d
                        break
                class_folder = matched

            if class_folder and class_folder.exists():
                images = [
                    f for f in class_folder.iterdir()
                    if f.is_file() and f.suffix in valid_extensions
                ]
                if max_samples_per_class:
                    images = images[:max_samples_per_class]

                class_idx = config.CLASS_TO_IDX[class_name]
                for img_path in images:
                    self.samples.append((img_path, class_idx))
                self.class_counts[class_name] = len(images)

        print(f"[Dataset] Successfully loaded {len(self.samples)} images across {len(self.class_counts)} classes.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Fallback black image if corrupted
            image = Image.new("RGB", config.IMAGE_SIZE, color=(0, 0, 0))

        if self.transform:
            image = self.transform(image)

        return image, label


# ==============================================================================
# 3. DataLoaders Factory (Train / Val / Test Split)
# ==============================================================================
def create_dataloaders(
    root_dir: Optional[Path] = None,
    batch_size: int = config.BATCH_SIZE,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, PlantVillageDataset]:
    """
    Creates train (80%), validation (10%), and test (10%) DataLoaders.
    """
    transforms_dict = get_data_transforms()

    # Load complete dataset
    full_dataset = PlantVillageDataset(
        root_dir=root_dir,
        transform=None,  # We'll apply split-specific transforms via wrapped subsets
        max_samples_per_class=max_samples_per_class,
    )

    total_len = len(full_dataset)
    if total_len == 0:
        raise ValueError(
            f"No images found in dataset directory: {full_dataset.root_dir}\n"
            f"Please verify that the unzipped PlantVillage dataset exists at this path."
        )

    # Compute split lengths
    val_len = int(total_len * config.VAL_RATIO)
    test_len = int(total_len * config.TEST_RATIO)
    train_len = total_len - val_len - test_len

    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    train_sub, val_sub, test_sub = random_split(
        full_dataset, [train_len, val_len, test_len], generator=generator
    )

    # Wrapper to apply distinct transforms
    class TransformedSubset(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            img_path, label = self.subset.dataset.samples[self.subset.indices[idx]]
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, label

    train_data = TransformedSubset(train_sub, transforms_dict["train"])
    val_data = TransformedSubset(val_sub, transforms_dict["val"])
    test_data = TransformedSubset(test_sub, transforms_dict["test"])

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader, full_dataset


# ==============================================================================
# 4. Helper: Get Random Sample Images for UI Demonstration
# ==============================================================================
def get_sample_images_for_demo(num_samples: int = 10) -> List[Tuple[Path, str]]:
    """Returns a list of (image_path, class_name) for quick testing in the web app."""
    dataset_dir = config.resolve_dataset_path()
    samples = []
    if not dataset_dir.exists():
        return samples

    classes = [c for c in config.ALL_38_CLASSES if (dataset_dir / c).exists()]
    random.seed(config.RANDOM_SEED)
    selected_classes = random.sample(classes, min(num_samples, len(classes)))

    for cls in selected_classes:
        cls_dir = dataset_dir / cls
        images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.JPG")) + list(cls_dir.glob("*.png"))
        if images:
            samples.append((random.choice(images), cls))

    return samples
