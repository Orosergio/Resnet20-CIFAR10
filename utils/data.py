from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def get_cifar10_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_transform, test_transform


def get_cifar10_loaders(
    data_dir: str | Path,
    batch_size: int = 128,
    num_workers: int = 2,
    download: bool = True,
    validation_split: float = 0.0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    data_dir = Path(data_dir)
    train_transform, test_transform = get_cifar10_transforms()

    full_train_set = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=download,
        transform=train_transform,
    )
    test_set = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=download,
        transform=test_transform,
    )

    validation_loader = None
    train_set = full_train_set
    if validation_split > 0:
        if not 0 < validation_split < 1:
            raise ValueError("validation_split must be between 0 and 1.")
        validation_size = int(len(full_train_set) * validation_split)
        train_size = len(full_train_set) - validation_size
        generator = torch.Generator().manual_seed(seed)
        train_set, validation_set = random_split(
            full_train_set,
            [train_size, validation_size],
            generator=generator,
        )
        validation_loader = DataLoader(
            validation_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader, validation_loader


def get_class_names() -> list[str]:
    return [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]
