"""
CIFAR-10 data loading.

Dataset facts:
  - 60,000 32×32 RGB images across 10 classes
  - 50,000 train / 10,000 test (no official validation split)
  - Balanced: 5,000 train + 1,000 test images per class
  - Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

Augmentations (train only):
  - RandomCrop(32, padding=4): standard for CIFAR, avoids cropping artifacts
  - RandomHorizontalFlip: halves the symmetry bias
  - Normalize: per-channel mean/std computed on the training set

No augmentation on test — deterministic evaluation.
"""

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Per-channel statistics computed on the training set
_MEAN = (0.4914, 0.4822, 0.4465)
_STD  = (0.2470, 0.2435, 0.2616)


def get_cifar10_loaders(
    data_dir: str = "./data/cifar10",
    batch_size: int = 128,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader]:
    """
    Download CIFAR-10 (if needed) and return (train_loader, test_loader).

    Args:
        data_dir:    where to store/look for raw data
        batch_size:  training batch size (test loader uses 256 regardless)
        num_workers: parallel data workers

    Returns:
        train_loader, test_loader
    """
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])

    train_set = datasets.CIFAR10(data_dir, train=True,  download=True, transform=train_tf)
    test_set  = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader
