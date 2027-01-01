import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms


class CustomImageDataset(Dataset):
    """
    A custom PyTorch Dataset wrapper.
    Currently wraps a torchvision dataset (or a list of (image, label) pairs)
    so you can control how images and labels are loaded and transformed.
    """
    def __init__(self, data_source, transform=None):
        self.data_source = data_source
        self.transform = transform

    def __len__(self):
        return len(self.data_source)

    def __getitem__(self, idx):
        image, label = self.data_source[idx]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def get_dataloaders(data_dir="./data", batch_size=64, num_workers=2, image_size=32):
    """
    Creates train, val, and test DataLoaders.
    Use image_size=32 for SimpleCNN, and image_size=224 for ResNet18 transfer learning.
    """
    # Standard ImageNet mean & std (works well for both ResNet18 and general RGB images)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Download raw PIL datasets (transform=None here so our CustomImageDataset applies it)
    full_train_raw = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=None)
    test_raw = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=None)

    # Split training data into 80% train and 20% validation
    val_size = int(0.2 * len(full_train_raw))
    train_size = len(full_train_raw) - val_size
    train_subset, val_subset = random_split(
        full_train_raw,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Wrap in our custom Dataset class
    train_dataset = CustomImageDataset(train_subset, transform=train_transform)
    val_dataset = CustomImageDataset(val_subset, transform=eval_transform)
    test_dataset = CustomImageDataset(test_raw, transform=eval_transform)

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    class_names = full_train_raw.classes
    return train_loader, val_loader, test_loader, class_names
