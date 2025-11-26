import torchvision.transforms as T
from torchvision import datasets
from torch.utils.data import DataLoader


def get_transforms(img_size=64, train=True):
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.ToTensor(),
            T.Normalize((0.5,)*3, (0.5,)*3)
        ])
    else:
        return T.Compose([
            T.Resize(int(img_size*1.15)),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize((0.5,)*3, (0.5,)*3)
        ])


def get_dataloaders(dataset='cifar10', root='./data', img_size=64, batch_size=128, num_workers=4):
    if dataset.lower() == 'cifar10':
        train_ds = datasets.CIFAR10(
            root=root, train=True, download=True, transform=get_transforms(img_size, True))
        val_ds = datasets.CIFAR10(
            root=root, train=False, download=True, transform=get_transforms(img_size, False))
        num_classes = 10
    elif dataset.lower() == 'cifar100':
        train_ds = datasets.CIFAR100(
            root=root, train=True, download=True, transform=get_transforms(img_size, True))
        val_ds = datasets.CIFAR100(
            root=root, train=False, download=True, transform=get_transforms(img_size, False))
        num_classes = 100
    else:
        raise NotImplementedError('Add tiny-imagenet loader if desired')
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size,
                                shuffle=False, num_workers=num_workers, pin_memory=True)
        return train_loader, val_loader, num_classes
