import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np


class CIFAR10_dataset(Dataset):
    """Custom CIFAR10 Dataset wrapper with data augmentation"""

    def __init__(self, partition="train"):
        print("\nLoading CIFAR10 ", partition, " Dataset...")
        self.partition = partition
        
        # Media y desviación estándar de CIFAR10
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
        
        # Definir transformaciones según partición (según solicitud)
        if self.partition == "train":
            self.data = torchvision.datasets.CIFAR10('.data/', 
                                                     train=True,
                                                     download=True)
            # Data augmentation para training: ColorJitter, Perspective, Flip, ToTensor
            self.transform = transforms.Compose([
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
                transforms.RandomPerspective(distortion_scale=0.5, p=0.5),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ])
            print("\tData Augmentation: Enabled (ColorJitter, RandomPerspective, HorizontalFlip)")
        else:
            self.data = torchvision.datasets.CIFAR10('.data/', 
                                                     train=False,
                                                     download=True)
            # Solo ToTensor para test (según solicitud)
            self.transform = transforms.Compose([
                transforms.ToTensor(),
            ])
            print("\tData Augmentation: Disabled (only ToTensor)")
        
        print("\tTotal Len.: ", len(self.data), "\n", 50*"-")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Image (PIL Image)
        image = self.data[idx][0]
        
        # Aplicar transformaciones (incluye augmentation si es train)
        image_tensor = self.transform(image)

        # Label: devolver índice entero (CrossEntropy espera índices)
        label = torch.tensor(self.data[idx][1]).long()

        return {"img": image_tensor, "label": label}


    


def load_cifar10_data():
    """Load CIFAR10 train and test datasets"""
    train_dataset = CIFAR10_dataset(partition="train")
    test_dataset = CIFAR10_dataset(partition="test")
    return train_dataset, test_dataset


def mixup_data(x, y, alpha=0.2):
    """Returns mixed inputs, pairs of targets, and lambda for mixup.

    x: tensor of images (batch, C, H, W)
    y: tensor of labels. In this project labels are one-hot vectors (batch, num_classes).
    alpha: mixup alpha parameter (beta distribution).

    Usage (in training loop):
        mixed_x, y_a, y_b, lam = mixup_data(images, labels, alpha=0.2)
        outputs = net(mixed_x)
        loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)

    Note: This helper does not modify the dataset class; you must call it inside the
    training loop after obtaining a batch. Accuracy measurement on mixed labels is
    less straightforward; continue to compute accuracy against true labels on the
    validation/test set only.
    """
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a = y
    y_b = y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, preds, y_a, y_b, lam):
    """Compute mixup loss given a base criterion.

    If labels are one-hot, this helper converts them to indices for use with
    `nn.CrossEntropyLoss` by taking argmax. If you're using a criterion that
    accepts soft labels, adapt accordingly.
    """
    # y_a and y_b are expected to be indices (integers). If one-hot provided, convert.
    if y_a.dim() > 1:
        y_a_idx = y_a.argmax(dim=1)
        y_b_idx = y_b.argmax(dim=1)
    else:
        y_a_idx = y_a
        y_b_idx = y_b

    return lam * criterion(preds, y_a_idx) + (1 - lam) * criterion(preds, y_b_idx)