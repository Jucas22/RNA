import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset


class CIFAR10_dataset(Dataset):
    """Custom CIFAR10 Dataset wrapper with data augmentation"""

    def __init__(self, partition="train"):
        print("\nLoading CIFAR10 ", partition, " Dataset...")
        self.partition = partition
        
        # Media y desviación estándar de CIFAR10
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
        
        # Definir transformaciones según partición
        if self.partition == "train":
            self.data = torchvision.datasets.CIFAR10('.data/', 
                                                     train=True,
                                                     download=True)
            # Data augmentation para training
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),      # Flip horizontal 50%
                transforms.RandomCrop(32, padding=4),        # Crop aleatorio con padding
                transforms.ColorJitter(                      # Variación de color
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.RandomPerspective(distortion_scale=0.5, p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),             # Normalización
                transforms.RandomErasing(                    # Borrado aleatorio
                    p=0.5,
                    scale=(0.02, 0.2),
                    ratio=(0.3, 3.3)
                )
            ])
            print("\tData Augmentation: Enabled (Flip, Crop, ColorJitter, Normalize, RandomErasing)")
        else:
            self.data = torchvision.datasets.CIFAR10('.data/', 
                                                     train=False,
                                                     download=True)
            # Solo normalización para test
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
            print("\tData Augmentation: Disabled (only Normalize)")
        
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


# Mixup removed for this experiment. If you want to re-enable mixup,
# reintroduce `mixup_data` and `mixup_criterion` here and adjust the
# training loop accordingly.