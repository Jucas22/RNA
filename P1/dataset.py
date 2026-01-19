import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import Dataset


class MNIST_dataset(Dataset):
    """Custom MNIST Dataset wrapper with data augmentation"""
    
    def __init__(self, data, partition="train"):
        print("\nLoading MNIST ", partition, " Dataset...")
        self.data = data
        self.partition = partition
        
        # Media y desviación estándar de MNIST
        mean = 0.1307
        std = 0.3081
        
        # Definir transformaciones según partición
        if partition == "train":
            # Data augmentation para training
            self.transform = transforms.Compose([
                transforms.RandomRotation(degrees=15),      # Rotación ±15 grados
                transforms.RandomAffine(
                    degrees=0,                               # No rotación adicional
                    translate=(0.1, 0.1),                   # Traslación 10%
                    scale=(0.9, 1.1)                        # Escala 90%-110%
                ),
                transforms.ToTensor(),
                transforms.Normalize((mean,), (std,)),      # Normalización
                transforms.RandomErasing(
                    p=0.5,                                   # 50% de probabilidad
                    scale=(0.02, 0.1),                      # Tamaño del borrado 2-10%
                    ratio=(0.3, 3.3)                        # Ratio del borrado
                )
            ])
            print("\tData Augmentation: Enabled (Rotation, Affine, Normalize, RandomErasing)")
        else:  # test
            # Solo conversión y normalización para test
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((mean,), (std,))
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
        
        # Reshape: 1x28x28 → 784
        # care! net expect a 784 size vector and our dataset 
        # provide 1x28x28 (channels, height, width) -> Reshape!
        image_tensor = image_tensor.view(-1)

        # Label
        label = torch.tensor(self.data[idx][1])
        label = F.one_hot(label, num_classes=10).float()

        return {"img": image_tensor, "label": label}


def load_mnist_data():
    """Load MNIST train and test datasets"""
    train_set = torchvision.datasets.MNIST('.data/', train=True, download=True)
    test_set = torchvision.datasets.MNIST('.data/', train=False, download=True)
    
    print("Train images: ", train_set)
    print("Image: ", train_set[0][0])
    print("Label: ", train_set[0][1])
    print("Label one hot: ", F.one_hot(torch.tensor(train_set[0][1]), num_classes=10))
    
    return train_set, test_set