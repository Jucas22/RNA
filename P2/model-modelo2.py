import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """CNN for CIFAR10 classification
        Añadiendo mas canales y un clasificador lineal mas profundo y un gap menor entre la ultima capa lineal y la clasificación final.
    """
    
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        
        # Bloques Convolucionales (Extracción de características)
        # 32x32 -> 16x16
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        # 16x16 -> 8x8
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        # 8x8 -> 4x4
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        # 4x4 -> 2x2
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        
        # 2x2 -> 1x1
        self.conv5 = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(1024)

        # Pooling layer
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        
       # Regularización
        self.dropout_conv = nn.Dropout2d(p=0.3)
        self.dropout_fc = nn.Dropout(p=0.5)
        
        # Clasificador Lineal Ampliado (MLP Final)
        # La entrada es 1024 (del flatten de 1x1x1024)
        self.classifier = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # Bloques de extracción
        x = self.dropout_conv(self.maxpool(self.relu(self.bn1(self.conv1(x)))))
        x = self.dropout_conv(self.maxpool(self.relu(self.bn2(self.conv2(x)))))
        x = self.dropout_conv(self.maxpool(self.relu(self.bn3(self.conv3(x)))))
        x = self.dropout_conv(self.maxpool(self.relu(self.bn4(self.conv4(x)))))
        x = self.maxpool(self.relu(self.bn5(self.conv5(x)))) # 1x1x1024
        
        # Aplanado
        x = torch.flatten(x, start_dim=1)
        
        # Clasificación
        x = self.classifier(x)
        
        return x


def count_parameters(model):
    """Count the number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
