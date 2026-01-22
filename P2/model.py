import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """CNN for CIFAR10 classification"""
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        # Residual basic block (ResNet-like)
        class ResidualBlock(nn.Module):
            def __init__(self, in_channels, out_channels, downsample=False, drop_prob=0.0):
                super(ResidualBlock, self).__init__()
                stride = 2 if downsample else 1
                # Usamos 5 convoluciones secuenciales por bloque residual
                self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(out_channels)
                self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(out_channels)
                self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
                self.bn3 = nn.BatchNorm2d(out_channels)
                self.conv4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
                self.bn4 = nn.BatchNorm2d(out_channels)
                self.conv5 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
                self.bn5 = nn.BatchNorm2d(out_channels)
                self.relu = nn.ReLU(inplace=True)
                self.downsample = None
                if downsample or in_channels != out_channels:
                    self.downsample = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                        nn.BatchNorm2d(out_channels),
                    )
                self.dropout = nn.Dropout2d(p=drop_prob) if drop_prob > 0 else nn.Identity()

            def forward(self, x):
                identity = x
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)

                out = self.conv2(out)
                out = self.bn2(out)
                out = self.relu(out)

                out = self.conv3(out)
                out = self.bn3(out)
                out = self.relu(out)

                out = self.conv4(out)
                out = self.bn4(out)
                out = self.relu(out)

                out = self.conv5(out)
                out = self.bn5(out)

                if self.downsample is not None:
                    identity = self.downsample(identity)
                out += identity
                out = self.relu(out)
                out = self.dropout(out)
                return out

        # Construcción de la red: cada bloque reduce la resolución a la mitad
        self.layer1 = ResidualBlock(3, 64, downsample=True, drop_prob=0.1)
        self.layer2 = ResidualBlock(64, 128, downsample=True, drop_prob=0.1)
        self.layer3 = ResidualBlock(128, 256, downsample=True, drop_prob=0.2)
        self.layer4 = ResidualBlock(256, 512, downsample=True, drop_prob=0.3)
        self.layer5 = ResidualBlock(512, 1024, downsample=True, drop_prob=0.3)

        # Clasificador final
        self.dropout_fc = nn.Dropout(p=0.5)
        # Increased fully-connected capacity at the end
        self.classifier = nn.Sequential(
            nn.Linear(1024, 4096),
            nn.ReLU(),
            nn.BatchNorm1d(4096),
            nn.Dropout(0.5),
            nn.Linear(4096, 2048),
            nn.ReLU(),
            nn.BatchNorm1d(2048),
            nn.Dropout(0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, x):
        x = self.layer1(x)  # 32 -> 16
        x = self.layer2(x)  # 16 -> 8
        x = self.layer3(x)  # 8 -> 4
        x = self.layer4(x)  # 4 -> 2
        x = self.layer5(x)  # 2 -> 1 (spatial may be 1x1 or >1)

        # Global average pool to 1x1 before classifier (more robust than assuming exact spatial size)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
        x = torch.flatten(x, start_dim=1)  # batch x channels
        x = self.classifier(x)
        return x


def count_parameters(model):
    """Count the number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
