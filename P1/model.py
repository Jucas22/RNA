import torch.nn as nn


class Net(nn.Module):
    """Fully Connected Neural Network for MNIST classification"""
    
    def __init__(self, num_classes=10):
        super(Net, self).__init__()
        # Capa 1: 784 -> 1024
        self.linear1 = nn.Linear(784, 1024)
        self.batchNorm1 = nn.BatchNorm1d(1024)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.4)
''
        # Capa 2: 1024 -> 512
        self.linear2 = nn.Linear(1024, 512)
        self.batchNorm2 = nn.BatchNorm1d(512)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.4)

        # Capa 3: 512 -> 256
        self.linear3 = nn.Linear(512, 256)
        self.batchNorm3 = nn.BatchNorm1d(256)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.4)

        # Clasificador: 256 -> 10
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        out = self.dropout1(self.relu1(self.batchNorm1(self.linear1(x))))
        out = self.dropout2(self.relu2(self.batchNorm2(self.linear2(out))))
        out = self.dropout3(self.relu3(self.batchNorm3(self.linear3(out))))
        out = self.classifier(out)
        return out


def count_parameters(model):
    """Count the number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
