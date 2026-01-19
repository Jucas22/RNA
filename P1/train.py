import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset import load_mnist_data, MNIST_dataset
from dataloader import create_dataloaders
from model import Net, count_parameters


print("Torch version: ", torch.__version__)


####################################################################
# Set Device
####################################################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: ", device)


####################################################################
# Prepare Data
####################################################################

# Load MNIST data
train_set, test_set = load_mnist_data()

# Create datasets
train_dataset = MNIST_dataset(train_set, partition="train")
test_dataset = MNIST_dataset(test_set, partition="test")

# Create dataloaders
batch_size = 100
train_dataloader, test_dataloader = create_dataloaders(
    train_dataset, test_dataset, batch_size=batch_size
)


####################################################################
# Create Model
####################################################################

num_classes = 10
net = Net(num_classes)
print(net)
print("Params: ", count_parameters(net))


####################################################################
# Training settings
####################################################################

criterion = nn.CrossEntropyLoss()
lr = 0.0005
print("Learning Rate: ", lr)

# AdamW mejora la regularizacion de Adam, weight decay desacoplado del lr
optimizer = optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
print("Optimizer: AdamW")

# ReduceLROnPlateau reduce el LR cuando la métrica se estanca
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='max',      # 'max' porque monitoreamos accuracy (queremos maximizar)
    factor=0.5,      # reduce LR a la mitad cuando se estanca
    patience=5,      # espera 5 épocas sin mejora antes de reducir
    verbose=True,    # imprime cuando reduce el LR
    min_lr=1e-6      # no reduce por debajo de este valor
)
print("Scheduler: ReduceLROnPlateau")

epochs = 120


####################################################################
# Training
####################################################################

# Load model in GPU
net.to(device)

print("\n---- Start Training ----")
best_accuracy = -1
best_epoch = 0

for epoch in range(epochs):
    # TRAIN NETWORK
    train_loss, train_correct = 0, 0
    net.train()
    with tqdm(iter(train_dataloader), desc="Epoch " + str(epoch), unit="batch") as tepoch:
        for batch in tepoch:
            # Returned values of Dataset Class
            images = batch["img"].to(device)
            labels = batch["label"].to(device)

            # zero the parameter gradients
            #para no ir arrastrando los gradientes de las ejecuciones anteriores
            optimizer.zero_grad()

            # Forward
            outputs = net(images)
            loss = criterion(outputs, labels)

            # Calculate gradients
            # Realizar el paso de backward para calcular los gradientes
            loss.backward()

            # Update gradients
            optimizer.step()

            # one hot -> labels
            labels = torch.argmax(labels, dim=1)
            pred = torch.argmax(outputs, dim=1)
            train_correct += pred.eq(labels).sum().item()

            # print statistics
            train_loss += loss.item()

    train_loss /= len(train_dataloader.dataset)

    # TEST NETWORK
    test_loss, test_correct = 0, 0
    net.eval()
    with torch.no_grad():
        with tqdm(iter(test_dataloader), desc="Test " + str(epoch), unit="batch") as tepoch:
            for batch in tepoch:
                images = batch["img"].to(device)
                labels = batch["label"].to(device)

                # Forward
                outputs = net(images)
                test_loss += criterion(outputs, labels)

                # one hot -> labels
                labels = torch.argmax(labels, dim=1)
                pred = torch.argmax(outputs, dim=1)

                test_correct += pred.eq(labels).sum().item()

    test_loss /= len(test_dataloader.dataset)
    test_accuracy = 100. * test_correct / len(test_dataloader.dataset)

    print("[Epoch {}] Train Loss: {:.6f} - Test Loss: {:.6f} - Train Accuracy: {:.2f}% - Test Accuracy: {:.2f}%".format(
        epoch + 1, train_loss, test_loss, 100. * train_correct / len(train_dataloader.dataset), test_accuracy
    ))

    # Update learning rate based on test accuracy
    scheduler.step(test_accuracy)

    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        best_epoch = epoch

        # Save best weights
        torch.save(net.state_dict(), "best_model.pt")

print("\nBEST TEST ACCURACY: ", best_accuracy, " in epoch ", best_epoch)


####################################################################
# Load best weights
####################################################################

# Load best weights
net.load_state_dict(torch.load("best_model.pt"))

test_loss, test_correct = 0, 0
net.eval()
with torch.no_grad():
    with tqdm(iter(test_dataloader), desc="Test Final", unit="batch") as tepoch:
        for batch in tepoch:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)

            # Forward
            outputs = net(images)
            test_loss += criterion(outputs, labels)

            # one hot -> labels
            labels = torch.argmax(labels, dim=1)
            pred = torch.argmax(outputs, dim=1)

            test_correct += pred.eq(labels).sum().item()

    test_loss /= len(test_dataloader.dataset)
    test_accuracy = 100. * test_correct / len(test_dataloader.dataset)

print("Final best acc: ", test_accuracy)
