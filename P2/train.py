import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

from dataset import load_cifar10_data
from dataloader import create_dataloaders
from model import SimpleCNN, count_parameters


print("Torch version: ", torch.__version__)


####################################################################
# Set Device
####################################################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: ", device)


####################################################################
# Prepare Data
####################################################################

# Load CIFAR10 data
train_dataset, test_dataset = load_cifar10_data()

# Create dataloaders
batch_size = 128
train_dataloader, test_dataloader = create_dataloaders(
    train_dataset, test_dataset, batch_size=batch_size
)


####################################################################
# Create Model
####################################################################

num_classes = 10
net = SimpleCNN(num_classes)
print(net)
print("Params: ", count_parameters(net))


####################################################################
# Training settings
####################################################################

criterion = nn.CrossEntropyLoss()
# Training epochs
epochs = 100

# Loss
criterion = nn.CrossEntropyLoss()

# Optimizer: AdamW with stronger weight decay to improve generalization
# Weight decay encourages smaller weights which typically improves generalization.
optimizer = optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.05)
print("Optimizer: AdamW with lr=0.001, weight_decay=0.05")

# Scheduler: Cosine Annealing for smooth LR decay (use one full cycle over `epochs`).
# This helps the model "settle" gently and can reduce overfitting compared to a high
# constant LR late in training.
# scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
# print("Scheduler: CosineAnnealingLR (T_max=epochs)")

# Alternative (commented): if you prefer ReduceLROnPlateau, consider lowering factor
# and increasing patience, e.g.:
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
print("Scheduler: ReduceLROnPlateau (factor=0.1, patience=5)")
# Lists to store accuracy history
train_acc_history = []
test_acc_history = []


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
            optimizer.zero_grad()

            # Forward
            outputs = net(images)
            loss = criterion(outputs, labels)

            # Calculate gradients
            loss.backward()

            # Update gradients
            optimizer.step()

            # one hot -> labels
            labels = torch.argmax(labels, dim=1)
            pred = torch.argmax(outputs, dim=1)
            train_correct += pred.eq(labels).sum().item()

            # print statistics
            train_loss += loss.item()

    train_loss /= len(train_dataloader)
    train_accuracy = 100. * train_correct / len(train_dataloader.dataset)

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

    test_loss /= len(test_dataloader)
    test_accuracy = 100. * test_correct / len(test_dataloader.dataset)

    # Record accuracies for plotting
    train_acc_history.append(train_accuracy)
    test_acc_history.append(test_accuracy)

    print("[Epoch {}] Train Loss: {:.6f} - Test Loss: {:.6f} - Train Accuracy: {:.2f}% - Test Accuracy: {:.2f}% - LR: {:.6f}".format(
        epoch + 1, train_loss, test_loss, train_accuracy, test_accuracy, optimizer.param_groups[0]['lr']
    ))

    # Update learning rate (ReduceLROnPlateau expects the validation metric)
    try:
        scheduler.step(test_loss.item())
    except Exception:
        # Fallback for schedulers that do not require a metric
        scheduler.step()

    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        best_epoch = epoch

        # Save best weights
        torch.save(net.state_dict(), "best_model_cifar10.pt")

print("\nBEST TEST ACCURACY: ", best_accuracy, " in epoch ", best_epoch)


####################################################################
# Load best weights
####################################################################

# Plot accuracy history
try:
    epochs_range = range(1, epochs + 1)
    plt.figure()
    plt.plot(epochs_range, train_acc_history, label='Train Acc')
    plt.plot(epochs_range, test_acc_history, label='Test Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy vs Epochs')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('accuracy_plot.png', dpi=150)
    print('Saved accuracy plot to accuracy_plot.png')
    plt.close()
except Exception as e:
    print('Could not save accuracy plot:', e)


# Load best weights
net.load_state_dict(torch.load("best_model_cifar10.pt"))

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

    test_loss /= len(test_dataloader)
    test_accuracy = 100. * test_correct / len(test_dataloader.dataset)

print("Final best acc: ", test_accuracy)

