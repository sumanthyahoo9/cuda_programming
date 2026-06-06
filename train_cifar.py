"""
Train the CIFAR10 model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import time
from model import CIFAR10_CNN

# Config
BATCH_SIZE = 128
NUM_EPOCHS = 20
LR = 0.001
NUM_WORKERS = 4
PIN_MEMORY = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=transform_train)
testset = torchvision.datasets.CIFAR10(root='./data', download=False, train=False, transform=transform_test)
trainloader = DataLoader(
    trainset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
)
testloader = DataLoader(
    testset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
)

# Model, loss and optimizer
model = CIFAR10_CNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

# Training loop
def train_epoch(epoch):
    """
    Train in an epoch
    """
    model.train()
    running_loss = 0.0
    correct, total = 0, 0
    # Synchronize the gradients
    torch.cuda.synchronize()
    t0 = time.time()
    for _, (inputs, labels) in enumerate(trainloader):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        # First, set the gradients to zero
        optimizer.zero_grad()
        outputs = model(inputs)
        # Compute the loss
        loss = criterion(outputs, labels)
        # Backpropagation
        loss.backward()
        # Update the gradients
        optimizer.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    torch.cuda.synchronize()
    elapsed_time = time.time() - t0
    avg_loss = running_loss/len(trainloader)
    accuracy = 100. * correct/total
    print(f"[Epoch {epoch:02d}] Train — Loss: {avg_loss:.4f} | Acc: {accuracy:.2f}% | Time: {elapsed_time:.1f}s")
    return avg_loss, accuracy

def evaluate():
    """
    Mid-training evaluation
    """
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    accuracy = 100. * correct/total
    print(f"           Test  — Acc: {accuracy:.2f}%")
    return accuracy

# Run the training loop
best_accuracy = 0.0
for epoch in range(1, NUM_EPOCHS+1):
    train_loss, train_accuracy = train_epoch(epoch)
    test_accuracy = evaluate()
    scheduler.step()

    # Save the best model
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        torch.save(model.state_dict(), "best_model.pth")
        print(f"           ✓ New best saved: {best_accuracy:.2f}%")
print(f"\nTraining complete. Best test accuracy: {best_accuracy:.2f}%")


