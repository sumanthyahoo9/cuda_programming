# dropout_instability.py
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Data ──────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
trainset    = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=False, transform=transform
)
trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=4)

# ── Model with configurable dropout ───────────────────────
def make_model(dropout_p):
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
        nn.Flatten(),
        nn.Linear(32 * 16 * 16, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout_p),
        nn.Linear(256, 10)
    ).to(DEVICE)

def train_epochs(model, loader, epochs=5, label=""):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print(f"\n{'='*50}")
    print(f"Dropout p={label}")
    print(f"{'='*50}")
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        correct    = 0
        total      = 0
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        avg_loss = total_loss / len(loader)
        acc      = 100. * correct / total
        print(f"Epoch {epoch}: Loss={avg_loss:.4f} | Acc={acc:.2f}%")

# ── Run both ───────────────────────────────────────────────
model_normal  = make_model(dropout_p=0.3)
model_extreme = make_model(dropout_p=0.9)

train_epochs(model_normal,  trainloader, epochs=5, label="0.3 (normal)")
train_epochs(model_extreme, trainloader, epochs=5, label="0.9 (extreme)")