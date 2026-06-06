"""
Mixed precision example
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import time
from model import CIFAR10_CNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 3

# Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
trainloader = DataLoader(
    torchvision.datasets.CIFAR10(
        root='./data', train=True, download=False, transform=transform
    ),
    batch_size=BATCH_SIZE, shuffle=True,
    num_workers=4, pin_memory=True
)

# Experiment 1: FP32 baseline
def train_fp32(epochs):
    """
    Train in FP32
    """
    model = CIFAR10_CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # Reset the peak memory statistics
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            # make the gradients zero
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            print(f"  [FP32] Epoch {epoch+1}: Loss={total_loss/len(trainloader):.4f}")
    torch.cuda.synchronize()
    elapsed_time = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 1e6
    return elapsed_time, peak_mem

# Experiment 2: Mixed precision
def train_amp(epochs):
    model     = CIFAR10_CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler    = GradScaler()
    # Reset the memory
    torch.cuda.reset_accumulated_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            with autocast():
                outputs = model(inputs) # Forward pass in FP16
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward() # Scaled backward
            scaler.step(optimizer) # Unscale --> Fp32 update
            scaler.update()
            total_loss += loss.item()
    torch.cuda.synchronize()
    elapsed_time = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 1e6
    return elapsed_time, peak_mem

# Experiment 3: Inspect GradScaler scale value adapting
def inspect_scaler():
    model = CIFAR10_CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler = GradScaler()

    print("\nGradscaler scale value across 5 batches")
    model.train()
    for i, (inputs, labels) in enumerate(trainloader):
        if i == 5:
            break
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward() # Scale backwards the loss value
        scaler.step(optimizer)
        scaler.update()
        print(f"  Batch {i+1}: scale={scaler.get_scale():.1f}")

# Run the experiments
print("FP32 training")
fp32_time, fp32_mem = train_fp32(EPOCHS)

print("\nAMP Training")
amp_time, amp_mem = train_amp(EPOCHS)

print("\nResults comparison")
print(f"\n FP32 time: {fp32_time}s | Peak VRAM: {fp32_mem} MB")
print(f"\n Mixed precision time: {amp_time}s | Peak VRAM: {amp_mem} MB")
print(f"Memory reduction: {(fp32_mem - amp_mem) * 100 / fp32_mem}")
print(f"Speedup: {fp32_time/amp_time}")

print("\n GradScaler behaviour")
inspect_scaler()