"""
PyTorch profiler
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torch.profiler import profile, ProfilerActivity, record_function
from model import CIFAR10_CNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128

# Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=False, transform=transform
)
trainloader = DataLoader(
    trainset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=4, pin_memory=True
)

# Model
model = CIFAR10_CNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Profile exactly 5 batches
with profile(
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=False,
    ) as prof:
    for batch_idx, (inputs, labels) in enumerate(trainloader):
        if batch_idx == 5:
            break
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        with record_function("forward_pass"):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        with record_function("backward_pass"):
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
# Print results
print("\n Top 20 Operations by CUDA time")
print(prof.key_averages().table(
    sort_by = "cuda_time_total",
    row_limit=20
))
print("\n Top 20 Operations by Memory")
print(prof.key_averages().table(
    sort_by="self_cpu_memory_usage",
    row_limit=10
))
