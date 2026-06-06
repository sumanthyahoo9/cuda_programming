# visualise_graph.py
import torch
import torchvision.transforms as transforms
import torchvision
from torch.utils.data import DataLoader
from model import CIFAR10_CNN
from torchviz import make_dot

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── One batch from CIFAR-10 ───────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset    = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=False, transform=transform
)
trainloader = DataLoader(trainset, batch_size=32, shuffle=True)

inputs, labels = next(iter(trainloader))
inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

# ── Forward pass — graph is built here ───────────────────
model  = CIFAR10_CNN().to(DEVICE)
output = model(inputs)

criterion = torch.nn.CrossEntropyLoss()
loss      = criterion(output, labels)

# ── Visualise ─────────────────────────────────────────────
dot = make_dot(
    loss,
    params=dict(model.named_parameters()),
    show_attrs=True,
    show_saved=True
)

dot.format = "pdf"
dot.render("cifar10_graph", cleanup=True)
print("Graph saved to cifar10_graph.pdf")
print(f"Output shape: {output.shape}")
print(f"Loss: {loss.item():.4f}")