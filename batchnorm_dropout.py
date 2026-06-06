# batchnorm_dropout.py
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import CIFAR10_CNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── One batch ─────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
trainset    = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=False, transform=transform
)
trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=4)

model     = CIFAR10_CNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

inputs, labels = next(iter(trainloader))
inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

# ══════════════════════════════════════════════════════════
# EXPERIMENT 1: BatchNorm running stats update
# ══════════════════════════════════════════════════════════
print("=" * 60)
print("EXPERIMENT 1: BatchNorm running_mean before/after training")
print("=" * 60)

# BatchNorm is in block1[1]
bn_layer = model.block1[1]
print("\nBefore training — running_mean[:5]:")
print(bn_layer.running_mean[:5])

# Train one batch
model.train()
optimizer.zero_grad()
output = model(inputs)
loss   = criterion(output, labels)
loss.backward()
optimizer.step()

print("\nAfter 1 batch  — running_mean[:5]:")
print(bn_layer.running_mean[:5])
print("\n→ Running mean updated from batch statistics")

# ══════════════════════════════════════════════════════════
# EXPERIMENT 2: model.train() vs model.eval() predictions
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("EXPERIMENT 2: Inconsistent predictions without model.eval()")
print("=" * 60)

# Same input, same model — but in TRAIN mode
# Dropout is active → different output each forward pass
print("\nForward passes in TRAIN mode (dropout active):")
model.train()
with torch.no_grad():
    for i in range(3):
        out = model(inputs[:4])
        preds = out.argmax(dim=1).tolist()
        print(f"  Pass {i+1}: {preds}")

print("\nForward passes in EVAL mode (dropout disabled):")
model.eval()
with torch.no_grad():
    for i in range(3):
        out = model(inputs[:4])
        preds = out.argmax(dim=1).tolist()
        print(f"  Pass {i+1}: {preds}")
print("\n→ Eval mode: identical every time. Train mode: varies.")

# ══════════════════════════════════════════════════════════
# EXPERIMENT 3: BatchNorm with batch size = 1 (known failure)
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("EXPERIMENT 3: BatchNorm fails with batch_size=1 in train mode")
print("=" * 60)

model.train()
single_input = inputs[:1]  # batch of 1
try:
    out = model(single_input)
    print("Passed (unexpected)")
except Exception as e:
    print(f"Error: {e}")
    print("→ BatchNorm cannot compute variance from a single sample!")

# ══════════════════════════════════════════════════════════
# EXPERIMENT 4: model.training attribute
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("EXPERIMENT 4: Inspecting model.training flag")
print("=" * 60)

model.train()
print(f"\nmodel.train()  → model.training = {model.training}")
model.eval()
print(f"model.eval()   → model.training = {model.training}")
print("\n→ Always check this flag when debugging inference issues!")