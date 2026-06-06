# debugging_exercises.py
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import CIFAR10_CNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
trainloader = DataLoader(
    torchvision.datasets.CIFAR10(
        root='./data', train=True, download=False, transform=transform
    ),
    batch_size=128, shuffle=True, num_workers=4
)

inputs, labels = next(iter(trainloader))
# NOTE: intentionally NOT moving to device yet

model     = CIFAR10_CNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ══════════════════════════════════════════════════════════
# BUG 1: Forget .to(device) on inputs
# ══════════════════════════════════════════════════════════
print("=" * 60)
print("BUG 1: Forget .to(device) on input tensor")
print("=" * 60)
try:
    output = model(inputs)   # inputs on CPU, model on CUDA
except Exception as e:
    print(f"ERROR: {type(e).__name__}")
    print(f"MSG:   {e}")
    print("FIX:   inputs = inputs.to(DEVICE)")

# ══════════════════════════════════════════════════════════
# BUG 2: Forget optimizer.zero_grad()
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BUG 2: Forget optimizer.zero_grad() — gradients accumulate")
print("=" * 60)

inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
model.train()

print("Loss per step WITHOUT zero_grad (gradients accumulate):")
for i in range(5):
    output = model(inputs)
    loss   = criterion(output, labels)
    loss.backward()          # gradients ADD to previous
    optimizer.step()         # step with accumulated gradients
    print(f"  Step {i+1}: loss={loss.item():.4f} | "
          f"grad norm={model.block1[0].weight.grad.norm().item():.4f}")

print("\nLoss per step WITH zero_grad (correct):")
for i in range(5):
    optimizer.zero_grad()    # clear gradients first
    output = model(inputs)
    loss   = criterion(output, labels)
    loss.backward()
    optimizer.step()
    print(f"  Step {i+1}: loss={loss.item():.4f} | "
          f"grad norm={model.block1[0].weight.grad.norm().item():.4f}")

# ══════════════════════════════════════════════════════════
# BUG 3: .numpy() on GPU tensor
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BUG 3: Calling .numpy() on a GPU tensor")
print("=" * 60)
gpu_tensor = torch.randn(4, 4).to(DEVICE)
try:
    arr = gpu_tensor.numpy()
except Exception as e:
    print(f"ERROR: {type(e).__name__}")
    print(f"MSG:   {e}")
    print("FIX:   gpu_tensor.cpu().detach().numpy()")
    arr = gpu_tensor.cpu().detach().numpy()
    print(f"Fixed shape: {arr.shape}")

# ══════════════════════════════════════════════════════════
# BUG 4: Wrong loss function shape
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BUG 4: MSELoss with mismatched shapes")
print("=" * 60)
mse = nn.MSELoss()
output = model(inputs)   # shape [128, 10]
try:
    loss = mse(output, labels)   # labels shape [128] — mismatch
except Exception as e:
    print(f"ERROR: {type(e).__name__}")
    print(f"MSG:   {e}")
    print("FIX:   Use CrossEntropyLoss for classification,")
    print("       or one_hot encode labels for MSE")

# ══════════════════════════════════════════════════════════
# BUG 5: Forget model.eval() and torch.no_grad() at inference
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BUG 5: Inference without model.eval() + torch.no_grad()")
print("=" * 60)

# Wrong — train mode, no no_grad
torch.cuda.reset_peak_memory_stats()
model.train()
output = model(inputs)   # builds full compute graph
mem_wrong = torch.cuda.max_memory_allocated() / 1e6
print(f"Memory WITHOUT eval+no_grad: {mem_wrong:.1f} MB")

# Correct
torch.cuda.reset_peak_memory_stats()
model.eval()
with torch.no_grad():
    output = model(inputs)
mem_correct = torch.cuda.max_memory_allocated() / 1e6
print(f"Memory WITH    eval+no_grad: {mem_correct:.1f} MB")
print(f"Wasted memory: {mem_wrong - mem_correct:.1f} MB")
print("→ The difference is the computation graph PyTorch")
print("  builds unnecessarily during inference in train mode")