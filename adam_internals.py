"""
Internals of the Adam Optimizer
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import CIFAR10_CNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
trainloader = DataLoader(
    torchvision.datasets.CIFAR10(
        root="./data", train=True, transform=transform
    ), batch_size=128, shuffle=True, num_workers=4
)
model = CIFAR10_CNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Experiment 1: State is empty before the first step
print("\nExperiment 1: Optimizer state before first step")
# Then, the optimizer stores optimizer states in groups!?
print(f"Number of parameter groups: {len(optimizer.param_groups)}")
print(f"State dict keys: {list(optimizer.state.keys())}")
print("Empty! Adam initialized lazily on the first step")

# One forward pass + backward pass + optimizer step
inputs, labels = next(iter(trainloader))
inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
model.train()
optimizer.zero_grad()
outputs = model(inputs)
loss = criterion(outputs, labels)
loss.backward()
optimizer.step()

# Experiment 2: Inspect the state after one step
print("\nExperiment 2: Optimizer state after one step")
total_params, total_opt_state = 0, 0
for i, (param, state) in enumerate(optimizer.state.items()):
    param_mem = param.numel() * 4 # FP32
    m_mem = state['exp_avg'].numel() * 4
    v_mem = state['exp_avg_sq'].numel() * 4
    total_params += param_mem
    total_opt_state += m_mem + v_mem

    if i < 3:
        # Print the first 3 layers
        print(f"\nParam {i} — shape: {param.shape}")
        print(f"  step:          {state['step']}")
        print(f"  exp_avg[:3]:   {state['exp_avg'].flatten()[:3]}")
        print(f"  exp_avg_sq[:3]:{state['exp_avg_sq'].flatten()[:3]}")
        print(f"  param mem:     {param_mem/1024:.1f} KB")
        print(f"  m + v mem:     {(m_mem+v_mem)/1024:.1f} KB")

# Experiment 3: Memory breakdown
print("\nExperiment 3: Total Memory breakdown")
grad_mem = total_params
print(f"\nModel weights: {total_params/1e6} MB")
print(f"Gradients: {grad_mem/1e6} MB")
print(f"Adam m + v: {total_opt_state/1e6} MB")
total = (total_params + grad_mem + total_opt_state) / 1e6
print(f"Total memory is {total}")
print(f"Multiplier of weights alone: {total/(total_params/1e6)}x")

# Experiment 4: Scale to 7B model
print("\nExperiment: What does this mean for 7B params?")
params_7b = 7e9
weights = params_7b * 2/1e9 # BF16
grads = params_7b * 2/1e9 # BF16
m = params_7b * 4/1e9 # FP32, Adam keeps the moments in Fp32
v = params_7b * 4/1e9 # Fp32
print(f"\nWeights  (BF16): {weights:.1f} GB")
print(f"Grads    (BF16): {grads:.1f} GB")
print(f"Adam m   (FP32): {m:.1f} GB")
print(f"Adam v   (FP32): {v:.1f} GB")
print("─────────────────────")
print(f"Total:           {weights+grads+m+v:.1f} GB")
print("→ Won't fit on a single A100 (80GB) with any batch size!")
print("→ Need optimiser sharding (ZeRO Stage 2/3) or Adafactor")
