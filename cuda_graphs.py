# cuda_graphs_fixed.py
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import time
from model import CIFAR10_CNN

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128

# ── Data ──────────────────────────────────────────────────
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


# ══════════════════════════════════════════════════════════
# BASELINE: Normal inference
# ══════════════════════════════════════════════════════════
def run_normal(model, loader, n_batches=50):
    model.eval()
    torch.cuda.synchronize()
    t0 = time.time()

    with torch.no_grad():
        for i, (inputs, _) in enumerate(loader):
            if i == n_batches:
                break
            inputs = inputs.to(DEVICE)
            _      = model(inputs)

    torch.cuda.synchronize()
    return time.time() - t0


# ══════════════════════════════════════════════════════════
# CUDA GRAPH: Record once, replay many times
# Returns graph + static tensors for inspection
# ══════════════════════════════════════════════════════════
def run_cuda_graph(model, loader, n_batches=50):
    model.eval()

    # Static tensors — permanently allocated, reused every replay
    static_input  = torch.zeros(BATCH_SIZE, 3, 32, 32, device=DEVICE)
    static_output = torch.zeros(BATCH_SIZE, 10,       device=DEVICE)

    # Warmup
    print("  Warming up...")
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            with torch.no_grad():
                _ = model(static_input)
    torch.cuda.current_stream().wait_stream(s)

    # Record
    print("  Recording CUDA graph...")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with torch.no_grad():
            static_output = model(static_input)
    print("  Graph recorded!\n")

    # Replay loop
    torch.cuda.synchronize()
    t0 = time.time()

    with torch.no_grad():
        for i, (inputs, _) in enumerate(loader):
            if i == n_batches:
                break
            static_input.copy_(inputs.to(DEVICE))
            graph.replay()
            _ = static_output.argmax(dim=1)

    torch.cuda.synchronize()
    elapsed = time.time() - t0

    # Return everything for inspection
    return elapsed, graph, static_input, static_output


# ══════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════
N_BATCHES = 50

print("=" * 60)
print(f"Running {N_BATCHES} batches, batch_size={BATCH_SIZE}")
print("=" * 60)

model = CIFAR10_CNN().to(DEVICE)
try:
    model.load_state_dict(
        torch.load("best_model.pth",
                   map_location=DEVICE,
                   weights_only=True)
    )
    print("Loaded trained weights\n")
except:
    print("No saved weights — using random weights\n")

print("Running NORMAL inference...")
normal_time = run_normal(model, trainloader, N_BATCHES)
print(f"Normal:    {normal_time:.3f}s | {normal_time/N_BATCHES*1000:.2f}ms per batch\n")

print("Running CUDA GRAPH inference...")
graph_time, graph, static_input, static_output = run_cuda_graph(
    model, trainloader, N_BATCHES
)
print(f"Graph:     {graph_time:.3f}s | {graph_time/N_BATCHES*1000:.2f}ms per batch\n")

# ── Results ───────────────────────────────────────────────
print("=" * 60)
print("RESULTS")
print("=" * 60)
print(f"Speedup:    {normal_time/graph_time:.2f}x")
print(f"Time saved: {normal_time - graph_time:.3f}s over {N_BATCHES} batches")

# ── Bonus: Inspect graph object ───────────────────────────
print("\n" + "=" * 60)
print("BONUS: Inspecting the CUDA Graph object")
print("=" * 60)
print(f"Graph type:              {type(graph)}")
print(f"Graph object:            {graph}")
print(f"\nStatic input  — shape:  {static_input.shape}")
print(f"Static input  — device: {static_input.device}")
print(f"Static input  — dtype:  {static_input.dtype}")
print(f"\nStatic output — shape:  {static_output.shape}")
print(f"Static output — device: {static_output.device}")
print(f"Static output — dtype:  {static_output.dtype}")
print(f"\nSample predictions (first 8):")
print(f"  {static_output.argmax(dim=1)[:8].tolist()}")
print(f"\nSample logits (first sample, all 10 classes):")
print(f"  {static_output[0].tolist()}")
print("\n→ static_output is written in-place by graph.replay()")
print("  No new memory allocated per call — pure GPU execution.")