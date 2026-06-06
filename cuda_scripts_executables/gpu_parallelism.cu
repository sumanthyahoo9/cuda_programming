// multi_gpu.cu
// Demonstrates multi-GPU programming patterns

#include <stdio.h>
#include <cuda_runtime.h>

void checkMultiGPUSupport() {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    
    printf("=== Multi-GPU System Information ===\n\n");
    printf("Number of CUDA devices: %d\n\n", deviceCount);
    
    if (deviceCount < 2) {
        printf("⚠️  Single GPU system detected\n");
        printf("   This code demonstrates multi-GPU concepts\n");
        printf("   In production: Use multiple GPUs for:\n");
        printf("   • Data Parallelism (split batches)\n");
        printf("   • Model Parallelism (split model)\n");
        printf("   • Pipeline Parallelism (split layers)\n\n");
    }
    
    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        
        printf("GPU %d: %s\n", i, prop.name);
        printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
        printf("  Memory: %.2f GB\n", prop.totalGlobalMem / 1e9);
        printf("  Memory Bandwidth: %.0f GB/s\n", 
               2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6);
        printf("  PCIe: Gen%d x%d\n", prop.pciDomainID, prop.pciBusID);
        
        // Check peer access capability
        if (i < deviceCount - 1) {
            int canAccessPeer;
            cudaDeviceCanAccessPeer(&canAccessPeer, i, i + 1);
            printf("  Can access GPU %d: %s\n", i + 1, 
                   canAccessPeer ? "Yes (NVLink/PCIe P2P)" : "No");
        }
        printf("\n");
    }
}

// Pattern 1: Data Parallelism
// Each GPU processes a different portion of the data
__global__ void dataParallelKernel(float *data, int n, int offset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x + offset;
    if (idx < n) {
        data[idx] = data[idx] * 2.0f + 1.0f;  // Simple operation
    }
}

void demonstrateDataParallelism() {
    printf("=== Pattern 1: Data Parallelism ===\n");
    printf("Each GPU processes different portion of data\n");
    printf("Use case: Training with large batch sizes\n\n");
    
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    
    int totalElements = 1 << 24;  // 16M elements
    int elementsPerGPU = totalElements / (deviceCount > 1 ? deviceCount : 1);
    size_t bytes = elementsPerGPU * sizeof(float);
    
    printf("Total elements: %d\n", totalElements);
    printf("Elements per GPU: %d\n", elementsPerGPU);
    printf("Bytes per GPU: %.2f MB\n\n", bytes / 1e6);
    
    // Simulate multi-GPU (even with 1 GPU, shows the pattern)
    int numGPUs = deviceCount > 0 ? deviceCount : 1;
    
    for (int gpu = 0; gpu < numGPUs; gpu++) {
        cudaSetDevice(gpu % deviceCount);  // Switch to GPU
        
        float *d_data;
        cudaMalloc(&d_data, bytes);
        
        // Initialize data
        float *h_data = (float*)malloc(bytes);
        for (int i = 0; i < elementsPerGPU; i++) {
            h_data[i] = i * 0.001f;
        }
        cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);
        
        // Process on this GPU
        int threads = 256;
        int blocks = (elementsPerGPU + threads - 1) / threads;
        int offset = gpu * elementsPerGPU;
        
        dataParallelKernel<<<blocks, threads>>>(d_data, totalElements, offset);
        
        printf("✅ GPU %d: Processing elements [%d - %d]\n", 
               gpu, offset, offset + elementsPerGPU - 1);
        
        cudaFree(d_data);
        free(h_data);
    }
    
    cudaDeviceSynchronize();
    printf("\n");
}

// Pattern 2: Model Parallelism (Simplified)
void demonstrateModelParallelism() {
    printf("=== Pattern 2: Model Parallelism ===\n");
    printf("Split model layers across GPUs\n");
    printf("Use case: Models too large for single GPU (GPT-3, LLaMA)\n\n");
    
    printf("Example: 4-layer neural network on 2 GPUs\n");
    printf("  GPU 0: Layers 1-2 (embedding + first transformer blocks)\n");
    printf("  GPU 1: Layers 3-4 (later transformer blocks + output)\n\n");
    
    printf("Data flow:\n");
    printf("  Input → GPU 0 [Layer 1] → GPU 0 [Layer 2] →\n");
    printf("  Transfer GPU 0→1 →\n");
    printf("  GPU 1 [Layer 3] → GPU 1 [Layer 4] → Output\n\n");
    
    printf("⚠️  Challenge: GPU-to-GPU transfer overhead\n");
    printf("💡 Solution: Use NVLink (300+ GB/s) instead of PCIe (~32 GB/s)\n\n");
}

// Pattern 3: Pipeline Parallelism
void demonstratePipelineParallelism() {
    printf("=== Pattern 3: Pipeline Parallelism ===\n");
    printf("Different GPUs process different micro-batches in pipeline\n");
    printf("Use case: Very large models + large batches\n\n");
    
    printf("Example: 4 micro-batches, 2 GPUs, 2 layers each\n");
    printf("Time →\n");
    printf("GPU 0: [B1-L1][B2-L1][B3-L1][B4-L1]\n");
    printf("GPU 1:      [B1-L2][B2-L2][B3-L2][B4-L2]\n");
    printf("       └───────┘ Pipeline bubble (GPU 1 waits)\n\n");
    
    printf("Benefits:\n");
    printf("  • Combines data + model parallelism\n");
    printf("  • Better GPU utilization\n");
    printf("  • Used in GPipe, PipeDream, Megatron-LM\n\n");
}

// Pattern 4: Gradient Synchronization (AllReduce)
void demonstrateGradientSync() {
    printf("=== Pattern 4: Gradient Synchronization ===\n");
    printf("In data parallelism, gradients must be averaged across GPUs\n\n");
    
    printf("Process:\n");
    printf("1. Forward pass: Each GPU computes on its batch\n");
    printf("2. Backward pass: Each GPU computes gradients\n");
    printf("3. AllReduce: Average gradients across all GPUs\n");
    printf("4. Update: Each GPU updates weights with averaged gradients\n\n");
    
    printf("Example with 2 GPUs:\n");
    printf("  GPU 0 gradient: [0.5, 0.3, 0.8]\n");
    printf("  GPU 1 gradient: [0.7, 0.5, 0.6]\n");
    printf("  After AllReduce: [0.6, 0.4, 0.7] (averaged)\n\n");
    
    printf("Libraries that handle this:\n");
    printf("  • NCCL (NVIDIA Collective Communications Library)\n");
    printf("  • PyTorch DistributedDataParallel (DDP)\n");
    printf("  • Horovod\n\n");
}

// Peer-to-Peer (P2P) Memory Access
void demonstrateP2P() {
    printf("=== Peer-to-Peer (P2P) Access ===\n");
    printf("GPUs directly access each other's memory\n\n");
    
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    
    if (deviceCount < 2) {
        printf("⚠️  Requires 2+ GPUs\n");
        printf("When available:\n");
        printf("  • Enables direct GPU-GPU transfers\n");
        printf("  • Bypasses CPU/system memory\n");
        printf("  • 5-10× faster than going through CPU\n\n");
        printf("Setup:\n");
        printf("```c\n");
        printf("cudaSetDevice(0);\n");
        printf("cudaDeviceEnablePeerAccess(1, 0);  // GPU 0 can access GPU 1\n");
        printf("cudaMemcpyPeer(dst_gpu1, 1, src_gpu0, 0, bytes);  // Direct copy!\n");
        printf("```\n\n");
        return;
    }
    
    // Check P2P capabilities
    for (int i = 0; i < deviceCount; i++) {
        for (int j = 0; j < deviceCount; j++) {
            if (i != j) {
                int canAccess;
                cudaDeviceCanAccessPeer(&canAccess, i, j);
                printf("GPU %d → GPU %d: %s\n", i, j, 
                       canAccess ? "✅ P2P Available" : "❌ No P2P");
            }
        }
    }
    printf("\n");
}

int main() {
    checkMultiGPUSupport();
    demonstrateDataParallelism();
    demonstrateModelParallelism();
    demonstratePipelineParallelism();
    demonstrateGradientSync();
    demonstrateP2P();
    
    // PyTorch Multi-GPU Examples
    printf("=== PyTorch Multi-GPU Examples ===\n\n");
    
    printf("1. DataParallel (Simple, single-process):\n");
    printf("```python\n");
    printf("model = MyModel()\n");
    printf("model = nn.DataParallel(model)  # Uses all GPUs\n");
    printf("model = model.cuda()\n");
    printf("output = model(input)  # Automatically splits batch\n");
    printf("```\n\n");
    
    printf("2. DistributedDataParallel (Recommended, multi-process):\n");
    printf("```python\n");
    printf("import torch.distributed as dist\n");
    printf("dist.init_process_group(backend='nccl')  # NCCL for GPU\n\n");
    printf("model = MyModel().cuda()\n");
    printf("model = nn.parallel.DistributedDataParallel(model)\n\n");
    printf("# Launch: torchrun --nproc_per_node=4 train.py\n");
    printf("```\n\n");
    
    printf("3. Model Parallelism (Manual):\n");
    printf("```python\n");
    printf("class SplitModel(nn.Module):\n");
    printf("    def __init__(self):\n");
    printf("        self.part1 = Part1().to('cuda:0')  # GPU 0\n");
    printf("        self.part2 = Part2().to('cuda:1')  # GPU 1\n");
    printf("    \n");
    printf("    def forward(self, x):\n");
    printf("        x = self.part1(x)          # On GPU 0\n");
    printf("        x = x.to('cuda:1')         # Transfer\n");
    printf("        x = self.part2(x)          # On GPU 1\n");
    printf("        return x\n");
    printf("```\n\n");
    
    printf("4. Pipeline Parallelism (Torch PiPPy):\n");
    printf("```python\n");
    printf("from torch.distributed.pipelining import pipeline\n\n");
    printf("# Automatically splits model into stages\n");
    printf("pipe_model = pipeline(model, chunks=4, devices=['cuda:0', 'cuda:1'])\n");
    printf("output = pipe_model(input)\n");
    printf("```\n\n");
    
    printf("5. Fully Sharded Data Parallel (FSDP) - For HUGE models:\n");
    printf("```python\n");
    printf("from torch.distributed.fsdp import FullyShardedDataParallel as FSDP\n\n");
    printf("model = MyLargeModel()\n");
    printf("model = FSDP(model)  # Shards model + optimizer across GPUs\n");
    printf("# LLaMA 70B can fit on 8x A100 with FSDP!\n");
    printf("```\n\n");
    
    // Real-world scaling
    printf("=== Real-World Scaling Examples ===\n\n");
    
    printf("Training GPT-3 (175B parameters):\n");
    printf("  Configuration: Model + Data + Pipeline Parallelism\n");
    printf("  • Model parallel: 8-way (split across 8 GPUs per node)\n");
    printf("  • Data parallel: 64-way (64 nodes)\n");
    printf("  • Total: 512 A100 GPUs\n");
    printf("  • Training time: ~1 month\n\n");
    
    printf("Training LLaMA 70B:\n");
    printf("  Configuration: FSDP + Data Parallelism\n");
    printf("  • 8x A100 80GB per node\n");
    printf("  • 16-32 nodes (128-256 GPUs)\n");
    printf("  • Training time: ~21 days on 2048 GPUs\n\n");
    
    printf("Your RL Training (current setup):\n");
    printf("  • 1x Tesla T4 (15GB)\n");
    printf("  • Scaling options:\n");
    printf("    - Add more GPUs → Data parallelism (2-4× speedup)\n");
    printf("    - Upgrade to A100 → 3-5× faster per GPU\n");
    printf("    - Multi-node → 10-100× speedup for large models\n\n");
    
    // Communication patterns
    printf("=== Communication Patterns ===\n\n");
    
    printf("AllReduce (gradient averaging):\n");
    printf("  Algorithm: Ring AllReduce\n");
    printf("  Bandwidth: O(n) independent of #GPUs\n");
    printf("  Latency: O(#GPUs)\n");
    printf("  Library: NCCL (optimized for NVIDIA GPUs)\n\n");
    
    printf("Broadcast (send weights to all GPUs):\n");
    printf("  Time complexity: O(log n) with tree algorithm\n\n");
    
    printf("Gather (collect results from all GPUs):\n");
    printf("  Used for: Validation, logging\n\n");
    
    printf("Scatter (distribute data to GPUs):\n");
    printf("  Used for: Initial data distribution\n\n");
    
    // Bottlenecks
    printf("=== Common Bottlenecks & Solutions ===\n\n");
    
    printf("1. PCIe Bandwidth (32 GB/s):\n");
    printf("   Problem: Slow GPU-GPU transfers\n");
    printf("   Solution: Use NVLink (300-600 GB/s)\n\n");
    
    printf("2. Gradient Synchronization Overhead:\n");
    printf("   Problem: AllReduce takes too long\n");
    printf("   Solution:\n");
    printf("     • Gradient accumulation (sync less frequently)\n");
    printf("     • Use FP16 (half the data to transfer)\n");
    printf("     • Overlap communication with computation\n\n");
    
    printf("3. Load Imbalance:\n");
    printf("   Problem: One GPU finishes before others\n");
    printf("   Solution:\n");
    printf("     • Balance batch sizes\n");
    printf("     • Dynamic load balancing\n");
    printf("     • Profile to find bottleneck GPU\n\n");
    
    printf("4. CPU Bottleneck (data loading):\n");
    printf("   Problem: GPUs wait for data\n");
    printf("   Solution:\n");
    printf("     • Use more DataLoader workers\n");
    printf("     • Pin memory (cudaMallocHost)\n");
    printf("     • Prefetch to GPU\n\n");
    
    return 0;
}