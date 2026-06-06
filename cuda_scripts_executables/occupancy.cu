// occupancy_optimization.cu
// Demonstrates GPU occupancy and how to maximize it

#include <stdio.h>
#include <cuda_runtime.h>

// Kernel with different resource usage patterns
__global__ void lowOccupancyKernel(float *data, int n) {
    // Uses many registers (simulate heavy computation)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Lots of local variables = high register pressure
    float r0, r1, r2, r3, r4, r5, r6, r7;
    float r8, r9, r10, r11, r12, r13, r14, r15;
    
    if (idx < n) {
        r0 = data[idx] * 1.1f;
        r1 = r0 * 1.2f;
        r2 = r1 * 1.3f;
        r3 = r2 * 1.4f;
        r4 = r3 * 1.5f;
        r5 = r4 * 1.6f;
        r6 = r5 * 1.7f;
        r7 = r6 * 1.8f;
        r8 = r7 * 1.9f;
        r9 = r8 * 2.0f;
        r10 = r9 * 2.1f;
        r11 = r10 * 2.2f;
        r12 = r11 * 2.3f;
        r13 = r12 * 2.4f;
        r14 = r13 * 2.5f;
        r15 = r14 * 2.6f;
        
        data[idx] = r15;
    }
}

__global__ void highOccupancyKernel(float *data, int n) {
    // Minimal register usage
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float val = data[idx];
        val = val * 2.0f + 1.0f;
        data[idx] = val;
    }
}

__global__ void sharedMemoryKernel(float *data, int n) {
    // Uses shared memory (affects occupancy)
    __shared__ float tile[512];  // 2KB shared memory
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    if (idx < n) {
        tile[tid] = data[idx];
        __syncthreads();
        
        // Some computation
        float val = tile[tid] * 2.0f;
        data[idx] = val;
    }
}

void printOccupancyInfo() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    printf("=== GPU Occupancy Fundamentals ===\n\n");
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n\n", prop.major, prop.minor);
    
    printf("📊 Hardware Limits (per SM):\n");
    printf("  Max threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
    printf("  Max blocks per SM: %d\n", prop.maxBlocksPerMultiProcessor);
    printf("  Max threads per block: %d\n", prop.maxThreadsPerBlock);
    printf("  Registers per SM: %d\n", prop.regsPerMultiprocessor);
    printf("  Shared memory per SM: %zu KB\n", prop.sharedMemPerMultiprocessor / 1024);
    printf("  Shared memory per block: %zu KB\n\n", prop.sharedMemPerBlock / 1024);
    
    printf("💡 Occupancy Definition:\n");
    printf("  Occupancy = (Active Warps per SM) / (Max Warps per SM)\n");
    printf("  • Warp = 32 threads that execute together\n");
    printf("  • Higher occupancy = Better latency hiding\n");
    printf("  • Target: 50-100%% occupancy\n\n");
    
    printf("🎯 What Limits Occupancy:\n");
    printf("  1. Threads per block (too few or too many)\n");
    printf("  2. Registers per thread (register pressure)\n");
    printf("  3. Shared memory per block\n");
    printf("  4. Max blocks per SM hardware limit\n\n");
}

void calculateOccupancy(const char *kernelName, 
                        int threadsPerBlock, 
                        int regsPerThread, 
                        size_t sharedMemPerBlock) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    // Calculate warps per block
    int warpsPerBlock = (threadsPerBlock + 31) / 32;
    
    // Calculate blocks limited by different resources
    int blocksByThreads = prop.maxThreadsPerMultiProcessor / threadsPerBlock;
    int blocksByWarps = prop.maxBlocksPerMultiProcessor;
    int blocksByRegs = (regsPerThread > 0) ? 
                       prop.regsPerMultiprocessor / (threadsPerBlock * regsPerThread) : 999;
    int blocksBySmem = (sharedMemPerBlock > 0) ?
                       prop.sharedMemPerMultiprocessor / sharedMemPerBlock : 999;
    
    // Limiting factor
    int blocksPerSM = blocksByThreads;
    if (blocksByWarps < blocksPerSM) blocksPerSM = blocksByWarps;
    if (blocksByRegs < blocksPerSM) blocksPerSM = blocksByRegs;
    if (blocksBySmem < blocksPerSM) blocksPerSM = blocksBySmem;
    
    // Calculate occupancy
    int activeWarps = blocksPerSM * warpsPerBlock;
    int maxWarps = prop.maxThreadsPerMultiProcessor / 32;
    float occupancy = (float)activeWarps / maxWarps * 100.0f;
    
    printf("Kernel: %s\n", kernelName);
    printf("  Config: %d threads/block, %d regs/thread, %zu bytes shared mem\n",
           threadsPerBlock, regsPerThread, sharedMemPerBlock);
    printf("  Warps per block: %d\n", warpsPerBlock);
    printf("  Blocks per SM: %d\n", blocksPerSM);
    printf("  Active warps per SM: %d / %d\n", activeWarps, maxWarps);
    printf("  Occupancy: %.1f%%\n", occupancy);
    
    // Show what limited occupancy
    const char *limiter = "threads";
    if (blocksPerSM == blocksByRegs) limiter = "registers";
    else if (blocksPerSM == blocksBySmem) limiter = "shared memory";
    else if (blocksPerSM == blocksByWarps) limiter = "block limit";
    printf("  Limited by: %s\n\n", limiter);
}

void demonstrateBlockSizeEffect() {
    printf("=== Effect of Block Size on Occupancy ===\n\n");
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    // Test different block sizes
    int blockSizes[] = {32, 64, 128, 256, 512, 1024};
    int numSizes = sizeof(blockSizes) / sizeof(int);
    
    printf("Testing different block sizes (assuming 32 regs/thread):\n\n");
    
    for (int i = 0; i < numSizes; i++) {
        int threads = blockSizes[i];
        
        if (threads > prop.maxThreadsPerBlock) {
            printf("Block size %d: Too large for this GPU\n\n", threads);
            continue;
        }
        
        calculateOccupancy("Test Kernel", threads, 32, 0);
    }
}

void demonstrateRegisterPressure() {
    printf("=== Effect of Register Usage on Occupancy ===\n\n");
    printf("Fixed: 256 threads/block\n\n");
    
    int regsPerThread[] = {16, 32, 48, 64, 96, 128};
    int numRegs = sizeof(regsPerThread) / sizeof(int);
    
    for (int i = 0; i < numRegs; i++) {
        calculateOccupancy("Register Test", 256, regsPerThread[i], 0);
    }
}

void demonstrateSharedMemoryImpact() {
    printf("=== Effect of Shared Memory on Occupancy ===\n\n");
    printf("Fixed: 256 threads/block, 32 regs/thread\n\n");
    
    size_t sharedMem[] = {0, 4096, 8192, 16384, 32768, 49152};  // 0 to 48KB
    int numSizes = sizeof(sharedMem) / sizeof(size_t);
    
    for (int i = 0; i < numSizes; i++) {
        calculateOccupancy("Shared Memory Test", 256, 32, sharedMem[i]);
    }
}

void benchmarkOccupancy() {
    printf("=== Performance Benchmark: Occupancy Impact ===\n\n");
    
    int N = 1 << 24;  // 16M elements
    size_t bytes = N * sizeof(float);
    
    float *d_data;
    cudaMalloc(&d_data, bytes);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;
    
    // Test 1: Low occupancy (64 threads/block)
    int blocks_low = (N + 63) / 64;
    cudaEventRecord(start);
    highOccupancyKernel<<<blocks_low, 64>>>(d_data, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("Low occupancy (64 threads/block):   %.3f ms\n", ms);
    
    // Test 2: Medium occupancy (256 threads/block)
    int blocks_med = (N + 255) / 256;
    cudaEventRecord(start);
    highOccupancyKernel<<<blocks_med, 256>>>(d_data, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("High occupancy (256 threads/block): %.3f ms (%.2fx faster)\n", 
           ms, (float)ms / ms);
    float high_time = ms;
    
    // Test 3: Register pressure
    cudaEventRecord(start);
    lowOccupancyKernel<<<blocks_med, 256>>>(d_data, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("Register pressure (many vars):      %.3f ms (%.2fx slower)\n\n", 
           ms, ms / high_time);
    
    cudaFree(d_data);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main() {
    printOccupancyInfo();
    demonstrateBlockSizeEffect();
    demonstrateRegisterPressure();
    demonstrateSharedMemoryImpact();
    benchmarkOccupancy();
    
    printf("=== Practical Guidelines ===\n\n");
    
    printf("✅ Good Practices:\n");
    printf("  • Use 128-256 threads per block (sweet spot)\n");
    printf("  • Aim for 50-100%% occupancy\n");
    printf("  • Minimize register usage when possible\n");
    printf("  • Launch enough blocks to fill GPU\n");
    printf("  • Use CUDA Occupancy Calculator API\n\n");
    
    printf("❌ Common Mistakes:\n");
    printf("  • Too few threads per block (< 64)\n");
    printf("  • Too many registers per thread (> 64)\n");
    printf("  • Excessive shared memory usage\n");
    printf("  • Not enough blocks to saturate GPU\n\n");
    
    printf("🔧 CUDA Occupancy Calculator:\n");
    printf("```c\n");
    printf("int minGridSize, blockSize;\n");
    printf("cudaOccupancyMaxPotentialBlockSize(\n");
    printf("    &minGridSize, &blockSize,\n");
    printf("    myKernel,  // Kernel function\n");
    printf("    0,          // Dynamic shared memory\n");
    printf("    0           // Block size limit\n");
    printf(");\n");
    printf("// blockSize now contains optimal threads per block!\n");
    printf("```\n\n");
    
    printf("📊 Profiling Tools:\n");
    printf("  • nvprof --metrics achieved_occupancy ./program\n");
    printf("  • Nsight Compute: Detailed occupancy analysis\n");
    printf("  • CUDA Profiler: Visual occupancy graphs\n\n");
    
    printf("💡 Key Insight:\n");
    printf("  High occupancy ≠ High performance\n");
    printf("  BUT: Low occupancy often = Poor performance\n");
    printf("  Goal: Achieve \"good enough\" occupancy (>50%%)\n");
    printf("       while optimizing memory access patterns\n\n");
    
    return 0;
}