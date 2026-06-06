// warp_programming.cu
// Understanding warps and warp-level operations

#include <stdio.h>
#include <cuda_runtime.h>

void explainWarps() {
    printf("=== What is a Warp? ===\n\n");
    printf("🎯 Definition:\n");
    printf("  A warp = 32 threads that execute together in lockstep\n");
    printf("  • Hardware execution unit\n");
    printf("  • All 32 threads execute SAME instruction\n");
    printf("  • SIMT (Single Instruction, Multiple Thread) model\n\n");
    
    printf("📊 Why 32?\n");
    printf("  • Hardware design choice by NVIDIA\n");
    printf("  • Warp size = 32 for all modern GPUs\n");
    printf("  • AMD uses 'wavefront' = 64 threads\n\n");
    
    printf("Example: 256 threads in a block\n");
    printf("  256 threads = 8 warps (256 / 32)\n");
    printf("  Warp 0: threads 0-31\n");
    printf("  Warp 1: threads 32-63\n");
    printf("  Warp 2: threads 64-95\n");
    printf("  ...\n");
    printf("  Warp 7: threads 224-255\n\n");
}

// Demonstrate warp execution
__global__ void showWarpExecution() {
    int tid = threadIdx.x;
    int warpId = tid / 32;
    int laneId = tid % 32;  // Position within warp (0-31)
    
    // Only first thread of each warp prints
    if (laneId == 0) {
        printf("Warp %d: threads %d-%d executing together\n", 
               warpId, tid, tid + 31);
    }
}

// Demonstrate branch divergence
__global__ void branchDivergence(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // ❌ BAD: Causes divergence within warp
        if (idx % 2 == 0) {
            // Even threads do this (expensive)
            float result = 0.0f;
            for (int i = 0; i < 100; i++) {
                result += data[idx] * 1.5f;
            }
            data[idx] = result;
        } else {
            // Odd threads do this (cheap)
            data[idx] = data[idx] * 2.0f;
        }
        // Both paths must execute! Takes time of BOTH branches
    }
}

__global__ void noDivergence(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // ✅ GOOD: All threads in warp take same path
        float result = data[idx];
        result = result * 2.0f + 1.0f;
        data[idx] = result;
    }
}

// Warp-level primitives: Shuffle
__global__ void warpShuffle(float *data, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int laneId = threadIdx.x % 32;
    
    if (idx < n) {
        float value = data[idx];
        
        // Shuffle down: Get value from thread (laneId + 1)
        float next = __shfl_down_sync(0xffffffff, value, 1);
        
        // Average with neighbor (without shared memory!)
        if (laneId < 31) {
            output[idx] = (value + next) / 2.0f;
        } else {
            output[idx] = value;
        }
    }
}

// Warp-level reduction (sum across warp)
__device__ float warpReduceSum(float val) {
    // Butterfly reduction pattern
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;  // Thread 0 has the sum
}

__global__ void warpReduction(float *data, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int laneId = threadIdx.x % 32;
    int warpId = threadIdx.x / 32;
    
    // Each thread loads its value
    float value = (idx < n) ? data[idx] : 0.0f;
    
    // Reduce within warp (no shared memory needed!)
    value = warpReduceSum(value);
    
    // First thread of each warp writes result
    if (laneId == 0) {
        output[blockIdx.x * (blockDim.x / 32) + warpId] = value;
    }
}

void demonstrateDivergence() {
    printf("=== Branch Divergence ===\n\n");
    printf("💡 The Problem:\n");
    printf("  All threads in a warp execute together\n");
    printf("  If they take different paths (if/else), BOTH paths execute!\n\n");
    
    printf("Example: Half threads go left, half go right\n");
    printf("```\n");
    printf("if (threadIdx.x % 2 == 0) {\n");
    printf("    expensive_operation();  // 100 cycles\n");
    printf("} else {\n");
    printf("    cheap_operation();      // 10 cycles\n");
    printf("}\n");
    printf("```\n\n");
    
    printf("Execution Timeline:\n");
    printf("  Cycle 0-100:  Even threads active (expensive)\n");
    printf("               Odd threads IDLE (waiting)\n");
    printf("  Cycle 100-110: Odd threads active (cheap)\n");
    printf("                Even threads IDLE (waiting)\n");
    printf("  Total: 110 cycles (not 55 average!)\n\n");
    
    printf("⚠️  Divergence = Serialization of branches\n");
    printf("   Both paths execute sequentially!\n\n");
    
    // Benchmark
    int N = 1 << 20;
    float *d_data;
    cudaMalloc(&d_data, N * sizeof(float));
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;
    
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    
    // Test with divergence
    cudaEventRecord(start);
    branchDivergence<<<blocks, threads>>>(d_data, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  With divergence:    %.3f ms\n", ms);
    float divergent_time = ms;
    
    // Test without divergence
    cudaEventRecord(start);
    noDivergence<<<blocks, threads>>>(d_data, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  Without divergence: %.3f ms (%.1fx faster)\n\n", 
           ms, divergent_time / ms);
    
    cudaFree(d_data);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

void demonstrateWarpPrimitives() {
    printf("=== Warp-Level Primitives ===\n\n");
    printf("🚀 Fast communication within a warp (no shared memory!)\n\n");
    
    printf("Available Operations:\n");
    printf("  __shfl_sync()       - Shuffle: Get value from any lane\n");
    printf("  __shfl_up_sync()    - Get value from lane (id - delta)\n");
    printf("  __shfl_down_sync()  - Get value from lane (id + delta)\n");
    printf("  __shfl_xor_sync()   - Get value using XOR pattern\n");
    printf("  __ballot_sync()     - Vote: Which threads have true condition\n");
    printf("  __any_sync()        - Any thread has true condition?\n");
    printf("  __all_sync()        - All threads have true condition?\n\n");
    
    printf("Example: Warp Reduction (sum 32 values)\n");
    printf("```c\n");
    printf("float warpReduceSum(float val) {\n");
    printf("    val += __shfl_down_sync(0xffffffff, val, 16); // 32→16\n");
    printf("    val += __shfl_down_sync(0xffffffff, val, 8);  // 16→8\n");
    printf("    val += __shfl_down_sync(0xffffffff, val, 4);  // 8→4\n");
    printf("    val += __shfl_down_sync(0xffffffff, val, 2);  // 4→2\n");
    printf("    val += __shfl_down_sync(0xffffffff, val, 1);  // 2→1\n");
    printf("    return val;  // Thread 0 has sum\n");
    printf("}\n");
    printf("```\n\n");
    
    printf("Performance:\n");
    printf("  • No shared memory needed\n");
    printf("  • No __syncthreads() needed\n");
    printf("  • ~5 cycles vs ~30 cycles for shared memory\n");
    printf("  • 6× faster than shared memory reduction!\n\n");
    
    printf("Visual: Butterfly Reduction Pattern\n");
    printf("  Step 1: [0+16][1+17][2+18]...[15+31]  (16 pairs)\n");
    printf("  Step 2: [0+8] [1+9] [2+10]...[7+15]   (8 pairs)\n");
    printf("  Step 3: [0+4] [1+5] [2+6]  [3+7]      (4 pairs)\n");
    printf("  Step 4: [0+2] [1+3]                   (2 pairs)\n");
    printf("  Step 5: [0+1]                         (1 sum)\n");
    printf("  Result: Thread 0 has sum of all 32 values\n\n");
}

void explainWarpDivergencePatterns() {
    printf("=== Common Divergence Patterns ===\n\n");
    
    printf("❌ BAD Pattern 1: Divergence within warp\n");
    printf("```c\n");
    printf("if (threadIdx.x % 2 == 0) {  // Half warp each way\n");
    printf("    expensive();\n");
    printf("} else {\n");
    printf("    cheap();\n");
    printf("}\n");
    printf("```\n");
    printf("Impact: Both branches execute serially\n\n");
    
    printf("✅ GOOD Pattern 1: Divergence between warps\n");
    printf("```c\n");
    printf("int warpId = threadIdx.x / 32;\n");
    printf("if (warpId == 0) {        // Entire warp 0\n");
    printf("    expensive();\n");
    printf("} else {                   // Entire warp 1\n");
    printf("    cheap();\n");
    printf("}\n");
    printf("```\n");
    printf("Impact: Warps execute independently, no serialization\n\n");
    
    printf("❌ BAD Pattern 2: Early exit divergence\n");
    printf("```c\n");
    printf("if (data[idx] < threshold) return;  // Some threads exit\n");
    printf("expensive_operation();               // Others continue\n");
    printf("```\n");
    printf("Impact: Exited threads still occupy warp slot\n\n");
    
    printf("✅ GOOD Pattern 2: Predication\n");
    printf("```c\n");
    printf("bool active = (data[idx] >= threshold);\n");
    printf("if (active) {\n");
    printf("    expensive_operation();\n");
    printf("}\n");
    printf("// All threads reach here together\n");
    printf("```\n\n");
    
    printf("❌ BAD Pattern 3: Data-dependent divergence\n");
    printf("```c\n");
    printf("if (data[idx] > 0) {      // Depends on input\n");
    printf("    process_positive();\n");
    printf("} else {\n");
    printf("    process_negative();\n");
    printf("}\n");
    printf("```\n");
    printf("Impact: Unpredictable, often 50% performance loss\n\n");
    
    printf("✅ GOOD Pattern 3: Sort/partition first\n");
    printf("```c\n");
    printf("// Separate kernels for positive and negative\n");
    printf("process_positive<<<...>>>(positive_data);\n");
    printf("process_negative<<<...>>>(negative_data);\n");
    printf("```\n");
    printf("Impact: No divergence, full warp utilization\n\n");
}

int main() {
    explainWarps();
    
    printf("=== Visual Demonstration ===\n\n");
    showWarpExecution<<<1, 256>>>();
    cudaDeviceSynchronize();
    printf("\n");
    
    demonstrateDivergence();
    demonstrateWarpPrimitives();
    explainWarpDivergencePatterns();
    
    printf("=== Real-World Applications ===\n\n");
    
    printf("1. Fast Reductions:\n");
    printf("   • Sum/Max/Min across warp without shared memory\n");
    printf("   • Used in: Softmax, LayerNorm, attention\n\n");
    
    printf("2. Prefix Sums (Scan):\n");
    printf("   • Cumulative sum within warp\n");
    printf("   • Used in: Sparse operations, compaction\n\n");
    
    printf("3. Warp-level Matrix Multiply:\n");
    printf("   • Tensor Cores operate at warp level\n");
    printf("   • 16×16 matrix multiply per warp\n\n");
    
    printf("4. Vote Functions:\n");
    printf("   • Check if any/all threads meet condition\n");
    printf("   • Used in: Early termination, convergence checks\n\n");
    
    printf("=== Best Practices ===\n\n");
    
    printf("✅ DO:\n");
    printf("  • Keep threads in same warp on same code path\n");
    printf("  • Use warp-level primitives for intra-warp communication\n");
    printf("  • Align data structures to 32-element boundaries\n");
    printf("  • Use __syncwarp() when needed (rare)\n\n");
    
    printf("❌ DON'T:\n");
    printf("  • Branch on threadIdx.x %% 2, %% 4, etc. (within warp)\n");
    printf("  • Early return in middle of warp computations\n");
    printf("  • Ignore warp divergence in performance analysis\n");
    printf("  • Use shared memory when warp shuffles work\n\n");
    
    printf("🔧 Profiling Warp Divergence:\n");
    printf("```bash\n");
    printf("# Check branch efficiency\n");
    printf("nvprof --metrics branch_efficiency ./program\n");
    printf("# Target: >95%% (no divergence)\n");
    printf("# If <80%% → Investigate branches\n\n");
    printf("# Nsight Compute\n");
    printf("ncu --metrics smsp__sass_branch_targets_threads_divergent ./program\n");
    printf("```\n\n");
    
    printf("💡 Key Insights:\n\n");
    printf("1. Warp = Fundamental execution unit (32 threads)\n");
    printf("2. Divergence = Performance killer (can halve speed)\n");
    printf("3. Warp primitives = Faster than shared memory\n");
    printf("4. Design kernels with warp in mind, not just thread\n\n");
    
    printf("🎯 Summary:\n");
    printf("  • GPU doesn't execute threads individually\n");
    printf("  • GPU executes warps (groups of 32)\n");
    printf("  • Keep warps together on same path\n");
    printf("  • Use warp-level operations for speed\n");
    printf("  • Profile for branch_efficiency\n\n");
    
    printf("✅ CUDA Essentials Complete!\n");
    printf("   You now understand:\n");
    printf("   ✓ Memory hierarchy\n");
    printf("   ✓ Kernel fusion\n");
    printf("   ✓ Mixed precision\n");
    printf("   ✓ CUDA streams\n");
    printf("   ✓ Multi-GPU\n");
    printf("   ✓ Occupancy\n");
    printf("   ✓ Warp-level programming\n\n");
    
    printf("🚀 Ready to optimize large-scale training!\n");
    
    return 0;
}