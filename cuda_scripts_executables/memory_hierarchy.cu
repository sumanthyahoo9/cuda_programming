// memory_hierarchy.cu
// Demonstrates GPU memory hierarchy and performance differences

#include <stdio.h>
#include <cuda.h>

// Kernel using ONLY global memory (slowest)
__global__ void globalMemoryOnly(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Multiple global memory accesses
        float temp = data[idx];
        temp = temp * 2.0f;
        temp = temp + 1.0f;
        data[idx] = temp;
    }
}

// Kernel using registers (fastest for thread-local data)
__global__ void registerMemory(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Load once, compute with register
        register float temp = data[idx];  // Register variable
        temp = temp * 2.0f;
        temp = temp + 1.0f;
        data[idx] = temp;
    }
}

// Kernel using shared memory (fast for block-local data)
__global__ void sharedMemory(float *input, float *output, int n) {
    __shared__ float tile[256];  // Shared memory per block
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    // Load from global to shared
    if (idx < n) {
        tile[tid] = input[idx];
    }
    __syncthreads();  // Wait for all threads to load
    
    // Compute using shared memory (fast!)
    if (idx < n) {
        float sum = 0.0f;
        // Access neighbors in shared memory
        if (tid > 0) sum += tile[tid - 1];
        sum += tile[tid];
        if (tid < 255) sum += tile[tid + 1];
        
        output[idx] = sum / 3.0f;  // Average with neighbors
    }
}

// Demonstrate memory hierarchy with print
__global__ void memoryLocationDemo() {
    // Register (automatic, fastest)
    int reg_var = threadIdx.x * 10;
    
    // Shared memory (explicitly declared)
    __shared__ int shared_array[8];
    
    // Global memory (passed as parameter)
    if (threadIdx.x < 8) {
        shared_array[threadIdx.x] = reg_var;
    }
    __syncthreads();
    
    if (threadIdx.x == 0) {
        printf("\n=== Memory Hierarchy Demo ===\n");
        printf("Register variable (thread 0): %d\n", reg_var);
        printf("Shared memory [0]: %d\n", shared_array[0]);
        printf("Shared memory [1]: %d\n", shared_array[1]);
        printf("\nNote: Registers are per-thread (private)\n");
        printf("      Shared memory is per-block (shared by all threads in block)\n");
        printf("      Global memory is device-wide (accessible by all)\n");
    }
}

void printMemoryInfo() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    printf("=== GPU Memory Hierarchy ===\n\n");
    printf("Device: %s\n", prop.name);
    printf("\n📊 Memory Sizes:\n");
    printf("  Global Memory (VRAM):        %.2f GB\n", prop.totalGlobalMem / 1e9);
    printf("  L2 Cache:                    %.2f MB\n", prop.l2CacheSize / 1e6);
    printf("  Shared Memory per Block:     %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("  Registers per Block:         %d\n", prop.regsPerBlock);
    printf("  Registers per SM:            %d\n", prop.regsPerMultiprocessor);
    
    printf("\n⚡ Approximate Access Times:\n");
    printf("  Registers:       ~1 cycle   (FASTEST)\n");
    printf("  Shared Memory:   ~5 cycles  \n");
    printf("  L1 Cache:        ~30 cycles \n");
    printf("  L2 Cache:        ~200 cycles\n");
    printf("  Global Memory:   ~400 cycles (SLOWEST)\n");
    
    printf("\n💡 Usage Guidelines:\n");
    printf("  • Registers: Thread-local variables, loop counters\n");
    printf("  • Shared Memory: Collaboration within block, data reuse\n");
    printf("  • Global Memory: Input/output, large arrays\n\n");
}

int main() {
    printMemoryInfo();
    
    // Demo 1: Memory location visualization
    printf("=== Demo 1: Memory Locations ===\n");
    memoryLocationDemo<<<1, 8>>>();
    cudaDeviceSynchronize();
    
    // Demo 2: Performance comparison
    printf("\n=== Demo 2: Performance Comparison ===\n");
    
    int N = 10000000;  // 10M elements
    size_t bytes = N * sizeof(float);
    
    float *d_data, *d_input, *d_output;
    cudaMalloc(&d_data, bytes);
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);
    
    // Initialize
    float *h_data = (float*)malloc(bytes);
    for(int i = 0; i < N; i++) h_data[i] = i;
    cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_input, h_data, bytes, cudaMemcpyHostToDevice);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;
    
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    
    // Test 1: Global memory only
    cudaEventRecord(start);
    globalMemoryOnly<<<blocks, threads>>>(d_data, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  Global memory only:  %.3f ms\n", ms);
    
    // Test 2: Register optimization
    cudaEventRecord(start);
    registerMemory<<<blocks, threads>>>(d_data, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  Register optimized:  %.3f ms\n", ms);
    
    // Test 3: Shared memory
    cudaEventRecord(start);
    sharedMemory<<<blocks, threads>>>(d_input, d_output, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  Shared memory:       %.3f ms\n", ms);
    
    printf("\n📝 Key Takeaways:\n");
    printf("  1. Minimize global memory access\n");
    printf("  2. Use registers for thread-local computations\n");
    printf("  3. Use shared memory for block-wide data sharing\n");
    printf("  4. Coalesce memory accesses (adjacent threads access adjacent memory)\n");
    
    // Cleanup
    cudaFree(d_data);
    cudaFree(d_input);
    cudaFree(d_output);
    free(h_data);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}