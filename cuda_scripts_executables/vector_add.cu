#include <stdio.h>
#include <cuda.h>

__global__ void printThreadInfo(int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Only print first 10 threads to avoid spam
    if (idx < 10) {
        printf("Global idx=%d | blockIdx.x=%d, threadIdx.x=%d, blockDim.x=%d\n",
               idx, blockIdx.x, threadIdx.x, blockDim.x);
    }
}

void vectorAddCPU(float *a, float *b, float *c, int n) {
    for(int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

// Helper function to get GPU properties
void printGPUInfo() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("=== GPU Information ===\n");
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Total Global Memory: %.2f GB\n", prop.totalGlobalMem / 1e9);
    printf("Multiprocessors: %d\n", prop.multiProcessorCount);
    printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
    printf("Memory Clock Rate: %.2f GHz\n", prop.memoryClockRate / 1e6);
    printf("Memory Bus Width: %d bits\n\n", prop.memoryBusWidth);
}

__global__ void vectorAdd(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

int main() {
    printGPUInfo();
    printf("\n=== Thread Indexing Demo ===\n");
    printThreadInfo<<<4, 8>>>(32);
    cudaDeviceSynchronize();
    printf("\n");

    printf("=== Testing Different Block/Thread Configs ===\n");
    int testN = 1024;
    float *test_a, *test_b, *test_c;
    cudaMalloc(&test_a, testN * sizeof(float));
    cudaMalloc(&test_b, testN * sizeof(float)); 
    cudaMalloc(&test_c, testN * sizeof(float));

    // Config 1: Few blocks, many threads
    vectorAdd<<<4, 256>>>(test_a, test_b, test_c, testN);
    printf("✓ Config 1: 4 blocks × 256 threads\n");

    // Config 2: Many blocks, few threads  
    vectorAdd<<<256, 4>>>(test_a, test_b, test_c, testN);
    printf("✓ Config 2: 256 blocks × 4 threads\n");

    cudaFree(test_a); cudaFree(test_b); cudaFree(test_c);
        
    int N = 1000000;  // 1 million for better timing
    
    // CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float milliseconds = 0;
    
    // Host memory
    float *h_a = (float*)malloc(N * sizeof(float));
    float *h_b = (float*)malloc(N * sizeof(float));
    float *h_c = (float*)malloc(N * sizeof(float));
    
    // Initialize data
    for(int i = 0; i < N; i++) {
        h_a[i] = i;
        h_b[i] = i * 2;
    }
    
    // Device memory
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMalloc(&d_c, N * sizeof(float));
    
    printf("Host memory addresses:\n");
    printf("  h_a: %p\n  h_b: %p\n  h_c: %p\n", h_a, h_b, h_c);
    printf("\nDevice memory addresses:\n");
    printf("  d_a: %p\n  d_b: %p\n  d_c: %p\n\n", d_a, d_b, d_c);
    
    // TIME: Copy Host to Device
    cudaEventRecord(start);
    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("⏱️  Host→Device transfer: %.3f ms\n", milliseconds);
    
    // TIME: Kernel execution
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    
    printf("Kernel config: %d blocks × %d threads = %d total threads\n", 
           blocksPerGrid, threadsPerBlock, blocksPerGrid * threadsPerBlock);
    
    cudaEventRecord(start);
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("⏱️  Kernel execution: %.3f ms\n", milliseconds);
    
    // TIME: Copy Device to Host
    cudaEventRecord(start);
    cudaMemcpy(h_c, d_c, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("⏱️  Device→Host transfer: %.3f ms\n\n", milliseconds);

    // CPU Performance Comparison
        printf("\n=== CPU vs GPU Comparison ===\n");
        cudaEvent_t cpuStart, cpuStop;
        cudaEventCreate(&cpuStart);
        cudaEventCreate(&cpuStop);

        cudaEventRecord(cpuStart);
        vectorAddCPU(h_a, h_b, h_c, N);
        cudaEventRecord(cpuStop);
        cudaEventSynchronize(cpuStop);
        cudaEventElapsedTime(&milliseconds, cpuStart, cpuStop);
        printf("⏱️  CPU execution: %.3f ms\n", milliseconds);

        float totalGPU = 1.859 + 1.023 + 3.570;  // Use your actual values
        printf("\n📊 Total GPU time (incl. transfers): %.3f ms\n", totalGPU);
        printf("📊 GPU speedup (compute only): %.1fx faster\n", milliseconds / 1.023);

        cudaEventDestroy(cpuStart);
        cudaEventDestroy(cpuStop);
    
    // Verify results
    printf("First 5 results: ");
    for(int i = 0; i < 5; i++) printf("%.0f ", h_c[i]);
    printf("\nLast 5 results: ");
    for(int i = N-5; i < N; i++) printf("%.0f ", h_c[i]);
    printf("\n");
    
    // Cleanup
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}