// kernel_fusion.cu
#include <stdio.h>
#include <cuda.h>

// ❌ BAD: Separate kernels (2 global memory round-trips)
__global__ void relu(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = fmaxf(0.0f, data[idx]);
    }
}

__global__ void add_bias(float *data, float bias, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = data[idx] + bias;
    }
}

// ✅ GOOD: Fused kernel (1 global memory round-trip)
__global__ void relu_add_bias_fused(float *data, float bias, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = data[idx];        // 1 read
        val = fmaxf(0.0f, val);       // ReLU
        val = val + bias;              // Add bias
        data[idx] = val;               // 1 write
    }
}

int main() {
    int N = 10000000;
    float bias = 0.5f;
    size_t bytes = N * sizeof(float);
    
    float *d_data1, *d_data2;
    cudaMalloc(&d_data1, bytes);
    cudaMalloc(&d_data2, bytes);
    
    // Initialize with random data
    float *h_data = (float*)malloc(bytes);
    for(int i = 0; i < N; i++) h_data[i] = (float)i / N - 0.5f;
    cudaMemcpy(d_data1, h_data, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_data2, h_data, bytes, cudaMemcpyHostToDevice);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;
    
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    
    printf("=== Kernel Fusion Demo ===\n\n");
    
    // Test 1: Separate kernels
    cudaEventRecord(start);
    relu<<<blocks, threads>>>(d_data1, N);
    add_bias<<<blocks, threads>>>(d_data1, bias, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  Separate kernels (ReLU + AddBias): %.3f ms\n", ms);
    printf("   Memory transfers: 4 (2 reads + 2 writes)\n");
    
    // Test 2: Fused kernel
    cudaEventRecord(start);
    relu_add_bias_fused<<<blocks, threads>>>(d_data2, bias, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  Fused kernel:                       %.3f ms\n", ms);
    printf("   Memory transfers: 2 (1 read + 1 write)\n");
    
    printf("\n💡 Benefits of Kernel Fusion:\n");
    printf("  • Reduced global memory traffic (bandwidth bound)\n");
    printf("  • Fewer kernel launch overheads\n");
    printf("  • Better register utilization\n");
    printf("  • Used heavily in: PyTorch JIT, TensorRT, XLA\n");
    
    // Cleanup
    cudaFree(d_data1);
    cudaFree(d_data2);
    free(h_data);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}