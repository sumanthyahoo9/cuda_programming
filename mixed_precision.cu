// mixed_precision.cu
// Demonstrates FP16 vs FP32 performance and precision trade-offs

#include <stdio.h>
#include <cuda.h>
#include <cuda_fp16.h>

// FP32 Matrix Multiply (Standard precision)
__global__ void matmul_fp32(float *A, float *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if(row < N && col < N) {
        float sum = 0.0f;
        for(int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// FP16 Matrix Multiply (Half precision)
__global__ void matmul_fp16(__half *A, __half *B, __half *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if(row < N && col < N) {
        __half sum = __float2half(0.0f);
        for(int k = 0; k < N; k++) {
            sum = __hadd(sum, __hmul(A[row * N + k], B[k * N + col]));
        }
        C[row * N + col] = sum;
    }
}

// Mixed Precision: Compute in FP16, accumulate in FP32
__global__ void matmul_mixed(__half *A, __half *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if(row < N && col < N) {
        float sum = 0.0f;  // FP32 accumulator
        for(int k = 0; k < N; k++) {
            float a = __half2float(A[row * N + k]);
            float b = __half2float(B[k * N + col]);
            sum += a * b;
        }
        C[row * N + col] = sum;
    }
}

// Convert FP32 to FP16
__global__ void convert_fp32_to_fp16(float *input, __half *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n) {
        output[idx] = __float2half(input[idx]);
    }
}

void printGPUInfo() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    printf("=== Mixed Precision Capabilities ===\n");
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    if(prop.major >= 7) {
        printf("✅ Tensor Cores: Available (8× FP16 speedup possible)\n");
    } else {
        printf("❌ Tensor Cores: Not available (requires compute 7.0+)\n");
    }
    printf("\n");
}

int main() {
    printGPUInfo();
    
    int N = 512;  // Smaller for demo
    size_t bytes_fp32 = N * N * sizeof(float);
    size_t bytes_fp16 = N * N * sizeof(__half);
    
    // Allocate host memory
    float *h_A = (float*)malloc(bytes_fp32);
    float *h_B = (float*)malloc(bytes_fp32);
    float *h_C_fp32 = (float*)malloc(bytes_fp32);
    float *h_C_mixed = (float*)malloc(bytes_fp32);
    
    // Initialize
    for(int i = 0; i < N * N; i++) {
        h_A[i] = (float)(rand() % 100) / 100.0f;
        h_B[i] = (float)(rand() % 100) / 100.0f;
    }
    
    // Allocate device memory
    float *d_A_fp32, *d_B_fp32, *d_C_fp32;
    __half *d_A_fp16, *d_B_fp16, *d_C_fp16;
    float *d_C_mixed;
    
    cudaMalloc(&d_A_fp32, bytes_fp32);
    cudaMalloc(&d_B_fp32, bytes_fp32);
    cudaMalloc(&d_C_fp32, bytes_fp32);
    cudaMalloc(&d_A_fp16, bytes_fp16);
    cudaMalloc(&d_B_fp16, bytes_fp16);
    cudaMalloc(&d_C_fp16, bytes_fp16);
    cudaMalloc(&d_C_mixed, bytes_fp32);
    
    // Copy to device
    cudaMemcpy(d_A_fp32, h_A, bytes_fp32, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_fp32, h_B, bytes_fp32, cudaMemcpyHostToDevice);
    
    // Convert to FP16
    int threads = 256;
    int blocks = (N * N + threads - 1) / threads;
    convert_fp32_to_fp16<<<blocks, threads>>>(d_A_fp32, d_A_fp16, N * N);
    convert_fp32_to_fp16<<<blocks, threads>>>(d_B_fp32, d_B_fp16, N * N);
    
    // Timing setup
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;
    
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    
    printf("=== Performance Comparison (Matrix: %dx%d) ===\n\n", N, N);
    
    // Test 1: FP32
    cudaEventRecord(start);
    matmul_fp32<<<grid, block>>>(d_A_fp32, d_B_fp32, d_C_fp32, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  FP32 (full precision):     %.3f ms\n", ms);
    float fp32_time = ms;
    
    // Test 2: FP16
    cudaEventRecord(start);
    matmul_fp16<<<grid, block>>>(d_A_fp16, d_B_fp16, d_C_fp16, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  FP16 (half precision):     %.3f ms (%.1fx speedup)\n", ms, fp32_time/ms);
    
    // Test 3: Mixed precision
    cudaEventRecord(start);
    matmul_mixed<<<grid, block>>>(d_A_fp16, d_B_fp16, d_C_mixed, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️  Mixed (FP16→FP32 accum):   %.3f ms\n\n", ms);
    
    cudaMemcpy(h_C_fp32, d_C_fp32, bytes_fp32, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C_mixed, d_C_mixed, bytes_fp32, cudaMemcpyDeviceToHost);
    
    // Check accuracy
    float max_diff = 0.0f;
    for(int i = 0; i < 10; i++) {
        float diff = fabsf(h_C_fp32[i] - h_C_mixed[i]);
        if(diff > max_diff) max_diff = diff;
    }
    printf("🎯 Accuracy Check:\n");
    printf("   Max difference (FP32 vs Mixed): %.6f\n\n", max_diff);
    
    printf("💾 Memory Savings:\n");
    printf("   FP32: %.1f MB per matrix\n", bytes_fp32 / 1e6);
    printf("   FP16: %.1f MB per matrix (50%% reduction)\n", bytes_fp16 / 1e6);
    printf("   Training a 7B model:\n");
    printf("     - FP32: ~28 GB\n");
    printf("     - FP16/BF16: ~14 GB (2× memory saved!)\n\n");
    
    printf("📊 Precision Ranges:\n");
    printf("   FP32: ±1.4e-45 to ±3.4e38 (~7 decimal digits)\n");
    printf("   FP16: ±6.0e-8 to ±6.5e4 (~3 decimal digits)\n");
    printf("   BF16: ±1.4e-45 to ±3.4e38 (~2 decimal digits)\n\n");
    
    printf("💡 When to Use Each:\n\n");
    printf("FP32:\n  ✅ Default, most stable\n  ✅ Small models\n\n");
    printf("FP16:\n  ✅ Inference\n  ✅ Large models with loss scaling\n  ⚠️  Needs careful tuning\n\n");
    printf("BF16:\n  ✅ Modern training standard (A100/H100)\n  ✅ Same range as FP32\n  ✅ No loss scaling needed\n\n");
    
    printf("🔧 PyTorch Example:\n");
    printf("```python\n");
    printf("from torch.cuda.amp import autocast, GradScaler\n\n");
    printf("scaler = GradScaler()\n");
    printf("with autocast():  # Auto FP16/BF16\n");
    printf("    output = model(input)\n");
    printf("    loss = criterion(output, target)\n");
    printf("scaler.scale(loss).backward()\n");
    printf("scaler.step(optimizer)\n");
    printf("```\n");
    
    // Cleanup
    cudaFree(d_A_fp32); cudaFree(d_B_fp32); cudaFree(d_C_fp32);
    cudaFree(d_A_fp16); cudaFree(d_B_fp16); cudaFree(d_C_fp16);
    cudaFree(d_C_mixed);
    free(h_A); free(h_B); free(h_C_fp32); free(h_C_mixed);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    
    return 0;
}