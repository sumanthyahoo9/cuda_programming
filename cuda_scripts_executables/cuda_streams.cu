// cuda_streams.cu
// Demonstrates overlapping computation and data transfer using CUDA streams

#include <stdio.h>
#include <cuda_runtime.h>

// Simple kernel for demonstration
__global__ void vectorAdd(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Artificial work to make kernel slower
        float result = 0.0f;
        for(int i = 0; i < 100; i++) {
            result += a[idx] + b[idx];
        }
        c[idx] = result / 100.0f;
    }
}

void printStreamInfo() {
    printf("=== CUDA Streams Concept ===\n\n");
    printf("🎯 Goal: Overlap operations that would otherwise wait:\n");
    printf("   • CPU → GPU transfer (Host to Device)\n");
    printf("   • GPU computation (Kernel execution)\n");
    printf("   • GPU → CPU transfer (Device to Host)\n\n");
    
    printf("Without Streams (Sequential):\n");
    printf("  [H→D]──[Kernel]──[D→H]──[H→D]──[Kernel]──[D→H]\n");
    printf("   └─────────────┘  └─────────────┘\n");
    printf("      Batch 1           Batch 2\n\n");
    
    printf("With Streams (Overlapped):\n");
    printf("  Stream 0: [H→D]──[Kernel]──[D→H]\n");
    printf("  Stream 1:      [H→D]──[Kernel]──[D→H]\n");
    printf("  Stream 2:           [H→D]──[Kernel]──[D→H]\n");
    printf("            └───────────────────────┘\n");
    printf("            All happen in parallel!\n\n");
}

int main() {
    printStreamInfo();
    
    // Parameters
    const int N = 1 << 20;  // 1M elements per batch
    const int numBatches = 4;
    const int batchSize = N;
    
    size_t bytes = batchSize * sizeof(float);
    
    printf("📊 Test Configuration:\n");
    printf("   Elements per batch: %d\n", batchSize);
    printf("   Number of batches: %d\n", numBatches);
    printf("   Bytes per batch: %.2f MB\n\n", bytes / 1e6);
    
    // Allocate pinned (page-locked) host memory for async transfers
    float *h_a, *h_b, *h_c;
    cudaMallocHost(&h_a, numBatches * bytes);  // Pinned memory
    cudaMallocHost(&h_b, numBatches * bytes);
    cudaMallocHost(&h_c, numBatches * bytes);
    
    // Initialize
    for(int i = 0; i < numBatches * batchSize; i++) {
        h_a[i] = i * 0.001f;
        h_b[i] = i * 0.002f;
    }
    
    // Allocate device memory
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, numBatches * bytes);
    cudaMalloc(&d_b, numBatches * bytes);
    cudaMalloc(&d_c, numBatches * bytes);
    
    // Timing events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float milliseconds;
    
    int threads = 256;
    int blocks = (batchSize + threads - 1) / threads;
    
    // ========================================================================
    // Test 1: Sequential (No Streams) - DEFAULT BEHAVIOR
    // ========================================================================
    printf("⏱️  Test 1: Sequential (No Streams)\n");
    printf("   Each batch completes before next starts...\n");
    
    cudaEventRecord(start);
    
    for(int i = 0; i < numBatches; i++) {
        int offset = i * batchSize;
        
        // Transfer H→D
        cudaMemcpy(d_a + offset, h_a + offset, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b + offset, h_b + offset, bytes, cudaMemcpyHostToDevice);
        
        // Compute
        vectorAdd<<<blocks, threads>>>(d_a + offset, d_b + offset, d_c + offset, batchSize);
        
        // Transfer D→H
        cudaMemcpy(h_c + offset, d_c + offset, bytes, cudaMemcpyDeviceToHost);
    }
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    float sequential_time = milliseconds;
    
    printf("   Time: %.2f ms\n\n", sequential_time);
    
    // ========================================================================
    // Test 2: With Streams - OVERLAPPED EXECUTION
    // ========================================================================
    printf("⏱️  Test 2: With CUDA Streams\n");
    printf("   Batches overlap: transfer + compute + transfer...\n");
    
    // Create streams
    cudaStream_t streams[numBatches];
    for(int i = 0; i < numBatches; i++) {
        cudaStreamCreate(&streams[i]);
    }
    
    cudaEventRecord(start);
    
    for(int i = 0; i < numBatches; i++) {
        int offset = i * batchSize;
        
        // All operations in this stream execute in order
        // But different streams execute in parallel!
        
        // Transfer H→D (async)
        cudaMemcpyAsync(d_a + offset, h_a + offset, bytes, 
                       cudaMemcpyHostToDevice, streams[i]);
        cudaMemcpyAsync(d_b + offset, h_b + offset, bytes, 
                       cudaMemcpyHostToDevice, streams[i]);
        
        // Compute (async)
        vectorAdd<<<blocks, threads, 0, streams[i]>>>(
            d_a + offset, d_b + offset, d_c + offset, batchSize);
        
        // Transfer D→H (async)
        cudaMemcpyAsync(h_c + offset, d_c + offset, bytes, 
                       cudaMemcpyDeviceToHost, streams[i]);
    }
    
    // Wait for all streams to complete
    for(int i = 0; i < numBatches; i++) {
        cudaStreamSynchronize(streams[i]);
    }
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    float stream_time = milliseconds;
    
    printf("   Time: %.2f ms\n\n", stream_time);
    
    // Results
    printf("============================================================\n");
    printf("\n📈 RESULTS:\n");
    printf("============================================================\n");
    printf("\n");
    printf("Sequential time:  %.2f ms\n", sequential_time);
    printf("Streams time:     %.2f ms\n", stream_time);
    printf("Speedup:          %.2fx faster\n", sequential_time / stream_time);
    printf("Time saved:       %.2f ms (%.1f%%)\n", 
           sequential_time - stream_time, 
           (1 - stream_time/sequential_time) * 100);
    printf("\n");
    
    // Explanation
    printf("💡 Why Streams Help:\n\n");
    printf("1. **Overlap Transfer & Compute**:\n");
    printf("   While GPU computes batch N, CPU→GPU transfers batch N+1\n\n");
    
    printf("2. **Hide Latency**:\n");
    printf("   PCIe transfer time hidden behind kernel execution\n\n");
    
    printf("3. **Better Hardware Utilization**:\n");
    printf("   • Copy engines work while compute cores work\n");
    printf("   • Separate hardware paths don't block each other\n\n");
    
    printf("⚠️  Requirements for Overlap:\n");
    printf("   ✅ Use cudaMallocHost() for pinned memory\n");
    printf("   ✅ Use cudaMemcpyAsync() instead of cudaMemcpy()\n");
    printf("   ✅ Use different streams for independent work\n");
    printf("   ✅ GPU must support concurrent operations\n\n");
    
    printf("🎯 Real-World Usage:\n");
    printf("   • Deep Learning: Overlap data loading & training\n");
    printf("   • Video Processing: Process frame N while loading N+1\n");
    printf("   • Simulations: Compute next timestep while saving current\n");
    printf("   • Multi-GPU: Each GPU has its own stream\n\n");
    
    printf("🔧 PyTorch Example:\n");
    printf("```python\n");
    printf("# Create streams\n");
    printf("stream1 = torch.cuda.Stream()\n");
    printf("stream2 = torch.cuda.Stream()\n\n");
    printf("# Overlap forward passes\n");
    printf("with torch.cuda.stream(stream1):\n");
    printf("    output1 = model(batch1)\n\n");
    printf("with torch.cuda.stream(stream2):\n");
    printf("    output2 = model(batch2)  # Runs in parallel!\n\n");
    printf("# Wait for both\n");
    printf("torch.cuda.synchronize()\n");
    printf("```\n");
    
    // Cleanup
    for(int i = 0; i < numBatches; i++) {
        cudaStreamDestroy(streams[i]);
    }
    
    cudaFreeHost(h_a);
    cudaFreeHost(h_b);
    cudaFreeHost(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}