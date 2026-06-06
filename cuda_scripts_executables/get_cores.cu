// gpu_cores.cu
#include <stdio.h>
#include <cuda_runtime.h>

// Convert SM version to cores per SM
int getSPcores(int major, int minor) {
    // Defines for GPU Architecture types
    typedef struct {
        int SM;  // 0xMm (hexadecimal notation), M = major, m = minor
        int Cores;
    } sSMtoCores;

    sSMtoCores nGpuArchCoresPerSM[] = {
        {0x30, 192}, // Kepler Generation (SM 3.0) GK10x class
        {0x32, 192}, // Kepler Generation (SM 3.2) GK10x class
        {0x35, 192}, // Kepler Generation (SM 3.5) GK11x class
        {0x37, 192}, // Kepler Generation (SM 3.7) GK21x class
        {0x50, 128}, // Maxwell Generation (SM 5.0) GM10x class
        {0x52, 128}, // Maxwell Generation (SM 5.2) GM20x class
        {0x53, 128}, // Maxwell Generation (SM 5.3) GM20x class
        {0x60,  64}, // Pascal Generation (SM 6.0) GP100 class
        {0x61, 128}, // Pascal Generation (SM 6.1) GP10x class
        {0x62, 128}, // Pascal Generation (SM 6.2) GP10x class
        {0x70,  64}, // Volta Generation (SM 7.0) GV100 class
        {0x72,  64}, // Volta Generation (SM 7.2) GV11b class
        {0x75,  64}, // Turing Generation (SM 7.5) TU10x class (T4, RTX 2080)
        {0x80,  64}, // Ampere Generation (SM 8.0) GA100 class (A100)
        {0x86, 128}, // Ampere Generation (SM 8.6) GA10x class (RTX 3090)
        {0x87, 128}, // Ampere Generation (SM 8.7) GA10x class
        {0x89, 128}, // Ada Generation (SM 8.9) AD10x class (RTX 4090)
        {0x90, 128}, // Hopper Generation (SM 9.0) GH100 class (H100)
        {-1, -1}     // Terminator
    };

    int index = 0;
    while (nGpuArchCoresPerSM[index].SM != -1) {
        if (nGpuArchCoresPerSM[index].SM == ((major << 4) + minor)) {
            return nGpuArchCoresPerSM[index].Cores;
        }
        index++;
    }

    // Unknown architecture, return conservative estimate
    printf("Unknown SM %d.%d, assuming 64 cores/SM\n", major, minor);
    return 64;
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    int coresPerSM = getSPcores(prop.major, prop.minor);
    int totalCores = prop.multiProcessorCount * coresPerSM;
    
    printf("=== GPU Core Information ===\n");
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Multiprocessors (SMs): %d\n", prop.multiProcessorCount);
    printf("CUDA Cores per SM: %d\n", coresPerSM);
    printf("Total CUDA Cores: %d\n", totalCores);
    printf("\nMax threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
    
    return 0;
}