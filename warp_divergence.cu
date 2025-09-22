#include <stdio.h>
#include <chrono>
#include "common/common.h"
#include <stdlib.h>

__global__ void mathKernel1(float* c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float a, b;
    a = b = 0.0f;

    if (idx % 2 == 0)
    {
        a = 100.0f;
    }
    else {
        b = 200.0f;
    }
    c[idx] = a + b;

}

__global__ void mathKernel2(float* c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float a, b;
    a = b = 0.0f;

    if ((idx / warpSize) % 2 == 0)
    {
        a = 100.0f;
    }
    else {
        b = 200.0f;
    }
    c[idx] = a + b;

}

__global__ void warmingUP(float* c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float a, b;
    a = b = 0.0f;

    if ((idx / warpSize) % 2 == 0)
    {
        a = 100.0f;
    }
    else {
        b = 200.0f;
    }
    c[idx] = a + b;

}


int main(int argc, char const* argv[])
{
    // system("clear");
    //  Grid block size
    int size = 64;
    int blocksize = 64;

    dim3 block(blocksize, 1);
    dim3 grid((size + block.x - 1) / block.x, 1);

    // Allocate Device Memory
    float* d_c;
    size_t n_bytes = size * sizeof(float);
    cudaMalloc((void**)&d_c, n_bytes);

    // Warm up kernel
    cudaDeviceSynchronize();
    auto start_warmup = std::chrono::high_resolution_clock::now();
    warmingUP << <grid, block >> > (d_c);
    cudaDeviceSynchronize();
    auto end_warmup = std::chrono::high_resolution_clock::now();
    auto dur_warmpup = std::chrono::duration_cast<std::chrono::microseconds>(end_warmup - start_warmup);
    printf("warmup <<<%4d %4d>>> elapsed %ld microsec \n", grid.x, block.x, dur_warmpup.count());

    auto start_kernel1 = std::chrono::high_resolution_clock::now();
    mathKernel1 << <grid, block >> > (d_c);
    auto end_kernel1 = std::chrono::high_resolution_clock::now();
    auto dur_kernel1 = std::chrono::duration_cast<std::chrono::microseconds>(end_kernel1 - start_kernel1);
    printf("Kernel_1 time = %ld microsec \n", dur_kernel1.count());

    cudaDeviceSynchronize();

    auto start_kernel2 = std::chrono::high_resolution_clock::now();
    mathKernel2 << <grid, block >> > (d_c);
    auto end_kernel2 = std::chrono::high_resolution_clock::now();
    auto dur_kernel2 = std::chrono::duration_cast<std::chrono::microseconds>(end_kernel2 - start_kernel2);
    printf("Kernel_2 time = %ld microsec \n", dur_kernel2.count());




    return 0;
}
