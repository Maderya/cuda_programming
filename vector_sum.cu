#include <stdio.h>
#include "common/book.h"
#include <chrono>
#define N 10

//  Vector SUM Using CPU
void add(int *a, int *b, int *c)
{
    int tid = 0;
    while (tid < N)
    {
        c[tid] = a[tid] + b[tid];
        tid += 1;
    }
}

__global__ void gpu_add(int *a, int *b, int *c)
{
    // int tid = blockIdx.x;
    int tid = threadIdx.x;

    if (tid < N)
    {
        c[tid] = a[tid] + b[tid];
    }
}

int main(int argc, char const *argv[])
{

    int a[N], b[N], c[N];
    int *dev_a, *dev_b, *dev_c;

    //  Fill Array a and b
    for (int i = 0; i < N; i++)
    {
        a[i] = -i;
        b[i] = i * i;
    }

    // vector sum using CPU
    add(a, b, c);
    // display result
    // for (int i = 0; i < N; i++)
    // {
    //     printf("%d + %d = %d\n", a[i], b[i], c[i]);
    // }

    // ---- GPU Parrallelism ---
    // --- Allocate Memory
    HANDLE_ERROR(cudaMalloc((void **)&dev_a, N * sizeof(int)));
    HANDLE_ERROR(cudaMalloc((void **)&dev_b, N * sizeof(int)));
    HANDLE_ERROR(cudaMalloc((void **)&dev_c, N * sizeof(int)));

    //  Fill Array a and b
    for (int i = 0; i < N; i++)
    {
        a[i] = -i;
        b[i] = i * i;
    }

    // --- Copy from Host to Device
    HANDLE_ERROR(cudaMemcpy(dev_a, a, N * sizeof(int), cudaMemcpyHostToDevice));
    HANDLE_ERROR(cudaMemcpy(dev_b, b, N * sizeof(int), cudaMemcpyHostToDevice));

    // --- GPU Add
    auto start_time = std::chrono::high_resolution_clock::now();
    gpu_add<<<1, N>>>(dev_a, dev_b, dev_c);
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    printf("Elapsed Time = %ld microsecond\n", duration.count());

    // -- copy result from device to host ---
    HANDLE_ERROR(cudaMemcpy(c, dev_c, N * sizeof(int), cudaMemcpyDeviceToHost));

    // --- Display Result ---
    for (int i = 0; i < N; i++)
    {
        printf("%d + %d = %d \n", a[i], b[i], c[i]);
    }

    // release memory
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);

    return 0;
}
