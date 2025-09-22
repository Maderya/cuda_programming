#include <stdio.h>
#include <chrono>
#include <cuda.h>
#include "common/book.h"

/**
 * @brief Print element of a matrix
 *
 * @param a : array
 * @param width : matrix width
 * @param height : matrix height
 */
void print_matrix(int* a, int width, int height) {
    for (int i = 0; i < height; i++)
    {
        printf("|");
        for (int j = 0; j < width; j++)
        {

            printf(" %d ", a[i * height + j]);

        }
        printf("|\n");

    }
    printf("\n");
}

/**
 * @brief Do element wise multiplication (dot product) on GPU
 *
 * @param a : input matrix A
 * @param b : input matrix B
 * @param c : output matrix C
 * @param height : matrix height
 * @param width : matrix width
 * @note height == width
 * @return __global__
 */

__global__ void matrix_dot_product(int* a, int* b, int* c, int height, int width)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = iy * height + ix;
    if (ix < height && iy < width)
    {
        c[idx] = a[idx] * b[idx];
    }

}

/**
 * @brief Do matrix cross product multiplication on GPU
 *
 * @param A : input matrix A
 * @param B : input matrix B
 * @param C : output matrix C
 * @param height : matrix height
 * @param width : matrix width
 * @note height == width
 * @return __global__
 */

__global__ void matrix_cross_product(const int* A, const int* B, int* C,
    int height, int width)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < height && iy < width) {
        int sum = 0;
        for (int k = 0; k < width; ++k) {
            int a = A[ix * width + k];    // A[i][k]
            int b = B[k * width + iy];    // B[k][j]
            sum += a * b;
        }
        C[ix * width + iy] = sum;        // C[i][j]
    }
}


/**
 * @brief Do element wise multiplication (dot product) on CPU
 *
 * @param a : input matrix A
 * @param b : input matrix B
 * @param c : output matrix C
 * @param height : matrix height
 * @param width : matrix width
 * @note height == width
 * @return __global__
 */

void cpu_matrix_dot_product(int* a, int* b, int* c, int width, int height)
{
    for (int i = 0; i < height; i++)
    {
        for (int j = 0; j < width; j++)
        {

            c[i * height + j] = a[i * height + j] * b[i * height + j];

        }

    }
}

/**
 * @brief Do matrix cross product multiplication on CPU
 *
 * @param A : input matrix A
 * @param B : input matrix B
 * @param C : output matrix C
 * @param height : matrix height
 * @param width : matrix width
 * @note height == width
 * @return __global__
 */
void cpu_matrix_cross_product(int* a, int* b, int* c, int width, int height)
{
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < width; ++k) {
                float A = a[i * width + k];
                float B = b[k * width + j];
                sum += A * B;
            }
            c[i * width + j] = sum;
        }
    }
}



int main(int argc, char const* argv[])
{
    //  Matrix Variable
    int mat_width = 720;
    int mat_height = 720;
    int a[mat_height][mat_width], b[mat_height][mat_width], c[mat_height][mat_width], c_cpu[mat_height][mat_width];
    int* dev_a, * dev_b, * dev_c;

    // Grid and Block Size
    dim3 block_size(32, 32);
    dim3 grid_size((mat_width + block_size.x - 1) / block_size.y, (mat_height + block_size.y - 1) / block_size.y);

    // Generate number for input a and b and output c to all zero
    for (int i = 0; i < mat_height; i++)
    {
        for (int j = 0; j < mat_width; j++)
        {
            a[i][j] = j * 2;
            b[i][j] = j * 3;
            c[i][j] = 0;
            c_cpu[i][j] = 0;
        }

    }

    // --- CPU ---
    auto start_time = std::chrono::high_resolution_clock::now();
    // cpu_matrix_addition((int*)a, (int*)b, (int*)c_cpu, mat_width, mat_width);
    cpu_matrix_cross_product((int*)a, (int*)b, (int*)c, mat_width, mat_height);
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    printf("CPU Elapsed Time = %ld milliseconds\n", duration.count());

    // --- GPU ---
    //  Allocate device memory
    cudaMalloc((void**)&dev_a, mat_height * mat_width * sizeof(int));
    cudaMalloc((void**)&dev_b, mat_height * mat_width * sizeof(int));
    cudaMalloc((void**)&dev_c, mat_height * mat_width * sizeof(int));

    // Move Memory from host to device
    cudaMemcpy(dev_a, a, mat_height * mat_width * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b, b, mat_height * mat_width * sizeof(int), cudaMemcpyHostToDevice);

    // Call kernel
    auto start = std::chrono::high_resolution_clock::now();
    // matrix_addition << <grid_size, block_size >> > (dev_a, dev_b, dev_c, mat_height, mat_width);
    matrix_cross_product << <grid_size, block_size >> > (dev_a, dev_b, dev_c, mat_height, mat_width);
    auto end = std::chrono::high_resolution_clock::now();
    auto dur_gpu = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    printf("GPU Elapsed Time = %.3f millisecond\n", ((float)(dur_gpu.count()) / 1000));

    cudaMemcpy(c, dev_c, mat_height * mat_width * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);

    return 0;
}
