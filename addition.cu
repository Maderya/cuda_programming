#include <iostream>
#include "common/book.h"



__global__ void add(int a, int b, int *c){
    *c = a + b;
}


int main(int argc, char const *argv[])
{
    int c;
    int *dev_c;

    // Allocate memory on GPU (device)
    HANDLE_ERROR(cudaMalloc((void **)&dev_c, sizeof(int)));
    
    //  call void add function to be executed in gpu
    add <<<1,1>>> (2,7, dev_c);

    // copy result from devices (GPU) to host (CPU)
    HANDLE_ERROR(cudaMemcpy(&c,dev_c,sizeof(int), cudaMemcpyDeviceToHost));
    
    // Print Result
    printf("2 + 7 = %d \n",c);
    
    // Release memory
    cudaFree(dev_c);

    return 0;
}
