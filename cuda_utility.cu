#include <stdio.h>
#include "common/book.h"

int main(int argc, char const *argv[])
{
    int count;
    cudaDeviceProp prop;

    HANDLE_ERROR(cudaGetDeviceCount(&count));

    for (int i = 0; i < count; i++)
    {
        HANDLE_ERROR(cudaGetDeviceProperties(&prop,i));
        printf("--- General Information for Device = %d ---\n", i);
        printf("name: %s\n", prop.name);
        printf("Total Global Memory: %zu\n", prop.totalGlobalMem);
        printf("Device Computer Capability, major ver : %d\n", prop.major);
        printf("Device Computer Capability, minor ver : %d\n", prop.minor);
        printf("clock rate : %d\n", prop.clockRate);
        printf("Total Const Memory: %zu\n", prop.totalConstMem);
    }
    

    return 0;
}
