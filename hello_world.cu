#include "stdio.h"
#include "iostream"
#include "common/book.h"

/**
 * @brief This function will be executed on devices (GPU)
 *
 * @return __global__
 */
__global__ void kernel(void) {}

int main(int argc, char const *argv[])
{
    kernel<<<1, 1>>>();
    printf("Hello World\n");
    return 0;
}
