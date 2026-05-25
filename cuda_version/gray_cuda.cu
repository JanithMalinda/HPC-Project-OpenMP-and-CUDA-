#include <stdio.h>
#include <stdlib.h>
#include "../cuda_check.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb_image.h"
#include "../stb_image_write.h"

__global__ void grayscale_kernel(const unsigned char *img, unsigned char *output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = width * height;
    if (idx >= total) return;

    int base = idx * 3;
    unsigned char r = img[base + 0];
    unsigned char g = img[base + 1];
    unsigned char b = img[base + 2];

    output[idx] = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b);
}

int main() {
    int width, height, channels;
    unsigned char *img = stbi_load("../images/testing_images/input.jpg", &width, &height, &channels, 3);
    if (!img) {
        printf("ERROR: Could not load image.\n");
        return 1;
    }
    printf("Image loaded: %d x %d pixels, %d channels\n", width, height, channels);

    int total = width * height;
    unsigned char *output = (unsigned char *)malloc(total);
    if (!output) {
        printf("ERROR: Memory allocation failed.\n");
        stbi_image_free(img);
        return 1;
    }

    unsigned char *d_img = NULL;
    unsigned char *d_output = NULL;
    CUDA_CHECK(cudaMalloc(&d_img, total * 3));
    CUDA_CHECK(cudaMalloc(&d_output, total));
    CUDA_CHECK(cudaMemcpy(d_img, img, total * 3, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, 0));

    int blockSize = 256;
    int gridSize = (total + blockSize - 1) / blockSize;
    grayscale_kernel<<<gridSize, blockSize>>>(d_img, d_output, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
    printf("[CUDA] Grayscale time: %.4f seconds\n", elapsed / 1000.0f);

    CUDA_CHECK(cudaMemcpy(output, d_output, total, cudaMemcpyDeviceToHost));

    stbi_write_jpg("output/grayscale/gray_cuda.jpg", width, height, 1, output, 95);
    printf("Output saved to: output/grayscale/gray_cuda.jpg\n");

    cudaFree(d_img);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    stbi_image_free(img);
    free(output);

    return 0;
}
