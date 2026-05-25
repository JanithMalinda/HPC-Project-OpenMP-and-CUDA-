#include <stdio.h>
#include <stdlib.h>
#include "../cuda_check.h"
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb_image.h"
#include "../stb_image_write.h"

__constant__ float GAUSSIAN_KERNEL[25];

__global__ void gaussian_kernel(const unsigned char *img, unsigned char *output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = width * height;
    if (idx >= total) return;

    int x = idx % width;
    int y = idx / width;

    float sum_r = 0.0f;
    float sum_g = 0.0f;
    float sum_b = 0.0f;

    for (int ky = -2; ky <= 2; ky++) {
        int ny = y + ky;
        if (ny < 0) ny = 0;
        if (ny >= height) ny = height - 1;
        for (int kx = -2; kx <= 2; kx++) {
            int nx = x + kx;
            if (nx < 0) nx = 0;
            if (nx >= width) nx = width - 1;

            int nidx = (ny * width + nx) * 3;
            float w = GAUSSIAN_KERNEL[(ky + 2) * 5 + (kx + 2)];
            sum_r += w * img[nidx + 0];
            sum_g += w * img[nidx + 1];
            sum_b += w * img[nidx + 2];
        }
    }

    int out_idx = idx * 3;
    output[out_idx + 0] = (unsigned char)sum_r;
    output[out_idx + 1] = (unsigned char)sum_g;
    output[out_idx + 2] = (unsigned char)sum_b;
}

int main() {
    int width, height, channels;
    unsigned char *img = stbi_load("../images/testing_images/input.jpg", &width, &height, &channels, 3);
    if (!img) {
        printf("ERROR: Could not load image.\n");
        return 1;
    }
    printf("Image loaded: %d x %d pixels\n", width, height);

    const int K[5][5] = {
        { 2,  4,  5,  4,  2},
        { 4,  9, 12,  9,  4},
        { 5, 12, 15, 12,  5},
        { 4,  9, 12,  9,  4},
        { 2,  4,  5,  4,  2}
    };
    float hostKernel[25];
    for (int ky = 0; ky < 5; ky++)
        for (int kx = 0; kx < 5; kx++)
            hostKernel[ky * 5 + kx] = K[ky][kx] / 159.0f;
    CUDA_CHECK(cudaMemcpyToSymbol(GAUSSIAN_KERNEL, hostKernel, sizeof(hostKernel)));

    int total = width * height;
    unsigned char *pinned = NULL;
    CUDA_CHECK(cudaHostAlloc(&pinned, total * 3, cudaHostAllocDefault));
    
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total * 3; i++) {
        pinned[i] = img[i];
    }

    unsigned char *d_img = NULL;
    unsigned char *d_output = NULL;
    CUDA_CHECK(cudaMalloc(&d_img, total * 3));
    CUDA_CHECK(cudaMalloc(&d_output, total * 3));
    CUDA_CHECK(cudaMemcpy(d_img, pinned, total * 3, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, 0));

    int blockSize = 256;
    int gridSize = (total + blockSize - 1) / blockSize;
    gaussian_kernel<<<gridSize, blockSize>>>(d_img, d_output, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
    printf("[HYBRID] Gaussian Blur time: %.4f seconds\n", elapsed / 1000.0f);

    unsigned char *output = (unsigned char *)malloc(total * 3);
    if (!output) {
        printf("ERROR: Memory allocation failed.\n");
        cudaFree(d_img);
        cudaFree(d_output);
        cudaFreeHost(pinned);
        stbi_image_free(img);
        return 1;
    }

    CUDA_CHECK(cudaMemcpy(output, d_output, total * 3, cudaMemcpyDeviceToHost));
    stbi_write_jpg("output/gaussian/gaussian_hybrid.jpg", width, height, 3, output, 95);
    printf("Output saved to: output/gaussian/gaussian_hybrid.jpg\n");

    cudaFree(d_img);
    cudaFree(d_output);
    cudaFreeHost(pinned);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    stbi_image_free(img);
    free(output);

    return 0;
}
