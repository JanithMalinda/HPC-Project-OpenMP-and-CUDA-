#include <stdio.h>
#include <stdlib.h>
#include "../cuda_check.h"
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb_image.h"
#include "../stb_image_write.h"

__global__ void rgb_to_gray_kernel(const unsigned char *img, unsigned char *gray, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int base = idx * 3;
    unsigned char r = img[base + 0];
    unsigned char g = img[base + 1];
    unsigned char b = img[base + 2];
    gray[idx] = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b);
}

__constant__ int LAPLACIAN[9] = {0, -1, 0, -1, 4, -1, 0, -1, 0};

__global__ void laplacian_kernel(const unsigned char *gray, unsigned char *output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = width * height;
    if (idx >= total) return;

    int x = idx % width;
    int y = idx / width;

    int sum = 0;
    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int ny = y + ky;
            int nx = x + kx;
            if (ny < 0) ny = 0;
            if (ny >= height) ny = height - 1;
            if (nx < 0) nx = 0;
            if (nx >= width) nx = width - 1;

            sum += gray[ny * width + nx] * LAPLACIAN[(ky + 1) * 3 + (kx + 1)];
        }
    }

    if (sum < 0) sum = -sum;
    if (sum > 255) sum = 255;
    output[idx] = (unsigned char)sum;
}

int main() {
    int width, height, channels;
    unsigned char *img = stbi_load("../images/testing_images/input.jpg", &width, &height, &channels, 3);
    if (!img) {
        printf("ERROR: Could not load image.\n");
        return 1;
    }
    printf("Image loaded: %d x %d pixels\n", width, height);

    int total = width * height;
    unsigned char *pinned = NULL;
    CUDA_CHECK(cudaHostAlloc(&pinned, total * 3, cudaHostAllocDefault));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total * 3; i++) {
        pinned[i] = img[i];
    }

    unsigned char *d_img = NULL;
    unsigned char *d_gray = NULL;
    unsigned char *d_output = NULL;
    CUDA_CHECK(cudaMalloc(&d_img, total * 3));
    CUDA_CHECK(cudaMalloc(&d_gray, total));
    CUDA_CHECK(cudaMalloc(&d_output, total));
    CUDA_CHECK(cudaMemcpy(d_img, pinned, total * 3, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, 0));

    int blockSize = 256;
    int gridSize = (total + blockSize - 1) / blockSize;
    rgb_to_gray_kernel<<<gridSize, blockSize>>>(d_img, d_gray, total);
    laplacian_kernel<<<gridSize, blockSize>>>(d_gray, d_output, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
    printf("[HYBRID] Laplacian Filter time: %.4f seconds\n", elapsed / 1000.0f);

    unsigned char *output = (unsigned char *)malloc(total);
    if (!output) {
        printf("ERROR: Memory allocation failed.\n");
        cudaFree(d_img);
        cudaFree(d_gray);
        cudaFree(d_output);
        cudaFreeHost(pinned);
        stbi_image_free(img);
        return 1;
    }

    CUDA_CHECK(cudaMemcpy(output, d_output, total, cudaMemcpyDeviceToHost));
    stbi_write_jpg("output/laplacian/laplacian_hybrid.jpg", width, height, 1, output, 95);
    printf("Output saved to: output/laplacian/laplacian_hybrid.jpg\n");

    cudaFree(d_img);
    cudaFree(d_gray);
    cudaFree(d_output);
    cudaFreeHost(pinned);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    stbi_image_free(img);
    free(output);

    return 0;
}
