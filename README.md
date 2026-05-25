# EC7207 – HPC Project | Group 03
## Parallel Image Kernel Processing (Serial + OpenMP + CUDA + Hybrid)

**Members:**
- EG/2020/3989 – Jayasinghe U. R.     → Grayscale Filter
- EG/2020/4029 – Kulathilaka W. A. S. P. → Gaussian Blur
- EG/2020/4064 – Malinda H. W. J.     → Sobel + Laplacian

---

## Folder Structure

```
HPC-Project-Group03/
├── stb_image.h
├── stb_image_write.h
├── compile_run.sh
├── images/
│   └── testing_images/
│       └── input.jpg
│
├── serial_version/          # CPU baseline (reference output)
│   ├── gray_scale_filter.c
│   ├── gaussian_blur.c
│   ├── sobel_filter.c
│   ├── laplacian_filter.c
│   └── output/
│
├── openmp_version/          # CPU multi-threading
│   ├── gray_scale_filter.c
│   ├── gaussian_blur.c
│   ├── sobel_filter.c
│   ├── laplacian_filter.c
│   └── output/
│
├── cuda_version/            # GPU (NVIDIA CUDA)
│   ├── gray_cuda.cu
│   ├── gaussian_cuda.cu
│   ├── sobel_cuda.cu
│   ├── laplacian_cuda.cu
│   └── output/
│
└── hybrid_version/          # OpenMP + CUDA
    ├── gray_hybrid.cu
    ├── gaussian_hybrid.cu
    ├── sobel_hybrid.cu
    ├── laplacian_hybrid.cu
    └── output/
```

---

### Compile and run (all four versions + summary table)

```bash
bash compile_run.sh
```

Requires **gcc** (with OpenMP), and **nvcc** (CUDA toolkit) for GPU builds. If `nvcc` is missing, serial and OpenMP still run; CUDA/Hybrid show `N/A` in the table.

### OR compile individually:

```bash
# Serial
cd serial_version
gcc gray_scale_filter.c -o gray_serial -lm && ./gray_serial

# OpenMP
cd openmp_version
gcc -fopenmp gray_scale_filter.c -o gray_omp -lm && ./gray_omp

# CUDA
cd cuda_version
nvcc -std=c++14 -I.. gray_cuda.cu -o gray_cuda && ./gray_cuda

# Hybrid (OpenMP + CUDA)
cd hybrid_version
nvcc -std=c++14 -Xcompiler -fopenmp -I.. gray_hybrid.cu -o gray_hybrid && ./gray_hybrid
```

---

## Filters Explained

| Filter | What it does | Kernel size |
|---|---|---|
| Grayscale | RGB → single brightness value | Formula (no kernel) |
| Gaussian Blur | Smooths/blurs using weighted average | 5×5 |
| Sobel Edge Detection | Finds edges using gradient in X and Y | 3×3 |
| Laplacian Filter | Finds all edges using second derivative | 3×3 |

## Parallelization Summary

| Version | Approach |
|---|---|
| Serial | Single-threaded CPU loops (reference) |
| OpenMP | Row/tile parallel loops on CPU |
| CUDA | One GPU thread per pixel; host↔device copies |
| Hybrid | OpenMP for host prep (pinned memory copy); CUDA for compute |

Correctness: compare CUDA/hybrid outputs with serial (same kernels and clamp borders).

---

## Troubleshooting (WSL)

### `CUDA driver version is insufficient for CUDA runtime version`

Your program **compiled OK** but the GPU cannot run it (table shows **FAIL**, images **[MISSING]**).

| What | Typical on MX350 + old driver |
|------|--------------------------------|
| Driver max CUDA (`nvidia-smi`) | **11.7** |
| Installed toolkit (`nvcc`) | **12.x / 13.x** |

**Fix on WSL (matches driver without Windows driver update):**

```bash
bash setup_cuda11_wsl.sh    # once, needs sudo password
bash compile_run.sh
```

**Or** update the **Windows** NVIDIA driver, reboot, then `bash compile_run.sh`.

### Run the script with bash

```bash
bash compile_run.sh
```

(not `dash compile_run.sh` — use bash for best compatibility)
