

echo "=========================================="
echo "  EC7207 HPC Project – Group 03"
echo "  Serial + OpenMP + CUDA + Hybrid"
echo "=========================================="

CUDA_WARN=0

# ── Auto-detect GPU compute capability from nvidia-smi ──────────────────────
detect_sm_arch() {
    local cap
    # nvidia-smi --query-gpu gives "6.1", "7.5", "8.6" etc.
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
          | head -1 | tr -d ' ')
    if [ -n "$cap" ]; then
        # "6.1" → "sm_61"
        echo "sm_$(echo "$cap" | tr -d '.')"
    else
        echo "sm_52"   # safe Maxwell fallback if nvidia-smi unavailable
    fi
}

setup_cuda_path() {
    local drv_cuda drv_maj

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        return
    fi

    drv_cuda=$(nvidia-smi 2>/dev/null \
               | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9]\).*/\1/p' \
               | head -1)
    drv_maj=${drv_cuda%%.*}

    # ── Try matching CUDA toolkit to driver ─────────────────────────────────
    # Priority: cuda-11.8 → cuda-12.x → cuda (symlink) → system nvcc
    for cuda_try in /usr/local/cuda-11.8 /usr/local/cuda-12.* /usr/local/cuda; do
        # Expand globs (cuda-12.*); skip if nothing matched
        for cuda_dir in $cuda_try; do
            [ -x "$cuda_dir/bin/nvcc" ] || continue
            local tkt tkt_maj
            tkt=$("$cuda_dir/bin/nvcc" --version 2>/dev/null \
                  | sed -n 's/.*release \([0-9][0-9]*\.[0-9]\).*/\1/p' \
                  | head -1)
            tkt_maj=${tkt%%.*}
            if [ -n "$drv_maj" ] && [ -n "$tkt_maj" ] \
               && [ "$tkt_maj" -le "$drv_maj" ] 2>/dev/null; then
                export PATH="$cuda_dir/bin:$PATH"
                export LD_LIBRARY_PATH="$cuda_dir/lib64:${LD_LIBRARY_PATH:-}"
                echo "Using CUDA $tkt toolkit (driver max: $drv_cuda)"
                return
            fi
        done
    done

    # ── No compatible toolkit found – fall through to system nvcc ───────────
    if [ -d /usr/local/cuda/bin ]; then
        export PATH="/usr/local/cuda/bin:$PATH"
        export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
    fi

    if command -v nvcc >/dev/null 2>&1; then
        local tkt tkt_maj
        tkt=$(nvcc --version 2>/dev/null \
              | sed -n 's/.*release \([0-9][0-9]*\.[0-9]\).*/\1/p' \
              | head -1)
        tkt_maj=${tkt%%.*}
        if [ -n "$drv_maj" ] && [ -n "$tkt_maj" ] \
           && [ "$tkt_maj" -gt "$drv_maj" ] 2>/dev/null; then
            CUDA_WARN=1
            echo ""
            echo "╔══════════════════════════════════════════════════════════════╗"
            echo "║  CUDA VERSION MISMATCH – cannot build CUDA / Hybrid          ║"
            echo "║  Installed nvcc:  CUDA $tkt                                  ║"
            echo "║  Driver max CUDA: $drv_cuda                                  ║"
            echo "║                                                              ║"
            echo "║  FIX (run once in WSL, needs sudo):                         ║"
            echo "║    bash setup_cuda11_wsl.sh                                  ║"
            echo "║  Then re-run:  bash compile_run.sh                           ║"
            echo "╚══════════════════════════════════════════════════════════════╝"
            echo ""
        fi
    fi
}

setup_cuda_path

# Also search Windows-side CUDA installs (for native WSL use)
if ! command -v nvcc >/dev/null 2>&1; then
    for cuda_bin in "/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA"/*/bin \
                    "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA"/*/bin; do
        if [ -x "$cuda_bin/nvcc" ] 2>/dev/null; then
            export PATH="$cuda_bin:$PATH"
            echo "Found nvcc: $cuda_bin"
            break
        fi
    done
fi

# ── Auto-detect GPU arch; fall back to sm_52 if CUDA_WARN ───────────────────
SM_ARCH=$(detect_sm_arch)
echo "Target GPU architecture: $SM_ARCH"

# ── Pick a CUDA-compatible host compiler ────────────────────────────────────
# nvcc 11.x supports GCC ≤ 11; nvcc 12.x supports GCC ≤ 12.
# Ubuntu 24.04 ships GCC 13 by default, so we look for gcc-11 first.
pick_ccbin() {
    local nvcc_ver gcc_max ccbin
    nvcc_ver=$(nvcc --version 2>/dev/null \
               | sed -n 's/.*release \([0-9][0-9]*\).*/\1/p' | head -1)
    case "$nvcc_ver" in
        11) gcc_max=11 ;;
        12) gcc_max=12 ;;
        *)  gcc_max=13 ;;
    esac
    # Current GCC major version
    local gcc_cur
    gcc_cur=$(gcc -dumpversion 2>/dev/null | cut -d. -f1)
    if [ -n "$gcc_cur" ] && [ "$gcc_cur" -le "$gcc_max" ] 2>/dev/null; then
        echo ""   # default gcc is fine, no -ccbin needed
        return
    fi
    # Try gcc-<max> down to gcc-9
    for v in $gcc_max 11 10 9; do
        if command -v "gcc-$v" >/dev/null 2>&1; then
            echo "-ccbin g++-$v"
            return
        fi
    done
    # Last resort: bypass the version check (may still work)
    echo "-allow-unsupported-compiler"
}

CCBIN=$(pick_ccbin)
[ -n "$CCBIN" ] && echo "CUDA host compiler override: $CCBIN"

NVCC_FLAGS="-std=c++14 -arch=${SM_ARCH} ${CCBIN} -diag-suppress 550"
NVCC_OMP_FLAGS="-std=c++14 -arch=${SM_ARCH} ${CCBIN} -Xcompiler -fopenmp -diag-suppress 550"

# Run program, print log, set LAST_RESULT (time, FAIL, or N/A)
LAST_RESULT=""
run_filter() {
    local bin=$1
    if [ ! -x "$bin" ]; then
        LAST_RESULT="N/A"
        echo "  $(basename "$bin"): skipped (not built)"
        return 1
    fi
    local log t
    log=$("$bin" 2>&1) || true
    echo "$log"
    if echo "$log" | grep -qi "CUDA error"; then
        echo "  >>> WARNING: $(basename "$bin") failed — run: bash setup_cuda11_wsl.sh"
        CUDA_WARN=1
        LAST_RESULT="FAIL"
        return 1
    fi
    t=$(echo "$log" | grep "time:" | grep -oE '[0-9]+\.[0-9]+' | tail -1)
    if [ -n "$t" ]; then
        LAST_RESULT="$t"
        return 0
    fi
    echo "  >>> WARNING: $(basename "$bin") did not report a time."
    LAST_RESULT="FAIL"
    return 1
}

print_output_file() {
    if [ -f "$1" ]; then
        echo "  [OK]      $1"
    else
        echo "  [MISSING] $1"
    fi
}

# ---- SERIAL ----
echo ""
echo ">>> Compiling SERIAL versions..."
cd serial_version || exit 1
mkdir -p output/grayscale output/gaussian output/sobel output/laplacian
gcc gray_scale_filter.c -o gray_serial -lm
gcc gaussian_blur.c -o gaussian_serial -lm
gcc sobel_filter.c -o sobel_serial -lm
gcc laplacian_filter.c -o laplacian_serial -lm
echo "Serial compile done."
echo ""
echo ">>> Running SERIAL versions..."
run_filter ./gray_serial;   S_GRAY=$LAST_RESULT
run_filter ./gaussian_serial; S_GAUSS=$LAST_RESULT
run_filter ./sobel_serial;  S_SOBEL=$LAST_RESULT
run_filter ./laplacian_serial; S_LAPL=$LAST_RESULT
cd ..

# ---- OPENMP ----
echo ""
echo ">>> Compiling OPENMP versions..."
cd openmp_version || exit 1
mkdir -p output/grayscale output/gaussian output/sobel output/laplacian
gcc -fopenmp gray_scale_filter.c -o gray_omp -lm
gcc -fopenmp gaussian_blur.c -o gaussian_omp -lm
gcc -fopenmp sobel_filter.c -o sobel_omp -lm
gcc -fopenmp laplacian_filter.c -o laplacian_omp -lm
echo "OpenMP compile done."
echo ""
echo ">>> Running OPENMP versions..."
run_filter ./gray_omp;      P_GRAY=$LAST_RESULT
run_filter ./gaussian_omp;  P_GAUSS=$LAST_RESULT
run_filter ./sobel_omp;     P_SOBEL=$LAST_RESULT
run_filter ./laplacian_omp; P_LAPL=$LAST_RESULT
cd ..

# ---- CUDA ----
echo ""
echo ">>> Compiling CUDA versions..."
cd cuda_version || exit 1
mkdir -p output/grayscale output/gaussian output/sobel output/laplacian
if [ "$CUDA_WARN" -eq 1 ]; then
    echo "  SKIPPED – CUDA toolkit/driver mismatch (run: bash setup_cuda11_wsl.sh)"
    C_GRAY="N/A"; C_GAUSS="N/A"; C_SOBEL="N/A"; C_LAPL="N/A"
elif ! command -v nvcc >/dev/null 2>&1; then
    echo "  SKIPPED – nvcc not found (run: bash setup_cuda11_wsl.sh)"
    C_GRAY="N/A"; C_GAUSS="N/A"; C_SOBEL="N/A"; C_LAPL="N/A"
else
    CUDA_COMPILE_OK=1
    nvcc $NVCC_FLAGS -I.. gray_cuda.cu      -o gray_cuda      -lm || CUDA_COMPILE_OK=0
    nvcc $NVCC_FLAGS -I.. gaussian_cuda.cu  -o gaussian_cuda  -lm || CUDA_COMPILE_OK=0
    nvcc $NVCC_FLAGS -I.. sobel_cuda.cu     -o sobel_cuda     -lm || CUDA_COMPILE_OK=0
    nvcc $NVCC_FLAGS -I.. laplacian_cuda.cu -o laplacian_cuda -lm || CUDA_COMPILE_OK=0
    if [ "$CUDA_COMPILE_OK" -eq 1 ]; then
        echo "CUDA compile done."
        echo ""
        echo ">>> Running CUDA versions..."
        run_filter ./gray_cuda;      C_GRAY=$LAST_RESULT
        run_filter ./gaussian_cuda;  C_GAUSS=$LAST_RESULT
        run_filter ./sobel_cuda;     C_SOBEL=$LAST_RESULT
        run_filter ./laplacian_cuda; C_LAPL=$LAST_RESULT
    else
        echo "  CUDA compile FAILED – check errors above."
        CUDA_WARN=1
        C_GRAY="FAIL"; C_GAUSS="FAIL"; C_SOBEL="FAIL"; C_LAPL="FAIL"
    fi
fi
cd ..

# ---- HYBRID ----
echo ""
echo ">>> Compiling HYBRID versions..."
cd hybrid_version || exit 1
mkdir -p output/grayscale output/gaussian output/sobel output/laplacian
if [ "$CUDA_WARN" -eq 1 ]; then
    echo "  SKIPPED – CUDA toolkit/driver mismatch (run: bash setup_cuda11_wsl.sh)"
    H_GRAY="N/A"; H_GAUSS="N/A"; H_SOBEL="N/A"; H_LAPL="N/A"
elif ! command -v nvcc >/dev/null 2>&1; then
    echo "  SKIPPED – nvcc not found (run: bash setup_cuda11_wsl.sh)"
    H_GRAY="N/A"; H_GAUSS="N/A"; H_SOBEL="N/A"; H_LAPL="N/A"
else
    HYBRID_COMPILE_OK=1
    nvcc $NVCC_OMP_FLAGS -I.. gray_hybrid.cu      -o gray_hybrid      -lm || HYBRID_COMPILE_OK=0
    nvcc $NVCC_OMP_FLAGS -I.. gaussian_hybrid.cu  -o gaussian_hybrid  -lm || HYBRID_COMPILE_OK=0
    nvcc $NVCC_OMP_FLAGS -I.. sobel_hybrid.cu     -o sobel_hybrid     -lm || HYBRID_COMPILE_OK=0
    nvcc $NVCC_OMP_FLAGS -I.. laplacian_hybrid.cu -o laplacian_hybrid -lm || HYBRID_COMPILE_OK=0
    if [ "$HYBRID_COMPILE_OK" -eq 1 ]; then
        echo "HYBRID compile done."
        echo ""
        echo ">>> Running HYBRID versions..."
        run_filter ./gray_hybrid;      H_GRAY=$LAST_RESULT
        run_filter ./gaussian_hybrid;  H_GAUSS=$LAST_RESULT
        run_filter ./sobel_hybrid;     H_SOBEL=$LAST_RESULT
        run_filter ./laplacian_hybrid; H_LAPL=$LAST_RESULT
    else
        echo "  HYBRID compile FAILED – check errors above."
        H_GRAY="FAIL"; H_GAUSS="FAIL"; H_SOBEL="FAIL"; H_LAPL="FAIL"
    fi
fi
cd ..

# ---- TABLE ----
echo ""
echo "=========================================="
echo "  Runtime summary (seconds)"
echo "=========================================="
echo ""
printf "┌─────────────────────┬──────────┬──────────┬──────────┬──────────┐\n"
printf "│ %-19s │ %-8s │ %-8s │ %-8s │ %-8s │\n" "Filter" "Serial" "OpenMP" "CUDA" "Hybrid"
printf "├─────────────────────┼──────────┼──────────┼──────────┼──────────┤\n"
printf "│ %-19s │ %-8s │ %-8s │ %-8s │ %-8s │\n" "Grayscale"     "$S_GRAY"  "$P_GRAY"  "$C_GRAY"  "$H_GRAY"
printf "│ %-19s │ %-8s │ %-8s │ %-8s │ %-8s │\n" "Gaussian Blur" "$S_GAUSS" "$P_GAUSS" "$C_GAUSS" "$H_GAUSS"
printf "│ %-19s │ %-8s │ %-8s │ %-8s │ %-8s │\n" "Sobel Edge Det." "$S_SOBEL" "$P_SOBEL" "$C_SOBEL" "$H_SOBEL"
printf "│ %-19s │ %-8s │ %-8s │ %-8s │ %-8s │\n" "Laplacian"     "$S_LAPL"  "$P_LAPL"  "$C_LAPL"  "$H_LAPL"
printf "└─────────────────────┴──────────┴──────────┴──────────┴──────────┘\n"

echo ""
echo "=========================================="
echo "  Output images"
echo "=========================================="
echo "Serial:"
print_output_file serial_version/output/grayscale/gray_serial.jpg
print_output_file serial_version/output/gaussian/gaussian_serial.jpg
print_output_file serial_version/output/sobel/sobel_serial.jpg
print_output_file serial_version/output/laplacian/laplacian_serial.jpg
echo "OpenMP:"
print_output_file openmp_version/output/grayscale/gray_openmp.jpg
print_output_file openmp_version/output/gaussian/gaussian_openmp.jpg
print_output_file openmp_version/output/sobel/sobel_openmp.jpg
print_output_file openmp_version/output/laplacian/laplacian_openmp.jpg
echo "CUDA:"
print_output_file cuda_version/output/grayscale/gray_cuda.jpg
print_output_file cuda_version/output/gaussian/gaussian_cuda.jpg
print_output_file cuda_version/output/sobel/sobel_cuda.jpg
print_output_file cuda_version/output/laplacian/laplacian_cuda.jpg
echo "Hybrid:"
print_output_file hybrid_version/output/grayscale/gray_hybrid.jpg
print_output_file hybrid_version/output/gaussian/gaussian_hybrid.jpg
print_output_file hybrid_version/output/sobel/sobel_hybrid.jpg
print_output_file hybrid_version/output/laplacian/laplacian_hybrid.jpg

if [ "$CUDA_WARN" -eq 1 ]; then
    echo ""
    echo "=========================================="
    echo "  CUDA / Hybrid need a fix"
    echo "=========================================="
    echo "  Option A (recommended on your laptop):"
    echo "    bash setup_cuda11_wsl.sh"
    echo "    bash compile_run.sh"
    echo ""
    echo "  Option B: Update Windows NVIDIA driver, reboot, then:"
    echo "    bash compile_run.sh"
    echo ""
fi
