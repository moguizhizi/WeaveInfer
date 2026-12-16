#!/usr/bin/env bash
set -eo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$root/build-weaveinfer-wheel"
export WEAVEINFER_NIGHTLY=0
for arg in "$@"; do
    if [[ "$arg" == --nightly ]]; then
        export WEAVEINFER_NIGHTLY=1
        build_dir="$root/build-weaveinfer-nightly"
    fi
done

pick_cxx_compiler() {
    if [ -n "${CXX:-}" ] && command -v "$CXX" >/dev/null 2>&1; then
        command -v "$CXX"
        return 0
    fi

    for compiler in /usr/bin/g++-11 /usr/bin/g++-10 g++ c++; do
        if command -v "$compiler" >/dev/null 2>&1; then
            command -v "$compiler"
            return 0
        fi
    done

    return 1
}

if ! CXX_COMPILER="$(pick_cxx_compiler)"; then
    echo "C++ compiler not found. Please install g++ or set CXX to a valid compiler path." >&2
    exit 1
fi
echo "Using C++ compiler: $CXX_COMPILER"

# CPU 和 CUDA 使用独立缓存，防止切换配置时复用错误的库。
cmake -S "$root" -B "$build_dir/cpu" -DMAKE_WHL_X86=ON -DUSE_CUDA=OFF -DUSE_NUMAS=ON \
    -DCMAKE_CXX_COMPILER="$CXX_COMPILER"
cmake --build "$build_dir/cpu" --target weaveinfer_tools --parallel 30

CUDA_ARCH_LIST="60-real;70-real;75-real;80-real;89-real;90-real;100-real;120"
if [ -x /usr/local/cuda/bin/nvcc ]; then
    CUDA_COMPILER=/usr/local/cuda/bin/nvcc
elif [ -x /usr/local/cuda-12.9/bin/nvcc ]; then
    CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc
elif [ -x /usr/local/cuda-12.1/bin/nvcc ]; then
    CUDA_COMPILER=/usr/local/cuda-12.1/bin/nvcc
else
    echo "nvcc not found in /usr/local/cuda*/bin"
    exit 1
fi

cmake -S "$root" -B "$build_dir" \
    -DMAKE_WHL_X86=ON \
    -DUSE_CUDA=ON \
    -DUSE_NUMAS=ON \
    -DCUDA_ARCH="${CUDA_ARCH_LIST}" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH_LIST}" \
    -DCMAKE_CXX_COMPILER="${CXX_COMPILER}" \
    -DCMAKE_CUDA_HOST_COMPILER="${CXX_COMPILER}" \
    -DCMAKE_CUDA_COMPILER="${CUDA_COMPILER}" \
    -DCMAKE_CUDA_FLAGS="--split-compile=16"
cmake --build "$build_dir" --target weaveinfer_tools --parallel 30

cd "$build_dir/tools"
cp "$build_dir/cpu/tools/weaveinfer/libweaveinfer_tools.so" weaveinfer/libweaveinfer_tools-cpu.so
ldd weaveinfer/libweaveinfer_tools.so | awk '/libnuma.* => \// {print $3}' | xargs -r -I {} cp -L {} weaveinfer/
python3 setup.py sdist build
python3 setup.py bdist_wheel --plat-name "manylinux2014_$(uname -m)"
