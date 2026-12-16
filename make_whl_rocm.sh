#!/usr/bin/env bash
set -eo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "$VIRTUAL_ENV" ]]; then
    if [[ -f "$HOME/weaveinfer/bin/activate" ]]; then
        source "$HOME/weaveinfer/bin/activate"
    else
        # 兼容旧版 ROCm 构建镜像中的虚拟环境。
        source "$HOME/ftllm/bin/activate"
    fi
fi
python3 -m pip install setuptools wheel -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

build_dir="$root/build-weaveinfer-rocm"
cmake -S "$root" -B "$build_dir/cpu" -DMAKE_WHL_X86=ON -DUSE_ROCM=OFF -DUSE_NUMAS=ON
cmake --build "$build_dir/cpu" --target weaveinfer_tools --parallel "$(nproc)"

cmake -S "$root" -B "$build_dir" -DMAKE_WHL_X86=ON -DUSE_ROCM=ON -DUSE_NUMAS=ON \
    -DROCM_ARCH="gfx906;gfx908;gfx90a;gfx942;gfx1030;gfx1100;gfx1101"
cmake --build "$build_dir" --target weaveinfer_tools --parallel "$(nproc)"

cd "$build_dir/tools"
cp "$build_dir/cpu/tools/weaveinfer/libweaveinfer_tools.so" weaveinfer/libweaveinfer_tools-cpu.so
ldd weaveinfer/libweaveinfer_tools.so | awk '/libnuma.* => \// {print $3}' | xargs -r -I {} cp -L {} weaveinfer/
python3 setup_rocm.py sdist build
python3 setup_rocm.py bdist_wheel --plat-name "manylinux2014_$(uname -m)"
