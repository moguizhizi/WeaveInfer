#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$root/build-weaveinfer"
cmake -S "$root" -B "$build_dir" "$@"
cmake --build "$build_dir" --parallel 16
python3 -m pip install "$build_dir/tools[all]"
