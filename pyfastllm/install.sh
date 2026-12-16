#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p dist
wheel_dir="$(mktemp -d dist/weaveinfer-pybind.XXXXXXXX)"
python3 setup.py sdist bdist_wheel --dist-dir "$wheel_dir"
python3 -m pip install --force-reinstall "$wheel_dir"/weaveinfer_pybind-*.whl
