#!/usr/bin/env bash
# 仅调用已有构建产物，在独立目录中保存进程、命令、报告和最终退出状态。
set -euo pipefail
root=${WEAVEINFER_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
cd "$root"
name=qwen35_tp1
runner=run_qwen35_process.py
if [[ ${1:-} == --control-only ]]; then
    shift
    name=executor_contract
    runner=run_executor_contract.py
fi
dir="$PWD/test/distributed/results/$(date -u +%Y%m%dT%H%M%SZ)_${name}_$(python3 -c 'import secrets; print(secrets.token_hex(4))')"
mkdir -p "$(dirname "$dir")"
mkdir "$dir"
export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
cmd=(python3 "$PWD/test/distributed/$runner" "$@" --output "$dir")
printf '%q ' "${cmd[@]}" >"$dir/command.txt"
printf '\n' >>"$dir/command.txt"
nohup bash -c '
    dir=$1
    shift
    "$@"
    code=$?
    printf "%d\n" "$code" >"$dir/exit_code"
    exit "$code"
' launcher "$dir" "${cmd[@]}" </dev/null >"$dir/stdout.log" 2>"$dir/stderr.log" &
echo "$!" >"$dir/pid"
echo "$dir"
