#!/usr/bin/env bash
# 后台比对两套已构建的进程程序，保留完整命令、原始日志和最终退出码。
set -euo pipefail
root=${WEAVEINFER_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
cd "$root"
export PYTHONPATH="$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
dir="$PWD/test/distributed/results/$(date -u +%Y%m%dT%H%M%SZ)_qwen2_moe_compat_$(python3 -c 'import secrets; print(secrets.token_hex(4))')"
mkdir -p "$(dirname "$dir")"
mkdir "$dir"
cmd=(python3 "$PWD/test/distributed/run_qwen2_moe_compat.py" "$@" --output "$dir")
printf '%q ' "${cmd[@]}" >"$dir/command.txt"
printf '\n' >>"$dir/command.txt"
nohup setsid bash -c '
    dir=$1
    shift
    echo "$$" >"$dir/pid"
    "$@"
    code=$?
    printf "%d\n" "$code" >"$dir/exit_code"
    exit "$code"
' launcher "$dir" "${cmd[@]}" </dev/null >"$dir/stdout.log" 2>"$dir/stderr.log" &
pid=$!
# 确认 nohup 已接管子进程后再返回，避免调用端立即断开导致启动信号丢失。
until [[ -s "$dir/pid" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
        [[ -s "$dir/pid" ]] && break
        echo "启动失败，检查 $dir/stderr.log" >&2
        exit 1
    fi
    sleep 0.05
done
echo "$dir"
