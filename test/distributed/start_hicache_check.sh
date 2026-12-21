#!/usr/bin/env bash
# 每次启动一个独立测试入口。仅使用已有产物，后台任务自行保存最终退出码。
set -euo pipefail
root="${WEAVEINFER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$root"
suite="${1:-config}"
case "$suite" in
    config|store|roundtrip|io|wp|wp_high|ep|stress|e2e) driver="$suite" ;;
    native) driver=config ;;
    *) echo "usage: $0 {config|native|store|roundtrip|io|wp|wp_high|ep|stress|e2e} [options]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
for argument in "$@"; do
    case "$argument" in
        --output|--output=*) echo "the launcher supplies --output" >&2; exit 2 ;;
    esac
done
if [[ "$suite" == native || "$suite" == store ]]; then
    if [[ "${1:-}" != --native-check || ! -x "${2:-}" || ! -f "${2:-}" ]]; then
        echo "expected --native-check followed by an executable path" >&2
        exit 2
    fi
fi
out="$root/test/distributed/results/$(date -u +%Y%m%dT%H%M%SZ)_hicache_${suite}_$(python3 -B -c 'import secrets;print(secrets.token_hex(4))')"
mkdir -p "$root/test/distributed/results"
mkdir "$out"
command=(python3 -B "$root/test/distributed/run_hicache_${driver}.py" "$@" --output "$out")
printf '%q ' "${command[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
nohup bash -c '
    out="$1"
    shift
    "$@"
    status=$?
    printf "%s\n" "$status" > "$out/exit_code.tmp"
    mv "$out/exit_code.tmp" "$out/exit_code"
    exit "$status"
' bash "$out" "${command[@]}" </dev/null >"$out/stdout.log" 2>"$out/stderr.log" &
pid=$!
printf '%s\n' "$pid" > "$out/pid"
printf '%s\n' "$out"
if [[ "${WEAVEINFER_WAIT_FOR_CHECK:-0}" == 1 ]]; then wait "$pid"; fi
