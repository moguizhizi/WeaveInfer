#!/usr/bin/env bash
# 在仓库根目录启动。只复用已通过的 H2D 环境，不执行旧压测或切换工作树。
set -euo pipefail
cd "${WEAVEINFER_ROOT:-$(git rev-parse --show-toplevel)}"
revision=$(git rev-parse --verify "${1:?missing test revision}^{commit}")
old=${2:?missing previous environment script}
model=${3:?missing model path}
minutes=${4:-30}
[[ "$minutes" =~ ^[1-9][0-9]*$ ]] || { echo "时长须为正整数分钟"; exit 1; }
[[ -f "$model/config.json" ]] || { echo "找不到模型 $model"; exit 1; }
[[ -f "$old" && "$(cat "$(dirname "$old")/exit_code")" == 0 ]] || { echo "上次环境未通过"; exit 1; }
marker='^python3 -u -B - "\$B" "\$D" '
[[ $(grep -c "$marker" "$old") == 1 ]] || { echo "上次环境入口不匹配"; exit 1; }

R="$PWD/test/distributed/results"
mkdir -p "$R"
exec 9>>"$R/kv_v100.lock"
flock -n 9 || { echo "已有 KV 任务"; exit 1; }
export D="$R/$(date -u +%Y%m%dT%H%M%SZ)_kv_soak_$(python3 -B -c 'import secrets; print(secrets.token_hex(4))')"
mkdir "$D"
for file in hicache_soak_probe.h run_hicache_soak.py start_hicache_soak.sh; do
    git show "$revision:test/distributed/$file" >"$D/$file"
done
git show "$revision:tools/weaveinfer/v100_nccl.py" >"$D/v100_nccl.py"
{
    printf 'set -eo pipefail\ncd %q\nexport D=%q KV_SOAK_REV=%q\n' "$PWD" "$D" "$revision"
    echo "trap 'echo \$? >\"\$D/exit_code\"' EXIT"
    sed "/$marker/,\$d" "$old"
    cat <<'SH'

set -eo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH="$PWD/test/distributed:$PWD/tools:${PYTHONPATH:-}"
df -h "$D"
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader,nounits | tee "$D/gpus.csv"
awk -F, 'NR > 4 || $2 !~ /V100/ || $3+0 > 512 || $4+0 < 16000 {bad=1}
         END {exit (NR!=4 || bad)}' "$D/gpus.csv" || { echo "需要四张空闲 V100"; exit 1; }
SH
    printf 'python3 -u -B "$D/run_hicache_soak.py" --build "$B" --model %q --minutes %q --output "$D"\n' "$model" "$minutes"
} >"$D/command.sh"
bash -n "$D/command.sh"
nohup setsid -w bash "$D/command.sh" </dev/null >"$D/stdout.log" 2>"$D/stderr.log" &
pid=$!
echo "$pid" >"$D/pid"
exec 9>&-
echo "PID=$pid $D"
tail --pid="$pid" -n +1 -qF "$D/stdout.log" "$D/stderr.log"
rc=0
wait "$pid" || rc=$?
if [[ ! -s "$D/exit_code" ]]; then
    echo "$rc" >"$D/exit_code"
    echo "未记录正常退出，检查日志"
    exit 1
fi
echo "总退出码 $rc"
[[ $(cat "$D/exit_code") == "$rc" ]] || exit 1
exit "$rc"
