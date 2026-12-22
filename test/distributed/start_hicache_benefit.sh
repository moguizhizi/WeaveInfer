#!/usr/bin/env bash
# 在仓库根目录启动。参数依次为专项测试提交、已通过的 H2D 测试环境脚本、模型目录。
# 只取脚本中进入 Python 压测之前的环境准备部分，沿用本机的 CUDA、NCCL 和分词器。
set -euo pipefail
cd "${WEAVEINFER_ROOT:-$(git rev-parse --show-toplevel)}"
revision=$(git rev-parse --verify "${1:?missing test revision}^{commit}")
old=${2:?missing previous environment script}
model=${3:?missing model path}
R="$PWD/test/distributed/results"
mkdir -p "$R"
exec 9>>"$R/kv_v100.lock"
flock -n 9 || { echo "已有 KV 任务"; exit 1; }
[[ -f "$model/config.json" ]] || { echo "找不到模型 $model"; exit 1; }
[[ -f "$old" && "$(cat "$(dirname "$old")/exit_code")" == 0 ]] || { echo "上次环境未通过"; exit 1; }
marker='^python3 -u -B - "\$B" "\$D" '
[[ $(grep -c "$marker" "$old") == 1 ]] || { echo "上次环境入口不匹配"; exit 1; }

export D="$R/$(date -u +%Y%m%dT%H%M%SZ)_kv_benefit_$(python3 -B -c 'import secrets; print(secrets.token_hex(4))')"
mkdir "$D"
for file in hicache_benefit.cpp run_hicache_benefit.py start_hicache_benefit.sh; do
    git show "$revision:test/distributed/$file" >"$D/$file"
done
{
    printf 'set -eo pipefail\ncd %q\nexport D=%q KV_BENEFIT_REV=%q\n' "$PWD" "$D" "$revision"
    echo "trap 'echo \$? >\"\$D/exit_code\"' EXIT"
    sed "/$marker/,\$d" "$old"
    printf '\nexport CUDA_VISIBLE_DEVICES=0\n'
    printf 'python3 -u -B "$D/run_hicache_benefit.py" --build "$B" --model %q --architecture 70 --output "$D"\n' "$model"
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
