#!/usr/bin/env bash
# 在仓库根目录运行。仅从指定提交取测试和 NCCL 校验器，推理工作树及已有二进制保持不变。
set -euo pipefail
cd "${WEAVEINFER_ROOT:-$(git rev-parse --show-toplevel)}"
revision=$(git rev-parse --verify "${1:?需要测试提交}^{commit}")
env_script=${2:?需要已通过的 TP 续跑环境脚本，或使用 - 继承当前环境}
lib=$(realpath "${3:?需要已验证的 NCCL 2.29.7 cu12 动态库}")
model=$(realpath "${4:-/home/models/Qwen3-1.7B}")
[[ -s "$model/config.json" && -s "$lib" ]] || { echo "模型或动态库不存在"; exit 1; }
if [[ $env_script != - ]]; then
    env_script=$(realpath "$env_script")
    previous=$(dirname "$env_script")
    [[ -s "$env_script" && $(cat "$previous/exit_code") == 0 ]] || { echo "TP 续跑未通过"; exit 1; }
else
    : "${B:?需要指定已有构建目录}" "${CUDA_HOME:?需要 CUDA 目录}"
fi

R="$PWD/test/distributed/results"
mkdir -p "$R"
exec 9>>"$R/kv_v100.lock"
flock -n 9 || { echo "已有 KV 任务"; exit 1; }
export D="$R/$(date -u +%Y%m%dT%H%M%SZ)_kv_dp_$(python3 -B -c 'import secrets; print(secrets.token_hex(4))')"
mkdir "$D"
for file in test/distributed/{start_hicache_dp.sh,run_hicache_dp.py} tools/weaveinfer/v100_nccl.py; do
    git show "$revision:$file" >"$D/${file##*/}"
done

# 仅复用可信的第十五轮环境初始化段，不执行原循环，不写回旧目录。
if [[ $env_script != - ]]; then
    python3 -B - "$env_script" "$D" <<'PY'
import re
import sys
from pathlib import Path

old, out = map(Path, sys.argv[1:])
source = old.read_text()
loop = re.search(r"^[ \t]*for[ \t]+pair[ \t]+in\s", source, re.M)
if not loop:
    sys.exit("请传入第十五轮 kv_tp_resume 的 command.sh，或在已配置环境传 -")
(out / "env.sh").write_text(source[:loop.start()].replace(str(old.parent), str(out)))
PY
    bash -n "$D/env.sh"
else
    printf 'export B=%q CUDA_HOME=%q\n' "$B" "$CUDA_HOME" >"$D/env.sh"
fi
{
    printf 'set -eo pipefail\ncd %q\nexport D=%q\n' "$PWD" "$D"
    echo "trap 'echo \$? >\"\$D/exit_code\"' EXIT"
    printf 'source %q\n' "$D/env.sh"
    printf 'export D=%q KV_DP_REV=%q KV_DP_LIB=%q KV_DP_MODEL=%q\n' "$D" "$revision" "$lib" "$model"
    cat <<'SH'
set -eo pipefail
trap 'echo $? >"$D/exit_code"' EXIT
export CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_DEBUG=WARN
export PYTHONPATH="$PWD/test/distributed:$PWD/tools:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader,nounits | tee "$D/gpus.csv"
awk -F, 'NF != 4 || $2 !~ /V100/ || $3+0 > 512 || $4+0 < 16000 {bad=1}
         END {exit (NR != 4 || bad)}' "$D/gpus.csv" || { echo "需要四张空闲 V100"; exit 1; }
python3 -u -B "$D/run_hicache_dp.py" --build "$B" --model "$KV_DP_MODEL" --output "$D"
python3 -B - "$D" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
r = json.loads((out / "summary.json").read_text())
if not (r["complete"] and r["status"] == "PASS" and len(r["cases"]) == r["expected_case_count"]
        and all(c["status"] == "PASS" for c in r["cases"])
        and all((out / f"summary.{suffix}").stat().st_size for suffix in ("md", "csv", "xlsx"))):
    sys.exit("专项报告不完整或存在失败")
PY
SH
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
echo "总退出码 $rc"
if [[ ! -s "$D/exit_code" ]]; then
    echo "${rc}" >"$D/exit_code"
    echo "任务异常结束，请核对日志"
    exit 1
fi
[[ $(cat "$D/exit_code") == "$rc" ]] || { echo "退出记录不一致"; exit 1; }
exit "$rc"
