#!/usr/bin/env bash
# 在 Vast.ai 仓库根目录复用上轮的环境和 CMake 构建，先加锁再快进，不覆盖本地改动。
set -euo pipefail
cd "${WEAVEINFER_ROOT:-$(git rev-parse --show-toplevel)}"
revision=$(git rev-parse --verify "${1:?需要目标提交}^{commit}")
R="$PWD/test/distributed/results"
mkdir -p "$R"
exec 9>>"$R/kv_v100.lock"
flock -n 9 || { echo "已有 KV 任务"; exit 1; }
stage=kv_cancel_fix
if [[ ${2:-} == --batch || ${2:-} == --pages ]]; then
    stage=kv_batch1
    if [[ $2 == --pages ]]; then stage=kv_pages; fi
    previous=$(python3 -B - "$R" <<'PY'
from pathlib import Path
import json, sys
for d in sorted(Path(sys.argv[1]).glob("*_kv_cancel_fix_????????"), reverse=True):
    try:
        r = json.loads((d / "summary.json").read_text())
        if ((d / "exit_code").read_text().strip() == "0" and (d / "env.sh").is_file()
                and r["complete"] and r["status"] == "PASS" and len(r["cases"]) == 10
                and all(x["status"] == "PASS" and x["workers_reaped"] for x in r["cases"])):
            print(d)
            break
    except (OSError, ValueError, KeyError, TypeError):
        continue
else:
    sys.exit("缺少已完成的双卡取消复验环境")
PY
)
else
    previous=$(realpath "${2:?需要已通过的 KV-20H5 目录、--batch 或 --pages}")
fi
[[ $(cat "$previous/exit_code") == 0 && -s "$previous/env.sh" && -s "$previous/summary.json" ]] ||
    { echo "缺少成功的取消对照环境"; exit 1; }

D="$R/$(date -u +%Y%m%dT%H%M%SZ)_${stage}_$(openssl rand -hex 4)"
mkdir "$D"
git show "$revision:test/distributed/start_hicache_cancel.sh" >"$D/launcher.sh"
# 旧环境的静态检查固定在旧提交。改为检查当前工作树，更新后再独立核对目标提交。
sed -E -e "s|$previous|$D|g" \
    -e 's/^(git diff --exit-code --stat) [0-9a-f]{7,40} -- /\1 HEAD -- /' \
    "$previous/env.sh" >"$D/env.sh"
bash -n "$D/env.sh"
{
    printf 'set -eo pipefail\ncd %q\nexport D=%q\n' "$PWD" "$D"
    echo "trap 'echo \$? >\"\$D/exit_code\"' EXIT"
    printf 'source %q\nexport D=%q REV=%q PRIOR=%q\n' "$D/env.sh" "$D" "$revision" "$previous"
    printf 'export STAGE=%q\n' "$stage"
    cat <<'SH'
set -euo pipefail
trap 'echo $? >"$D/exit_code"' EXIT
export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN
cards=2
if [[ $STAGE == kv_batch1 ]]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    cards=4
elif [[ $STAGE == kv_pages ]]; then
    export CUDA_VISIBLE_DEVICES=0
    cards=1
fi
export PYTHONPATH="$PWD/test/distributed:$PWD/tools:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
unset KV_DP_REV
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,memory.free \
    --format=csv,noheader,nounits | tee "$D/gpus.csv"
awk -F, -v cards="$cards" 'NF!=4 || $2!~/V100/ || $3+0>512 || $4+0<16000 {bad=1}
         END{exit (NR!=cards || bad)}' "$D/gpus.csv" || { echo "需要 $cards 张空闲 V100"; exit 1; }
python3 -B - "$PRIOR" "$D" "$STAGE" <<'PY'
import json, sys
from pathlib import Path
prior, output = map(Path, sys.argv[1:3])
r = json.loads((prior / "summary.json").read_text())
if not r["complete"] or r["status"] != "PASS" or len(r["cases"]) != (8 if sys.argv[3] == "kv_cancel_fix" else 10):
    sys.exit("上轮报告不完整")
model, lib = Path(r["cases"][0]["model"]), Path(r["metadata"]["nccl"])
if not (model / "config.json").is_file() or not lib.is_file():
    sys.exit("上轮模型或 NCCL 库不存在")
(output / "model").write_text(str(model.resolve()))
(output / "nccl").write_text(str(lib.resolve()))
PY

[[ $(git branch --show-current) == sk ]] || { echo "需要在 sk 分支执行"; exit 1; }
git merge-base --is-ancestor HEAD "$REV" || { echo "本地分支不能快进到目标提交"; exit 1; }
git diff --exit-code --stat HEAD -- src include tools test/distributed CMakeLists.txt
git diff --exit-code --stat HEAD "$REV" -- third_party
git merge --ff-only "$REV"
[[ $(git rev-parse HEAD) == "$REV" ]]
git diff --exit-code --stat "$REV" -- src include tools test/distributed CMakeLists.txt
echo "推理和复验提交 $REV"

B=$(realpath "$B")
grep -q 'sm_70' "$B/CMakeFiles/weaveinfer_tp_layer.dir/flags.make" ||
    { echo "缺少 V100 sm_70 构建配置"; exit 1; }
extra=()
if [[ $STAGE == kv_pages ]]; then
    echo "GPU 0 仅补测第一批的 12 项 GPU 页用例"
    runner=test/distributed/run_hicache_batch.py
    extra=(--pages-only)
elif [[ $STAGE == kv_batch1 ]]; then
    echo "复用环境 $PRIOR，更新测试目标"
    # CMake 重新配置 PD 模块时需要能导入原构建使用的 pybind11。
    binding=$(python3 -B - "$B/CMakeFiles/weaveinfer_pd_core.dir/flags.make" <<'PY'
import shlex, sys
from pathlib import Path
flags = Path(sys.argv[1])
if flags.is_file():
    for arg in shlex.split(flags.read_text(), comments=True):
        path = Path(arg.removeprefix("-I"))
        if (path.is_absolute() and path.name == "include" and path.parent.name == "pybind11"
                and (path.parent / "__init__.py").is_file()):
            print(path.parent.parent)
            break
PY
)
    if [[ -n $binding ]]; then export PYTHONPATH="$binding:$PYTHONPATH"; fi
    cmake -S "$PWD" -B "$B"
    runner=test/distributed/run_hicache_batch.py
else
    echo "增量编译正式协调器和 worker"
    cmake --build "$B" -j4 --target weaveinfer_tp_worker weaveinfer_tp_generate
    runner=test/distributed/run_hicache_cancel.py
fi
python3 -u -B "$runner" --build "$B" --output "$D" \
    --model "$(cat "$D/model")" --nccl "$(cat "$D/nccl")" "${extra[@]}"
python3 -B - "$D" "$STAGE" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
r = json.loads((d / "summary.json").read_text())
batch = sys.argv[2] != "kv_cancel_fix"
expected = {"kv_cancel_fix": 10, "kv_batch1": 50, "kv_pages": 12}[sys.argv[2]]
if sys.argv[2] == "kv_pages" and not (
        len({x["case"] for x in r["cases"]}) == expected
        and all(x["group"] == "pages" and x["verified_bytes"] > 0 and x["failed_elements"] == 0
                for x in r["cases"])):
    sys.exit("GPU 页补测内容不完整")
if not (r["complete"] and r["status"] == "PASS" and len(r["cases"]) == r["expected_case_count"] == expected
        and all(x["status"] == "PASS" and ((batch and x["group"] != "model") or x["workers_reaped"])
                for x in r["cases"])
        and all((d / f"summary.{ext}").stat().st_size for ext in ("csv", "md", "xlsx"))):
    sys.exit("报告不完整或有失败用例")
PY
SH
} >"$D/command.sh"
bash -n "$D/command.sh"
touch "$D/stdout.log" "$D/stderr.log"
nohup setsid -w bash "$D/command.sh" </dev/null >"$D/stdout.log" 2>"$D/stderr.log" &
pid=$!
echo "$pid" >"$D/pid"
exec 9>&-
echo "PID=$pid $D"
tail --pid="$pid" -s 0.5 -n +1 -qF "$D/stdout.log" "$D/stderr.log" || true
rc=0
wait "$pid" || rc=$?
if ((rc)); then
    grep -ihm 6 -E 'error:|undefined reference|No rule to make|cannot find|Killed' \
        "$D/stderr.log" "$D/stdout.log" || true
fi
echo "总退出码 $rc"
[[ -s "$D/exit_code" ]] || { echo "$rc" >"$D/exit_code"; exit 1; }
[[ $(cat "$D/exit_code") == "$rc" ]] || exit 1
exit "$rc"
