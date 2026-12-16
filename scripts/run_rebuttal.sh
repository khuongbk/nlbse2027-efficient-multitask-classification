#!/usr/bin/env bash
# Reviewer-requested runs (see scripts/generate_rebuttal.py and results/rebuttal_2026-12/README.md).
#   GPUS="0 1 2" bash scripts/run_rebuttal.sh
#   PYTHON=/path/to/python      interpreter with requirements.txt
#
# Default: only the five runner-up seeds (C2.4), reusing the five-seed sweep's teacher and OOF
# logits (teacher/unixcoder12_teacher.pt, cache/oof/fold0-3.npz). About 3.5 h on 3 V100.
#   ABLATIONS=1      also the four single-seed ablations (C1.1, C2.3)
#   ALLOW_RETRAIN=1  if the teacher/OOF files are gone: retrain them and add the submitted recipe's
#                    five seeds, so both recipes in C2.4 share one teacher (about 13 h)
# Without ALLOW_RETRAIN the script stops when those files are missing.
# Safe to restart: finished runs (runs/rebuttal/<name>/results.json) are skipped.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
python="${PYTHON:-python}"
read -r -a gpus <<< "${GPUS:-0 1 2 3}"
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
out=results/rebuttal_2026-12
mkdir -p logs/rebuttal "$out"

"$python" scripts/generate_rebuttal.py || exit 1

mode_file="$out/mode.txt"
if [ ! -f "$mode_file" ]; then
    if [ -f teacher/unixcoder12_teacher.pt ] && [ -f cache/oof/fold0.npz ] && [ -f cache/oof/fold1.npz ] \
            && [ -f cache/oof/fold2.npz ] && [ -f cache/oof/fold3.npz ]; then
        echo reuse > "$mode_file"
    else
        echo retrain > "$mode_file"
    fi
fi
mode=$(cat "$mode_file")
echo "mode: $mode   gpus: ${gpus[*]}"
if [ "$mode" = retrain ] && [ "${ALLOW_RETRAIN:-0}" != 1 ]; then
    rm -f "$mode_file"
    echo "teacher/unixcoder12_teacher.pt or cache/oof/fold*.npz is missing: stopping (ALLOW_RETRAIN=1 retrains them)"
    exit 1
fi

# --- teachers (retrain mode only) ------------------------------------------------------------
if [ "$mode" = retrain ]; then
    if [ ! -f teacher/unixcoder12_teacher.pt ]; then
        # Effective batch 64 = micro 16 x GPUs x accumulation: use 4, 2 or 1 GPUs, never 3.
        n=${#gpus[@]}; nproc=1; [ "$n" -ge 2 ] && nproc=2; [ "$n" -ge 4 ] && nproc=4
        visible=$(IFS=,; echo "${gpus[*]:0:$nproc}")
        echo "training the teacher on GPUs $visible"
        CUDA_VISIBLE_DEVICES=$visible "$python" -m torch.distributed.run --nproc_per_node "$nproc" \
            -m nlbse27ee.train --config configs/T0_teacher12.json > logs/rebuttal/T0_teacher12.log 2>&1
        [ -f teacher/unixcoder12_teacher.pt ] || { echo "teacher training failed, see logs/rebuttal/T0_teacher12.log"; exit 1; }
    fi
    fold_worker() {   # folds k, k+n, ... on one GPU
        local k=$1 gpu=${gpus[$1]}
        for ((f = k; f < 4; f += ${#gpus[@]})); do
            [ -f "cache/oof/fold$f.npz" ] && continue
            "$python" -u -m nlbse27ee.train --config "configs/T0_fold$f.json" --gpu "$gpu" \
                > "logs/rebuttal/T0_fold$f.log" 2>&1 || echo "FAILED fold $f (gpu $gpu)"
        done
    }
    pids=(); for k in "${!gpus[@]}"; do fold_worker "$k" & pids+=($!); done; wait "${pids[@]}"
    for f in 0 1 2 3; do [ -f "cache/oof/fold$f.npz" ] || { echo "fold teacher $f failed"; exit 1; }; done
fi

sha256sum teacher/unixcoder12_teacher.pt cache/oof/fold{0,1,2,3}.npz > "$out/teacher_sha256.txt"

# --- run list: C2.4 first, ablations last --------------------------------------------------------
groups="runner_up"; [ "$mode" = retrain ] && groups="runner_up submitted"
[ "${ABLATIONS:-0}" = 1 ] && groups="$groups ablation"
mapfile -t runs < <("$python" -c "
import json, sys
g = json.load(open('configs/rebuttal/groups.json'))
order = sys.argv[1].split()
# interleave so each GPU wave mixes seeds of both C2.4 recipes before the ablations
c24 = [r for pair in zip(*[g[k] for k in order if k != 'ablation']) for r in pair]
print('\n'.join(c24 + (g['ablation'] if 'ablation' in order else [])))" "$groups")

# Encode inputs and teacher logits once, so parallel runs do not race to write the same cache.
FIRST_GPU=${gpus[0]} "$python" - <<'PY' > logs/rebuttal/prepare_cache.log 2>&1 || { echo "cache preparation failed"; exit 1; }
import os
from nlbse27ee.train import TrainConfig, setup, encode_inputs, teacher_targets
for name in ("A2_R11_ema_seed42", "A2_R11_all_seed42"):
    ctx = setup(TrainConfig.from_json(f"configs/rebuttal/{name}.json", gpu=int(os.environ["FIRST_GPU"])))
    encode_inputs(ctx)
    teacher_targets(ctx)
PY

worker() {   # runs k, k+n, k+2n, ... on one GPU
    local k=$1 gpu=${gpus[$1]} failed=0
    for ((i = k; i < ${#runs[@]}; i += ${#gpus[@]})); do
        local name=${runs[$i]}
        if [ -f "runs/rebuttal/$name/results.json" ]; then echo "skip   $name (done)"; continue; fi
        if "$python" -u -m nlbse27ee.train --config "configs/rebuttal/$name.json" --gpu "$gpu" \
                > "logs/rebuttal/$name.log" 2>&1; then
            echo "done   $name (gpu $gpu)  $(date '+%H:%M')"
        else
            echo "FAILED $name (gpu $gpu), see logs/rebuttal/$name.log"; failed=1
        fi
    done
    return $failed
}
echo "${#runs[@]} runs: ${runs[*]}"
pids=(); for k in "${!gpus[@]}"; do worker "$k" & pids+=($!); done
failed=0; for pid in "${pids[@]}"; do wait "$pid" || failed=1; done

"$python" scripts/summarize_rebuttal.py
# Keep the teacher and OOF logits this time (about 2.5 GB); copy this file somewhere safe.
tar -cf runs/rebuttal/teacher_and_oof.tar teacher/unixcoder12_teacher.pt cache/oof/fold{0,1,2,3}.npz \
    && echo "teacher + OOF archived to runs/rebuttal/teacher_and_oof.tar (git-ignored; upload it)"
[ "$failed" -eq 0 ] || { echo "some runs FAILED; rerun the same command to retry only those"; exit 1; }
