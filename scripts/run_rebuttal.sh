#!/usr/bin/env bash
# Reviewer-requested runs (see scripts/generate_rebuttal.py and results/rebuttal_2026-12/README.md).
#   GPUS="0 1 2" bash scripts/run_rebuttal.sh
#   PYTHON=/path/to/python      interpreter with requirements.txt
#
# Default: the five runner-up seeds (C2.4) with the teacher of the five-seed sweep, recognised by its
# SHA256. They use that teacher's logits, not the OOF ones. About 3.5 h on 3 V100.
#   ABLATIONS=c11    also R11 + EMA, + exit 0, + attention pooling, seed 42 (C1.1): 8 runs, about 5.5 h
#   ABLATIONS=all    c11 and the first-six-layers map (C2.3); needs cache/oof/fold0-3.npz
#   ALLOW_RETRAIN=1  with any other teacher: also run the submitted recipe's five seeds, so both
#                    recipes in C2.4 share one teacher. Missing teacher/OOF files are retrained.
# Without ALLOW_RETRAIN the script stops when the teacher is missing or is not the sweep's.
# Safe to restart: finished runs (runs/rebuttal/<name>/results.json) are skipped.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
python="${PYTHON:-python}"
read -r -a gpus <<< "${GPUS:-0 1 2 3}"
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
out=results/rebuttal_2026-12
mkdir -p logs/rebuttal "$out"

"$python" scripts/generate_rebuttal.py || exit 1

# Teacher of results/seed_sweep_2026-11-12 (teacher_sha256 in the exported models' metadata).
sweep_teacher=${SWEEP_TEACHER_SHA:-dab2eb9973fdd9ee291eec73ad06b62ef875c69f28134657c678e24d5055777a}
teacher=teacher/unixcoder12_teacher.pt
found=missing; [ -f "$teacher" ] && found=$(sha256sum "$teacher" | cut -d' ' -f1)
ablations=${ABLATIONS:-none}
case "$ablations" in none|c11|all) ;; *) echo "ABLATIONS must be c11 or all"; exit 1;; esac
have_oof=1; for f in 0 1 2 3; do [ -f "cache/oof/fold$f.npz" ] || have_oof=0; done

if [ "$found" = "$sweep_teacher" ]; then mode=reuse; else mode=retrain; fi
echo "mode: $mode   teacher: $found   gpus: ${gpus[*]}"
if [ "$mode" = retrain ] && [ "${ALLOW_RETRAIN:-0}" != 1 ]; then
    echo "expected the five-seed sweep's teacher, $sweep_teacher: stopping (see ALLOW_RETRAIN above)"
    exit 1
fi
if [ "$mode" = reuse ] && [ "$ablations" = all ] && [ "$have_oof" = 0 ]; then
    echo "ABLATIONS=all needs the sweep's cache/oof/fold0-3.npz: stopping"; exit 1
fi
echo "$mode" > "$out/mode.txt"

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

artifacts=("$teacher"); for f in 0 1 2 3; do [ -f "cache/oof/fold$f.npz" ] && artifacts+=("cache/oof/fold$f.npz"); done
sha256sum "${artifacts[@]}" > "$out/teacher_sha256.txt"

# --- run list: C2.4 first, ablations last --------------------------------------------------------
groups="runner_up"; [ "$mode" = retrain ] && groups="runner_up submitted"
[ "$ablations" != none ] && groups="$groups ablation_c11"
[ "$ablations" = all ] && groups="$groups ablation_c23"
mapfile -t runs < <("$python" -c "
import json, sys
g = json.load(open('configs/rebuttal/groups.json'))
order = sys.argv[1].split()
# alternate the two C2.4 recipes seed by seed, then the ablations
c24 = [r for pair in zip(*[g[k] for k in order if not k.startswith('ablation')]) for r in pair]
print('\n'.join(c24 + [r for k in order if k.startswith('ablation') for r in g[k]]))" "$groups")

# Encode inputs and teacher logits once, so parallel runs do not race to write the same cache.
FIRST_GPU=${gpus[0]} "$python" - <<'PY' > logs/rebuttal/prepare_cache.log 2>&1 || { echo "cache preparation failed"; exit 1; }
import os
from nlbse27ee.train import TrainConfig, setup, encode_inputs, teacher_targets
ctx = setup(TrainConfig.from_json("configs/rebuttal/A2_R11_ema_seed42.json", gpu=int(os.environ["FIRST_GPU"])))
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
tar -cf runs/rebuttal/teacher_and_oof.tar "${artifacts[@]}" \
    && echo "teacher + OOF archived to runs/rebuttal/teacher_and_oof.tar (git-ignored; upload it)"
[ "$failed" -eq 0 ] || { echo "some runs FAILED; rerun the same command to retry only those"; exit 1; }
