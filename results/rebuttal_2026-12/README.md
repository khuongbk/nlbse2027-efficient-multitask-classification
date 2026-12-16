# Reviewer-requested runs (December 2026)

Runs requested by the NLBSE'27 reviews. Configs: `configs/rebuttal/` (written by
`scripts/generate_rebuttal.py`). All use the inner 92/8 split of seed 42, select on the 8% rows, and
search exit margins with the runtime factor 2.0 of the five-seed sweep, so selection scores are
comparable with `results/seed_sweep_2026-11-12/`.

| Group | Runs | Review comment |
|---|---|---|
| runner_up | `A2_R11_ema_exit0_attn`, seeds 42-46 | C2.4: seed SD of the second-best Stage A2 recipe |
| submitted | `A2_R11_all`, seeds 42-46 (retrain mode only) | C2.4: same teacher as the runner-up |
| ablation | seed 42: `A2_R11_ema`, `+ exit 0` (mean pooling), `+ attention pooling` (no exit 0), `A2_R11_all` with teacher layers [0-5] | C1.1, C2.3 |

## Running

```bash
git pull && git checkout exp/rebuttal-runs
GPUS="0 1 2" bash scripts/run_rebuttal.sh      # PYTHON=/path/to/python if needed
```

- Default: only the runner-up's five seeds (about 3.5 h on 3 V100), reusing the teacher and OOF
  logits of the five-seed sweep (`teacher/unixcoder12_teacher.pt`, `cache/oof/fold0-3.npz`). The
  script stops if they are missing.
- `ABLATIONS=1` adds the four single-seed ablations. `ALLOW_RETRAIN=1` retrains a missing teacher and
  the fold teachers and adds the submitted recipe's five seeds (about 13 h); not planned.
- The mode is written to `mode.txt` on the first start. Restarting the same command skips finished
  runs, so a crash or a reboot only loses the run in progress.
- At the end: `summary.md` / `summary.json` and per-run `runs/*/results.json` are written here, and
  the teacher and OOF logits are archived to `runs/rebuttal/teacher_and_oof.tar` (git-ignored).

Send back this folder (`results/rebuttal_2026-12/`) and upload `teacher_and_oof.tar` (about 2.5 GB)
somewhere durable, so the teacher never has to be retrained again.
