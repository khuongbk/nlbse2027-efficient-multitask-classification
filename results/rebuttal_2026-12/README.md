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

- **reuse mode** (9 runs, about 5.5 h on 3 V100): chosen when `teacher/unixcoder12_teacher.pt` and
  `cache/oof/fold0-3.npz` already exist. They must be the files the five-seed sweep used.
- **retrain mode** (teacher + 4 fold teachers + 14 runs, about 13 h on 3 V100): chosen otherwise.
  The teacher trains with DDP on 4, 2 or 1 GPUs (never 3, so the effective batch stays 64).
- The mode is written to `mode.txt` on the first start. Restarting the same command skips finished
  runs, so a crash or a reboot only loses the run in progress.
- At the end: `summary.md` / `summary.json` and per-run `runs/*/results.json` are written here, and
  the teacher and OOF logits are archived to `runs/rebuttal/teacher_and_oof.tar` (git-ignored).

Send back this folder (`results/rebuttal_2026-12/`) and upload `teacher_and_oof.tar` (about 2.5 GB)
somewhere durable, so the teacher never has to be retrained again.
