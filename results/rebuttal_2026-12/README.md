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
ABLATIONS=c11 GPUS="0 1 2" bash scripts/run_rebuttal.sh      # PYTHON=/path/to/python if needed
```

- This is 8 runs, about 5.5 h on 3 V100: the runner-up's five seeds (C2.4) and three seed-42
  ablations (C1.1; the fourth row, exit 0 with attention pooling, is the runner-up's seed 42).
  Without `ABLATIONS` only the five C2.4 runs start (about 3.5 h).
- `teacher/unixcoder12_teacher.pt` must be the five-seed sweep's teacher (SHA256 `dab2eb9973fd...`).
  The script checks this and stops otherwise. These eight runs do not use the OOF logits.
- `ABLATIONS=all` adds the layer-map run (C2.3, needs `cache/oof/`). `ALLOW_RETRAIN=1` accepts
  another teacher and adds the submitted recipe's five seeds. Neither is planned.
- Restarting the same command skips finished runs.
- At the end, `summary.md`, `summary.json` and `runs/*/results.json` are written here, and the teacher
  (with the OOF logits, if present) is archived to `runs/rebuttal/teacher_and_oof.tar` (git-ignored).
