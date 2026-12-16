#!/usr/bin/env python3
"""Write the student configs for the reviewer-requested runs (configs/rebuttal/).

All runs use the inner 92/8 split of seed 42, select on the 8% rows, and search exit margins with
the same assumed runtime factor as the five-seed sweep (2.0), so their selection scores are
comparable with it. Groups:

  runner_up   A2_R11_ema_exit0_attn, seeds 42-46     (C2.4: seed SD of the second-best recipe)
  submitted   A2_R11_all, seeds 42-46                (C2.4: only needed with a retrained teacher)
  ablation_c11  seed 42: EMA alone, + exit 0 (mean pooling), + attention pooling (no exit 0)
  ablation_c23  seed 42: A2_R11_all with the first six teacher layers

`exit0 + attn` together is runner_up seed 42 and `every second layer` is submitted seed 42 (or the
five-seed sweep's seed 42), so each ablation has a reference run under the same conditions.
"""

import json
from pathlib import Path

SEEDS = (42, 43, 44, 45, 46)
RUNTIME_FACTOR = 2.0   # same as configs/seed_sweep/ (generate_seed_sweep.py)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/rebuttal"


def write(base_name: str, name: str, seed: int, **changes) -> str:
    base = json.loads((ROOT / f"configs/{base_name}.json").read_text())
    config = {**base, **changes,
              "name": name,
              "work_root": "runs/rebuttal",
              "seed": seed,
              "split_seed": 42,
              "importance_seed": seed,
              "calibrate_runtime_with_baseline": False,
              "t4_runtime_factor": RUNTIME_FACTOR}
    (OUT / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")
    return name


OUT.mkdir(parents=True, exist_ok=True)
groups = {
    "runner_up": [write("A2_R11_ema_exit0_attn", f"A2_R11_ema_exit0_attn_seed{s}", s) for s in SEEDS],
    "submitted": [write("A2_R11_all", f"A2_R11_all_seed{s}", s) for s in SEEDS],
    "ablation_c11": [
        write("A2_R11_ema", "A2_R11_ema_seed42", 42),
        write("A2_R11_ema", "A2_R11_ema_exit0_seed42", 42, exit0=True, head="mean"),
        write("A2_R11_ema", "A2_R11_ema_attn_seed42", 42, exit0=False, head="attn"),
    ],
    "ablation_c23": [
        write("A2_R11_all", "A2_R11_all_first6_seed42", 42, teacher_layers=[0, 1, 2, 3, 4, 5]),
    ],
}
(OUT / "groups.json").write_text(json.dumps(groups, indent=2) + "\n")
print("wrote", sum(map(len, groups.values())), "configs to", OUT)
