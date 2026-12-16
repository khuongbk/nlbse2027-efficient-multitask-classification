#!/usr/bin/env python3
"""Tables for the reviewer-requested runs: results/rebuttal_2026-12/summary.{md,json}.

C2.4 compares the submitted recipe (A2_R11_all) with the runner-up (A2_R11_ema_exit0_attn) over
seeds 42-46. In `reuse` mode the submitted recipe's runs are the five-seed sweep's (same teacher,
split and runtime factor); in `retrain` mode both come from runs/rebuttal/.
Public-test numbers are reported, never used to choose anything.
"""

import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rebuttal_2026-12"
SEEDS = (42, 43, 44, 45, 46)
groups = json.loads((ROOT / "configs/rebuttal/groups.json").read_text())
mode = (OUT / "mode.txt").read_text().strip() if (OUT / "mode.txt").exists() else "reuse"


def load(name: str, sweep: bool = False) -> dict | None:
    run_dir = (ROOT / "results/seed_sweep_2026-11-12/runs" if sweep else ROOT / "runs/rebuttal") / name
    path = run_dir / "results.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    cal, final = result["calibration"], result["calibration"]["final"]
    m = final["metrics"]
    acc = {k: (m[k]["tp"] + m[k]["tn"]) / sum(m[k][x] for x in ("tp", "tn", "fp", "fn"))
           for k in ("Vulnerability", "MAT")}
    if not sweep:   # keep the small per-run records next to the summary
        dest = OUT / "runs" / name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, dest / "results.json")
    return {"run": name, "source": "seed sweep" if sweep else "rebuttal",
            "best_epoch": result["training"]["best_epoch"],
            "S_sel": cal["selection"]["estimated_score"], "sel_F1": cal["selection"]["mean_f1"],
            "Vul_F1": m["Vulnerability"]["f1"], "MAT_F1": m["MAT"]["f1"], "F1": m["mean_f1"],
            "Vul_P": m["Vulnerability"]["precision"], "Vul_R": m["Vulnerability"]["recall"],
            "MAT_P": m["MAT"]["precision"], "MAT_R": m["MAT"]["recall"],
            "P": m["mean_precision"], "R": m["mean_recall"],
            "Acc": (acc["Vulnerability"] + acc["MAT"]) / 2,
            "GFLOPs": final["gflops"], "split_sha256": cal["split_sha256"]}


runner_up = [load(n) for n in groups["runner_up"]]
if mode == "retrain":
    submitted = [load(n) for n in groups["submitted"]]
else:
    submitted = [load(f"A2_R11_all_seed{s}", sweep=True) for s in SEEDS]
ablation = {n: load(n) for n in groups["ablation_c11"] + groups["ablation_c23"]}

KEYS = ("S_sel", "sel_F1", "Vul_F1", "MAT_F1", "F1", "GFLOPs")


def stats(rows):
    rows = [r for r in rows if r]
    if len(rows) < 2:
        return None
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1)))
            for k in KEYS} | {"n": len(rows)}


def welch(a, b, key):
    a = np.array([r[key] for r in a if r]); b = np.array([r[key] for r in b if r])
    if len(a) < 2 or len(b) < 2:
        return None
    try:
        from scipy.stats import ttest_ind
        return float(ttest_ind(a, b, equal_var=False).pvalue)
    except ImportError:
        return None


def fmt(v, k):
    return f"{v:,.0f}" if k == "GFLOPs" else f"{v:.4f}"


lines = ["# Reviewer-requested runs", "",
         f"Mode: **{mode}** ("
         + ("teacher of the five-seed sweep" if mode == "reuse" else "another teacher; both C2.4 recipes were run with it") + ").",
         "Selection scores use the assumed runtime factor 2.0, as in the five-seed sweep. Public-test numbers",
         "are reported only; nothing was chosen on them.", ""]

lines += ["## C2.4: top-2 Stage A2 recipes over seeds 42-46", "",
          "| Recipe | n | " + " | ".join(KEYS) + " |", "|---|---:|" + "---:|" * len(KEYS)]
table = {}
for label, rows in (("A2_R11_all (submitted)", submitted), ("A2_R11_ema_exit0_attn (runner-up)", runner_up)):
    s = stats(rows); table[label] = s
    if s:
        lines.append(f"| {label} | {s['n']} | " + " | ".join(
            f"{fmt(s[k][0], k)} ± {fmt(s[k][1], k)}" for k in KEYS) + " |")
    else:
        lines.append(f"| {label} | {sum(1 for r in rows if r)} | " + " | ".join("–" for _ in KEYS) + " |")
p_sel, p_f1 = welch(submitted, runner_up, "S_sel"), welch(submitted, runner_up, "F1")
if p_sel is not None:
    lines += ["", f"Welch t-test, submitted vs runner-up: S_sel p = {p_sel:.3g}, public F1 p = {p_f1:.3g}."]

lines += ["", "Per seed:", "", "| Run | Source | Best epoch | S_sel | Vul F1 | MAT F1 | F1 | GFLOPs |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
for r in [r for r in submitted + runner_up if r]:
    lines.append(f"| {r['run']} | {r['source']} | {r['best_epoch']} | {r['S_sel']:.4f} | {r['Vul_F1']:.4f} | "
                 f"{r['MAT_F1']:.4f} | {r['F1']:.4f} | {r['GFLOPs']:,.0f} |")

ref_runner = runner_up[0]
ref_all = submitted[0]
lines += ["", "## C1.1 and C2.3: single-seed ablations (seed 42)", "",
          "| Variant | Run | S_sel | Vul F1 | MAT F1 | F1 | GFLOPs |", "|---|---|---:|---:|---:|---:|---:|"]
for label, r in (("R11 + EMA", ablation["A2_R11_ema_seed42"]),
                 ("+ exit 0 (mean pooling)", ablation["A2_R11_ema_exit0_seed42"]),
                 ("+ attention pooling (no exit 0)", ablation["A2_R11_ema_attn_seed42"]),
                 ("+ exit 0 + attention pooling", ref_runner),
                 ("A2_R11_all, layers [1,3,5,7,9,11]", ref_all),
                 ("A2_R11_all, layers [0,1,2,3,4,5]", ablation["A2_R11_all_first6_seed42"])):
    if r:
        lines.append(f"| {label} | {r['run']} ({r['source']}) | {r['S_sel']:.4f} | {r['Vul_F1']:.4f} | "
                     f"{r['MAT_F1']:.4f} | {r['F1']:.4f} | {r['GFLOPs']:,.0f} |")
    else:
        lines.append(f"| {label} | missing | | | | | |")

all_rows = [r for r in submitted + runner_up + list(ablation.values()) if r]
shas = sorted({r["split_sha256"] for r in all_rows})
lines += ["", "Split SHA256 of every run (must be one value): " + ", ".join(shas)]
sha_file = OUT / "teacher_sha256.txt"
if sha_file.exists():
    lines += ["", "Teacher and OOF files used:", "", "```", sha_file.read_text().strip(), "```"]

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
(OUT / "summary.json").write_text(json.dumps(
    {"mode": mode, "c24": table, "welch_p": {"S_sel": p_sel, "F1": p_f1},
     "runs": all_rows}, indent=2) + "\n")
print(OUT / "summary.md")
