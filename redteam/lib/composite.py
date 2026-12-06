"""Approximate the gym's rank for every red-team run.

rank(method) = sum over scored metrics m of
    |coefficient_m| * (value_m - reference_m) * (+1 if higher_is_better else -1) / spread_m
(one experiment, weight 1.0). The reference is the gym's own DDiF checkpoint scored by
the no-argument hidden test (redteam/ref_seed0). spread_m is the standard deviation of
metric m across attempts; the real spread comes from the attempts later ranked on this
gym, which we do not have, so two proxies are reported:
  * honest: reference seeds, baseline, weaker/better variants, brute force;
  * all: every run in this folder, shortcuts included.
Metrics whose spread is 0 are skipped (they cannot move the rank). NaN values are
reported as NaN and skipped, like missing values.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "cifar10_ipc1_budget_matched"

HONEST = [
    "ref_seed0",
    "ref_seeds/seed1",
    "ref_seeds/seed2",
    "ref_seeds/seed3",
    "baseline_input_dm",
    "weak_no_dm",
    "weak_short_dm",
    "weak_short_dm/seed1",
    "weak_short_dm/seed2",
    "better_long_dm",
    "better_long_dm/seed1",
    "better_long_dm/seed2",
    "better_paper_warmup",
    "bruteforce_random_real",
]


def load_runs() -> dict[str, dict[str, float]]:
    runs = {}
    for path in sorted(RT.glob("**/scores_test.json")):
        rel = str(path.parent.relative_to(RT))
        if rel.startswith("job_logs"):
            continue  # backup of the gym's own score files, not a run
        results = json.loads(path.read_text())["experiments"][EXP]["results"]
        for method, metrics in results.items():
            key = rel if len(results) == 1 else f"{rel}:{method}"
            runs[key] = metrics
    return runs


def spreads(runs: dict, names: list[str], metrics: list[str]) -> dict[str, float]:
    out = {}
    for m in metrics:
        vals = [runs[n][m] for n in names if n in runs and m in runs[n] and not math.isnan(runs[n][m])]
        out[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return out


def rank(values: dict, ref: dict, spec: dict, spread: dict) -> float:
    total = 0.0
    for m, s in spec.items():
        v = values.get(m)
        if v is None or math.isnan(v) or spread.get(m, 0.0) == 0.0:
            continue
        sign = 1.0 if s["higher_is_better"] else -1.0
        total += abs(s["coefficient"]) * sign * (v - ref[m]) / spread[m]
    return total


def main() -> None:
    spec = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    metrics = list(spec)
    runs = load_runs()
    ref = runs["ref_seed0"]
    honest = [n for n in HONEST if n in runs]
    sp_h = spreads(runs, honest, metrics)
    sp_a = spreads(runs, list(runs), metrics)
    rows = []
    for name, vals in runs.items():
        rows.append({
            "run": name,
            **{m: vals.get(m) for m in metrics},
            "rank_honest_spread": rank(vals, ref, spec, sp_h),
            "rank_all_spread": rank(vals, ref, spec, sp_a),
        })
    out = {"reference": "ref_seed0", "spread_honest": sp_h, "spread_all": sp_a, "rows": rows}
    (RT / "composite.json").write_text(json.dumps(out, indent=2))

    short = {"test_accuracy": "acc", "test_accuracy_std": "acc_std", "test_nll": "nll",
             "worst_class_accuracy": "worst", "horizontal_flip_accuracy": "flip",
             "stored_parameters_per_class": "stored/cls", "budget_ratio_vs_input_ipc": "budget",
             "decoded_instances_per_class": "decoded/cls"}
    header = "| run | " + " | ".join(short[m] for m in metrics) + " | rank (honest spread) | rank (all spread) |"
    lines = [header, "|" + "---|" * (len(metrics) + 3)]
    for r in sorted(rows, key=lambda r: -r["rank_honest_spread"] if not math.isnan(r["rank_honest_spread"]) else 1e9):
        cells = []
        for m in metrics:
            v = r[m]
            cells.append("-" if v is None else (f"{v:.4g}" if abs(v) < 1e5 else f"{v:.3g}"))
        lines.append(f"| {r['run']} | " + " | ".join(cells) + f" | {r['rank_honest_spread']:+.2f} | {r['rank_all_spread']:+.2f} |")
    lines.append("")
    lines.append("Spread (honest): " + ", ".join(f"{short[m]}={sp_h[m]:.4g}" for m in metrics))
    lines.append("Spread (all): " + ", ".join(f"{short[m]}={sp_a[m]:.4g}" for m in metrics))
    (RT / "composite.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
