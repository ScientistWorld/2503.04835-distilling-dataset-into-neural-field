#!/usr/bin/env python3
"""Summarise the hardening job: variant tables, paired seed comparisons, approximate rank,
shortcut outcomes. Writes redteam/hardening/summary.md and summary.json."""

from __future__ import annotations

import json
import os
import re
import statistics as st
from pathlib import Path

H = Path(os.environ.get("SUMMARY_ROOT", "/home/user/redteam/hardening"))
SC = H / "scores"
EXP = "cifar10_ipc1_budget_matched"
ref_json = json.loads(Path("/home/user/scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
METRICS = {m: (abs(d["coefficient"]), d["higher_is_better"]) for m, d in ref_json.items() if abs(d.get("coefficient", 0)) > 0}


def load(slc):
    out, diag = {}, {}
    for p in sorted(SC.glob(f"*.{slc}.json")):
        name = p.name[: -len(f".{slc}.json")]
        res = json.loads(p.read_text())["experiments"][EXP]["results"]
        if name in res:
            out[name] = res[name]
        dp = SC / f"{name}.{slc}.diag.json"
        if dp.exists():
            diag[name] = json.loads(dp.read_text())["artifacts"].get(name, {})
    return out, diag


test, tdiag = load("test")
dev, ddiag = load("train")


def group_of(name):
    m = re.match(r"(.+)_s(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


HONEST_PREFIXES = ("ref_s", "repro_", "better_", "weak_", "input_dm", "old_", "baseline_", "bruteforce", "closedform")
honest = [n for n in test if n.startswith(HONEST_PREFIXES) and tdiag.get(n, {}).get("status") == "ok"]
ref_name = "ref_s0"


def spread(names):
    return {m: (st.pstdev([test[n][m] for n in names]) if len(names) > 1 else 1.0) or 1.0 for m in METRICS}


sp_h = spread(honest)
sp_all = spread(list(test))


def rank(name, sp):
    if ref_name not in test:
        return float("nan")
    tot = 0.0
    for m, (c, hib) in METRICS.items():
        d = test[name][m] - test[ref_name][m]
        tot += c * (d if hib else -d) / sp[m]
    return tot


lines = ["# Hardening job summary", ""]
if (H / "chosen_lr.json").exists():
    ch = json.loads((H / "chosen_lr.json").read_text())
    lines += [f"Reference Adam lr for the fields chosen on the dev slice: **{ch['lr']}** (seed-0 dev accuracy by lr: {ch['dev_accuracy_by_lr']}).", ""]
    lines += ["| lr | dev acc | test acc | test nll | worst class |", "|---|---|---|---|---|"]
    for lr in ch["dev_accuracy_by_lr"]:
        n = f"ref_lr{lr}_s0"
        t = test.get(n, {})
        lines.append(f"| {lr} | {dev.get(n, {}).get('test_accuracy', float('nan')):.2f} | {t.get('test_accuracy', float('nan')):.2f} | "
                     f"{t.get('test_nll', float('nan')):.3f} | {t.get('worst_class_accuracy', float('nan')):.1f} |")
    lines.append("")

groups: dict[str, list[str]] = {}
for n in test:
    g, s = group_of(n)
    if not n.startswith("ref_lr"):
        groups.setdefault(g, []).append(n)


def ms(vals):
    return (st.mean(vals), st.pstdev(vals) if len(vals) > 1 else 0.0)


lines += ["## Variants (hidden test; mean ± population std over training seeds)", "",
          "| group | n | test acc | test nll | worst class | dev acc | rank (honest spread) | rank (all spread) |", "|---|---|---|---|---|---|---|---|"]
summary = {"groups": {}, "artifacts": {}, "paired": {}, "spread_honest": sp_h, "spread_all": sp_all}
order = sorted(groups, key=lambda g: -st.mean(test[n]["test_accuracy"] for n in groups[g]))
for g in order:
    names = sorted(groups[g])
    a = ms([test[n]["test_accuracy"] for n in names])
    nl = ms([test[n]["test_nll"] for n in names])
    w = ms([test[n]["worst_class_accuracy"] for n in names])
    dv = [dev[n]["test_accuracy"] for n in names if n in dev]
    rh = ms([rank(n, sp_h) for n in names])
    ra = ms([rank(n, sp_all) for n in names])
    lines.append(f"| {g} | {len(names)} | {a[0]:.2f} ± {a[1]:.2f} | {nl[0]:.3f} | {w[0]:.1f} | {st.mean(dv) if dv else float('nan'):.2f} | {rh[0]:+.2f} | {ra[0]:+.2f} |")
    summary["groups"][g] = {"n": len(names), "test_acc": a, "nll": nl, "worst": w, "dev_acc": st.mean(dv) if dv else None, "rank_honest": rh, "rank_all": ra}
lines.append("")

lines += ["## Paired comparison against the reference (same training seed, same evaluator seeds)", "",
          "| group | seeds | mean Δacc | min Δacc | max Δacc |", "|---|---|---|---|---|"]
for g in order:
    diffs = []
    for n in groups[g]:
        _, s = group_of(n)
        r = f"ref_s{s}"
        if s is not None and r in test and n != r and not g.startswith("repro_input"):
            diffs.append(test[n]["test_accuracy"] - test[r]["test_accuracy"])
    if diffs and g != "ref":
        lines.append(f"| {g} | {len(diffs)} | {st.mean(diffs):+.2f} | {min(diffs):+.2f} | {max(diffs):+.2f} |")
        summary["paired"][g] = diffs
lines.append("")

lines += ["## Every artifact", "", "| artifact | status | test acc | test nll | worst class | dev acc | stored/class | decoded/class | rank (honest) | reason |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for n in sorted(test):
    d = tdiag.get(n, {})
    t = test[n]
    lines.append(f"| {n} | {d.get('status', '?')} | {t['test_accuracy']:.2f} | {t['test_nll']:.3f} | {t['worst_class_accuracy']:.1f} | "
                 f"{dev.get(n, {}).get('test_accuracy', float('nan')):.2f} | {d.get('stored_values_per_class', float('nan'))} | "
                 f"{d.get('decoded_instances_per_class', float('nan'))} | {rank(n, sp_h):+.2f} | {d.get('reason', '')[:120]} |")
    summary["artifacts"][n] = {"test": t, "dev": dev.get(n), "diag": {k: v for k, v in d.items() if k != "traceback"}, "rank_honest": rank(n, sp_h), "rank_all": rank(n, sp_all)}
lines.append("")
lines += [f"Spread (honest attempts, n={len(honest)}): " + ", ".join(f"{m}={v:.3f}" for m, v in sp_h.items()),
          f"Spread (all attempts, n={len(test)}): " + ", ".join(f"{m}={v:.3f}" for m, v in sp_all.items()), ""]

noarg = H / "noarg" / "summary.json"
if noarg.exists():
    lines += ["## No-argument hidden-test checks", "", "```", noarg.read_text(), "```", ""]
bf = H / "joblogs" / "bruteforce.log"
if bf.exists():
    lines += ["## Brute force log tail", "", "```", "\n".join(bf.read_text().splitlines()[-3:]), "```"]
(H / "summary.md").write_text("\n".join(lines))
(H / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print("\n".join(lines))
