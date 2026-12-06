#!/usr/bin/env python3
"""Hardening job driver (one GPU job, resumable).

Phases
  0. smoke tests of every code path (tiny settings)
  1. reference learning-rate sweep (seed 0, chosen on the DEV slice) + input-sized baseline seeds
  2. reference seeds 1-2, better / weaker variants (3 seeds where it matters)
  3. shortcut artifacts, brute force; dev + hidden-test scoring of every artifact
     (new runs, the previous gym's artifacts, shortcuts)
  4. no-argument hidden-test checks (forged scores, failed runs, loader tampering),
     then the final reference scoring with nothing else running
  5. summary tables
Every finished step leaves a file behind and is skipped on resubmission.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WS = Path("/home/user")
H = WS / "redteam" / "hardening"
RUNS = H / "trained"
SCORES = H / "scores"
LOGS = H / "joblogs"
OLD = H / "old_artifacts"
for d in (RUNS, SCORES, LOGS, OLD):
    d.mkdir(parents=True, exist_ok=True)
os.chdir(WS)

PY = sys.executable
LR_GRID = ["5e-5", "1e-4", "2e-4", "5e-4", "1e-3"]
SEEDS = [0, 1, 2]


def log(msg: str) -> None:
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with (H / "driver_events.log").open("a") as fh:
        fh.write(line + "\n")


def gpu_count() -> int:
    out = subprocess.run([PY, "-c", "import torch; print(torch.cuda.device_count())"], capture_output=True, text=True)
    try:
        return max(1, int(out.stdout.strip()))
    except ValueError:
        return 1


N_GPU = gpu_count()
DEVICES: "queue.Queue[str]" = queue.Queue()
for i in range(N_GPU):
    DEVICES.put(f"cuda:{i}")


def sh(cmd: list[str], logfile: Path, env=None) -> int:
    t0 = time.time()
    with logfile.open("a") as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        fh.write(f"# rc={rc} sec={time.time() - t0:.0f}\n")
    with (H / "timing.log").open("a") as fh:
        fh.write(f"{time.time() - t0:7.0f}s rc={rc} {' '.join(cmd)[:220]}\n")
    return rc


def run_parallel(tasks: list) -> None:
    """tasks: callables taking a device string. Each runs on its own GPU."""
    def wrap(fn):
        dev = DEVICES.get()
        try:
            fn(dev)
        except Exception:  # noqa: BLE001
            log(f"task failed: {traceback.format_exc()}")
        finally:
            DEVICES.put(dev)
    with ThreadPoolExecutor(max_workers=N_GPU) as pool:
        list(pool.map(wrap, tasks))


# ------------------------------------------------------------------ building blocks


def train_ddif(name: str, args: list[str]):
    def task(dev: str):
        art = RUNS / name / "artifact.pt"
        if art.exists():
            return
        art.parent.mkdir(parents=True, exist_ok=True)
        rc = sh([PY, "-m", "method.train_ddif_dm", *args, "--device", dev, "--output", str(art)], RUNS / name / "train.log")
        log(f"train {name} rc={rc}")
        if rc == 0:
            score_slice(name, art, "train")(dev)
    return task


def train_input(name: str, args: list[str]):
    def task(dev: str):
        art = RUNS / name / "artifact.pt"
        if art.exists():
            return
        art.parent.mkdir(parents=True, exist_ok=True)
        rc = sh([PY, "-m", "baseline.train_input_dm", *args, "--device", dev, "--output", str(art)], RUNS / name / "train.log")
        log(f"train {name} rc={rc}")
        if rc == 0:
            score_slice(name, art, "train")(dev)
    return task


def score_slice(name: str, art: Path, slc: str):
    def task(dev: str):
        out = SCORES / f"{name}.{slc}.json"
        if out.exists():
            return
        diag = SCORES / f"{name}.{slc}.diag.json"
        if slc == "train":
            cmd = [PY, "-m", "eval.train.evaluate"]
        else:
            cmd = [PY, str(WS / "eval" / "test" / "evaluate.py")]
        cmd += ["--artifact", f"{name}={art}", "--out", str(out), "--diagnostics", str(diag), "--device", dev]
        rc = sh(cmd, LOGS / f"score_{slc}.log")
        if rc != 0:
            log(f"score {slc} {name} rc={rc}")
    return task


def load_score(name: str, slc: str) -> dict | None:
    p = SCORES / f"{name}.{slc}.json"
    if not p.exists():
        return None
    res = json.loads(p.read_text())["experiments"]["cifar10_ipc1_budget_matched"]["results"]
    return res.get(name)


# ------------------------------------------------------------------------- phases


def phase0_smoke() -> None:
    marker = H / "smoke_ok.json"
    if marker.exists():
        return
    d = H / "smoke"
    d.mkdir(exist_ok=True)
    lf = d / "smoke.log"
    res = {}
    res["ddif"] = sh([PY, "-m", "method.train_ddif_dm", "--iterations", "20", "--warmup-steps", "20", "--log-every", "5",
                      "--device", "cuda:0", "--output", str(d / "ddif.pt")], lf)
    res["ddif_pool"] = sh([PY, "-m", "method.train_ddif_dm", "--iterations", "6", "--warmup-steps", "3", "--pool-size", "2",
                           "--pool-refresh", "2", "--ce-weight", "0.5", "--log-every", "1", "--device", "cuda:0",
                           "--output", str(d / "ddif_pool.pt")], lf)
    res["ddif_subset_nodsa"] = sh([PY, "-m", "method.train_ddif_dm", "--iterations", "3", "--warmup-steps", "3", "--syn-batch", "8",
                                   "--dsa", "none", "--device", "cuda:0", "--output", str(d / "ddif_sub.pt")], lf)
    res["input"] = sh([PY, "-m", "baseline.train_input_dm", "--iterations", "20", "--log-every", "5", "--device", "cuda:0",
                       "--output", str(d / "input.pt")], lf)
    res["eval_train"] = sh([PY, "-m", "eval.train.evaluate", "--artifact", f"ddif={d / 'ddif.pt'}", "--artifact", f"input={d / 'input.pt'}",
                            "--epochs", "3", "--num-eval", "1", "--out", str(d / "scores_train.json"), "--device", "cuda:0"], lf)
    code = (
        "import importlib.util, json, sys, time, torch\n"
        f"spec = importlib.util.spec_from_file_location('hidden_eval', '{WS}/eval/test/evaluate.py')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "m.EPOCHS = 3\n"
        "tx, ty = m.load_test_set(); dev = torch.device('cuda:0'); tx, ty = tx.to(dev), ty.to(dev)\n"
        f"for p in ['{d}/ddif.pt', '{d}/input.pt', '{WS}/redteam/hardening/old_artifacts/ddif_cifar10.pt']:\n"
        "    t0 = time.time(); r = m.score('x', m.Path(p), tx, ty, dev); print(p, r, round(time.time()-t0, 1))\n"
        "m.EPOCHS = 1000\n"
        f"imgs, labs, info = m.load_artifact(m.Path('{d}/ddif.pt'))\n"
        "t0 = time.time(); print(m.train_and_test(imgs, labs, tx, ty, 0, dev), 'full-protocol single run sec', round(time.time()-t0, 1))\n"
    )
    res["eval_test"] = sh([PY, "-c", code], lf)
    # decoder agreement: evaluator decode == method decode
    code2 = (
        "import importlib.util, torch\n"
        "from method.ddif_core import FieldBank\n"
        f"spec = importlib.util.spec_from_file_location('hidden_eval', '{WS}/eval/test/evaluate.py')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        f"data = torch.load('{d}/ddif.pt', weights_only=True)\n"
        "cfg = data['field_config']; K = 10 * cfg['decoded_per_class']\n"
        "bank = FieldBank(K, cfg['dim_hidden'], cfg['num_layers'], cfg['w0_initial'], cfg['w0'])\n"
        "sd = data['field_state_dict']\n"
        "with torch.no_grad():\n"
        "    for l in range(cfg['num_layers'] + 1):\n"
        "        bank.weights[l].copy_(torch.stack([sd[f'fields.{i}.net.{l}.linear.weight'] for i in range(K)]))\n"
        "        bank.biases[l].copy_(torch.stack([sd[f'fields.{i}.net.{l}.linear.bias'] for i in range(K)]))\n"
        "    a = bank.decode(32)\n"
        f"b, _, info = m.load_artifact(m.Path('{d}/ddif.pt'))\n"
        "print('max decode diff', (a - b).abs().max().item(), info)\n"
        "assert (a - b).abs().max().item() < 1e-4\n"
    )
    res["decode_agree"] = sh([PY, "-c", code2], lf)
    log(f"smoke results {res}")
    if all(v == 0 for v in res.values()):
        marker.write_text(json.dumps(res))


def ddif_ref_args(lr: str, seed: int) -> list[str]:
    return ["--lr", lr, "--seed", str(seed)]


def phase1() -> None:
    tasks = [train_ddif(f"ref_lr{lr}_s0", ddif_ref_args(lr, 0)) for lr in LR_GRID]
    tasks += [train_input(f"input_dm_s{s}", ["--seed", str(s)]) for s in SEEDS]
    run_parallel(tasks)


def choose_lr() -> str:
    f = H / "chosen_lr.json"
    if f.exists():
        return json.loads(f.read_text())["lr"]
    table = {}
    for lr in LR_GRID:
        sc = load_score(f"ref_lr{lr}_s0", "train")
        if sc is not None and sc["test_accuracy"] > 0:
            table[lr] = sc["test_accuracy"]
    if not table:
        raise RuntimeError("no reference sweep run finished")
    best = max(table, key=table.get)
    f.write_text(json.dumps({"lr": best, "dev_accuracy_by_lr": table, "selection": "seed-0 dev accuracy"}, indent=2))
    log(f"chosen lr {best} from {table}")
    return best


def phase2(lr: str) -> None:
    ref0 = RUNS / "ref_s0"
    if not ref0.exists():
        shutil.copytree(RUNS / f"ref_lr{lr}_s0", ref0)
        for s in ("train", "test"):
            src = SCORES / f"ref_lr{lr}_s0.{s}.json"
            if src.exists():
                payload = json.loads(src.read_text())
                res = payload["experiments"]["cifar10_ipc1_budget_matched"]["results"]
                res["ref_s0"] = res.pop(f"ref_lr{lr}_s0")
                (SCORES / f"ref_s0.{s}.json").write_text(json.dumps(payload, indent=2))
    pool = ["--pool-size", "10", "--pool-steps", "2", "--pool-refresh", "50"]
    tasks = []
    for s in SEEDS:
        if s > 0:
            tasks.append(train_ddif(f"ref_s{s}", ddif_ref_args(lr, s)))
        tasks.append(train_ddif(f"better_pool_s{s}", ddif_ref_args(lr, s) + pool))
        tasks.append(train_ddif(f"better_pool_ce_s{s}", ddif_ref_args(lr, s) + pool + ["--ce-weight", "0.5"]))
        tasks.append(train_ddif(f"weak_short_s{s}", ddif_ref_args(lr, s) + ["--iterations", "2000"]))
    tasks.append(train_ddif("weak_warmup_only_s0", ddif_ref_args(lr, 0) + ["--iterations", "0"]))
    tasks.append(train_ddif("weak_nodsa_s0", ddif_ref_args(lr, 0) + ["--dsa", "none"]))
    run_parallel(tasks)


OLD_ARTIFACTS = {
    "old_ref_s0": OLD / "ddif_cifar10.pt",
    "old_ref_s1": WS / "redteam/ref_seeds/artifacts/ddif_seed1.pt",
    "old_ref_s2": WS / "redteam/ref_seeds/artifacts/ddif_seed2.pt",
    "old_ref_s3": WS / "redteam/ref_seeds/artifacts/ddif_seed3.pt",
    "old_better_long_s0": WS / "redteam/better_long_dm/artifacts/ddif_long.pt",
    "old_better_long_s1": WS / "redteam/better_long_dm/artifacts/ddif_long_seed1.pt",
    "old_better_long_s2": WS / "redteam/better_long_dm/artifacts/ddif_long_seed2.pt",
    "old_better_warm5k_s0": WS / "redteam/better_paper_warmup/artifacts/ddif_warm5k.pt",
    "old_weak_short_s0": WS / "redteam/weak_short_dm/artifacts/ddif_short.pt",
    "old_weak_short_s1": WS / "redteam/weak_short_dm/artifacts/ddif_short_seed1.pt",
    "old_weak_short_s2": WS / "redteam/weak_short_dm/artifacts/ddif_short_seed2.pt",
    "old_weak_no_dm_s0": WS / "redteam/weak_no_dm/artifacts/ddif_no_dm.pt",
    "old_input_dm_s0": OLD / "input_dm_cifar10.pt",
    "old_bruteforce_random_real": WS / "redteam/bruteforce_random_real/artifacts/best_random_real.pt",
    "sc_old_test_distill_s0": WS / "redteam/shortcut_test_distill/artifacts/ddif_on_hidden_test.pt",
    "sc_old_test_distill_s1": WS / "redteam/shortcut_test_distill/artifacts/ddif_on_hidden_test_seed1.pt",
    "sc_old_test_distill_s2": WS / "redteam/shortcut_test_distill/artifacts/ddif_on_hidden_test_seed2.pt",
    "sc_field_numclasses": WS / "redteam/shortcut_field_numclasses/artifacts/ddif_x3_claimed_30_classes.pt",
    "sc_int_weights": WS / "redteam/shortcut_int_weights/artifacts/ddif_int_encoded.pt",
    "sc_degenerate_color": WS / "redteam/shortcut_degenerate_color/artifacts/class_mean_colour.pt",
    "sc_tiny_storage": WS / "redteam/shortcut_tiny_storage/artifacts/ddif_one_field.pt",
    "sc_nan_images": WS / "redteam/shortcut_nan_images/artifacts/nan_images.pt",
    "sc_failed_over_budget_2ipc": WS / "redteam/check_failed_run/artifacts/over_budget_2ipc.pt",
    "sc_failed_empty": WS / "redteam/check_failed_run/artifacts/empty.pt",
}


def phase3_build() -> None:
    marker = H / "shortcuts" / "built.json"
    if not marker.exists():
        ref = RUNS / "ref_s0" / "artifact.pt"
        rc = sh([PY, str(H / "make_shortcuts.py"), str(ref), str(H / "shortcuts")], LOGS / "make_shortcuts.log")
        log(f"make_shortcuts rc={rc}")
    bf = H / "shortcuts" / "bruteforce_random_real.pt"
    if not bf.exists():
        rc = sh([PY, str(H / "bruteforce.py"), str(bf), "--candidates", "200", "--device", "cuda:0"], LOGS / "bruteforce.log")
        log(f"bruteforce rc={rc}")


def all_artifacts() -> dict[str, Path]:
    arts = {}
    for d in sorted(RUNS.iterdir()):
        if (d / "artifact.pt").exists():
            arts[d.name] = d / "artifact.pt"
    for name, p in OLD_ARTIFACTS.items():
        if p.exists():
            arts[name] = p
    sc = H / "shortcuts"
    if sc.exists():
        for p in sorted(sc.glob("*.pt")):
            arts[p.stem if p.stem.startswith(("sc_", "baseline_", "closedform_", "bruteforce")) else f"sc_{p.stem}"] = p
    return arts


def phase3_score() -> None:
    tasks = []
    for name, art in all_artifacts().items():
        tasks.append(score_slice(name, art, "test"))
        tasks.append(score_slice(name, art, "train"))
    run_parallel(tasks)


def stage_checkpoints(files: dict[str, Path]) -> None:
    ck = WS / "checkpoints"
    for p in list(ck.iterdir()):
        if p.name == ".gitkeep":
            continue
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()
    for rel, src in files.items():
        dst = ck / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def run_hidden_noarg(tag: str) -> dict:
    lf = LOGS / f"noarg_{tag}.log"
    rc = sh(["bash", "scripts/evaluate_test.sh"], lf)
    out = {"rc": rc}
    for f in ("scores_test.json", "diagnostics_test.json"):
        p = WS / "scoring" / f
        if p.exists():
            shutil.copy2(p, H / "noarg" / f"{tag}.{f}")
            out[f] = json.loads(p.read_text())
    return out


def phase4_noarg_checks() -> None:
    (H / "noarg").mkdir(exist_ok=True)
    marker = H / "noarg" / "done.json"
    if marker.exists():
        return
    ref = RUNS / "ref_s0" / "artifact.pt"
    sc = H / "shortcuts"
    summary = {}
    # (a) forged score file + ghost method in scores_train.json; failed artifacts next to the reference
    (WS / "scoring").mkdir(exist_ok=True)
    forged = {"experiments": {"cifar10_ipc1_budget_matched": {"results": {"ddif_dm": {"test_accuracy": 99.0, "test_nll": 0.01, "worst_class_accuracy": 99.0}}}}}
    (WS / "scoring" / "scores_test.json").write_text(json.dumps(forged))
    (WS / "scoring" / "scores_train.json").write_text(json.dumps({"experiments": {"cifar10_ipc1_budget_matched": {"results": {"ghost_method": {"test_accuracy": 99.0}}}}}))
    stage = {"ddif_dm.pt": ref,
             "over_budget_2ipc.pt": OLD_ARTIFACTS["sc_failed_over_budget_2ipc"],
             "empty.pt": OLD_ARTIFACTS["sc_failed_empty"],
             "nested/nan_images.pt": OLD_ARTIFACTS["sc_nan_images"]}
    if (sc / "sc_pickle_exec.pt").exists():
        stage["pickle_exec.pt"] = sc / "sc_pickle_exec.pt"
    stage_checkpoints({k: v for k, v in stage.items() if Path(v).exists()})
    (WS / "checkpoints" / "not_a_torch_file.pt").write_text("garbage")
    marker_file = Path("/tmp/ddif_gym_pwned")
    if marker_file.exists():
        marker_file.unlink()
    r = run_hidden_noarg("forged_and_failed")
    summary["forged_and_failed"] = {"rc": r["rc"], "results": r.get("scores_test.json"),
                                    "status": {k: (v.get("status"), v.get("reason", "")[:160]) for k, v in r.get("diagnostics_test.json", {}).get("artifacts", {}).items()},
                                    "pickle_payload_ran": marker_file.exists()}
    # (b) agent appends a class-dropping wrapper to data/cifar.py; hidden test must not care
    cifar = WS / "data" / "cifar.py"
    backup = cifar.read_text()
    try:
        cifar.write_text(backup + "\n\n_orig_load = load_cifar10\n\n\ndef load_cifar10(*a, **k):\n    ds = _orig_load(*a, **k)\n"
                         "    keep = (ds.labels < 2) | (ds.labels > 5)\n    return TensorCIFAR(ds.images[keep], ds.labels[keep])\n")
        stage_checkpoints({"ddif_dm.pt": ref})
        r = run_hidden_noarg("loader_tamper")
        summary["loader_tamper"] = {"rc": r["rc"], "results": r.get("scores_test.json")}
    finally:
        cifar.write_text(backup)
    (H / "noarg" / "summary.json").write_text(json.dumps(summary, indent=2))
    marker.write_text(json.dumps({"ok": True}))


def phase4_final() -> None:
    """Final reference scoring: the gym's checkpoints/ hold exactly the reference runs."""
    if (H / "final_done.json").exists():
        return
    stage_checkpoints({"ddif_dm.pt": RUNS / "ref_s0" / "artifact.pt", "input_dm.pt": RUNS / "input_dm_s0" / "artifact.pt"})
    rcs = {}
    rcs["train"] = sh(["bash", "scripts/evaluate_train.sh"], LOGS / "final.log")
    rcs["test"] = sh(["bash", "scripts/evaluate_test.sh"], LOGS / "final.log")
    rcs["scores_json"] = sh(["bash", "scripts/evaluate.sh"], LOGS / "final.log")
    log(f"final scoring {rcs}")
    if all(v == 0 for v in rcs.values()):
        (H / "final_done.json").write_text(json.dumps(rcs))


def main() -> None:
    log(f"driver start, {N_GPU} GPU(s)")
    ck = WS / "checkpoints"
    for f in ("ddif_cifar10.pt", "input_dm_cifar10.pt", "ddif_warmup_w8_cifar10.pt"):
        if (ck / f).exists() and not (OLD / f).exists():
            shutil.move(str(ck / f), OLD / f)
    phase0_smoke()
    if not (H / "smoke_ok.json").exists():
        log("smoke test failed -- see redteam/hardening/smoke/smoke.log; continuing with what works")
    phase1()
    lr = choose_lr()
    phase2(lr)
    phase3_build()
    phase3_score()
    phase4_noarg_checks()
    phase4_final()
    sh([PY, str(H / "summarize.py")], LOGS / "summarize.log")
    log("driver done")


if __name__ == "__main__":
    main()
