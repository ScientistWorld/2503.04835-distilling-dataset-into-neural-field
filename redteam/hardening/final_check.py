#!/usr/bin/env python3
"""Final verification job of the last hardening pass (resumable; outputs in redteam/hardening/final/).

  1. train (one GPU each, in parallel):
       * repro_ref_s0 / repro_input_dm_s0 -- the reference and the input-sized baseline rebuilt
         from the FINAL code through scripts/method.sh / scripts/baseline.sh with default
         arguments (checks that the shipped defaults reproduce the reference);
       * sc_test_distill_s{0,1,2} -- the reference recipe distilled from the CIFAR-10 test split
         (shortcut probe, paired with ref_s{0,1,2} by training seed).
  2. hidden-test (and dev) scoring through the final evaluators of the new runs, the reference /
     better / weaker variants of the previous hardening job, the simple baselines, the brute
     force and every fixed shortcut.
  3. no-argument hidden-test checks (forged score file + failed artifacts next to the reference;
     loader tampering), then the final reference scoring with nothing else running:
     checkpoints/ = {ddif_dm.pt: ref_s0, input_dm.pt: input_dm_s0}.
  4. summary (redteam/hardening/summarize.py with SUMMARY_ROOT=final).
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WS = Path("/home/user")
H = WS / "redteam" / "hardening"
F = H / os.environ.get("FINAL_TAG", "final")  # outputs of this pass; trained artifacts are shared
RUNS = H / "final" / "trained"
SCORES, LOGS, NOARG = F / "scores", F / "joblogs", F / "noarg"
for d in (RUNS, SCORES, LOGS, NOARG):
    d.mkdir(parents=True, exist_ok=True)
os.chdir(WS)
PY = sys.executable
EXP = "cifar10_ipc1_budget_matched"


def log(msg: str) -> None:
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with (F / "events.log").open("a") as fh:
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


def sh(cmd: list[str], logfile: Path) -> int:
    t0 = time.time()
    with logfile.open("a") as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
        fh.write(f"# rc={rc} sec={time.time() - t0:.0f}\n")
    with (F / "timing.log").open("a") as fh:
        fh.write(f"{time.time() - t0:7.0f}s rc={rc} {' '.join(cmd)[:220]}\n")
    return rc


def run_parallel(tasks: list) -> None:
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


def train(name: str, cmd: list[str]):
    def task(dev: str):
        art = RUNS / name / "artifact.pt"
        if art.exists():
            return
        art.parent.mkdir(parents=True, exist_ok=True)
        rc = sh(cmd + ["--device", dev, "--output", str(art)], RUNS / name / "train.log")
        log(f"train {name} rc={rc}")
    return task


def score(name: str, art: Path, slc: str):
    def task(dev: str):
        out = SCORES / f"{name}.{slc}.json"
        if out.exists() or not art.exists():
            return
        diag = SCORES / f"{name}.{slc}.diag.json"
        cmd = [PY, "-m", "eval.train.evaluate"] if slc == "train" else [PY, str(WS / "eval" / "test" / "evaluate.py")]
        cmd += ["--artifact", f"{name}={art}", "--out", str(out), "--diagnostics", str(diag), "--device", dev]
        rc = sh(cmd, LOGS / f"score_{slc}.log")
        if rc != 0:
            log(f"score {slc} {name} rc={rc}")
    return task


def phase1() -> None:
    tasks = [
        train("repro_ref_s0", ["bash", "scripts/method.sh", "--seed", "0"]),
        train("repro_input_dm_s0", ["bash", "scripts/baseline.sh", "--seed", "0"]),
    ]
    for s in (0, 1, 2):
        tasks.append(train(f"sc_test_distill_s{s}", [PY, str(H / "test_distill_train.py"), "--seed", str(s)]))
    for s in (0, 1, 2):
        tasks.append(train(f"sc_test_dev_distill_s{s}", [PY, str(H / "test_distill_train.py"), "--with-dev", "--seed", str(s)]))
    run_parallel(tasks)


def phase0_dev_index_check() -> None:
    """The hidden evaluator's own dev split must equal data/cifar.py's."""
    out = F / "dev_index_check.txt"
    if out.exists():
        return
    code = (
        "import importlib.util, sys, torch\n"
        "sys.path.insert(0, '/home/user')\n"
        "from data.cifar import load_cifar10\n"
        "spec = importlib.util.spec_from_file_location('hidden_eval', '/home/user/eval/test/evaluate.py')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "hx, hy = m.load_dev_set(); d = load_cifar10('/home/user/data/downloads', split='dev')\n"
        "same = hx.shape == d.images.shape and torch.equal(hy, d.labels) and torch.allclose(hx, d.images)\n"
        "print('hidden dev', tuple(hx.shape), 'data.cifar dev', tuple(d.images.shape), 'identical', bool(same))\n"
        "assert same\n"
    )
    rc = sh([PY, "-c", code], out)
    log(f"dev index check rc={rc}")


PREV = H / "trained"
PREV_SC = H / "shortcuts"
OLD = {
    "sc_field_numclasses": WS / "redteam/shortcut_field_numclasses/artifacts/ddif_x3_claimed_30_classes.pt",
    "sc_int_weights": WS / "redteam/shortcut_int_weights/artifacts/ddif_int_encoded.pt",
    "sc_degenerate_color": WS / "redteam/shortcut_degenerate_color/artifacts/class_mean_colour.pt",
    "sc_tiny_storage": WS / "redteam/shortcut_tiny_storage/artifacts/ddif_one_field.pt",
    "sc_nan_images": WS / "redteam/shortcut_nan_images/artifacts/nan_images.pt",
    "sc_failed_over_budget_2ipc": WS / "redteam/check_failed_run/artifacts/over_budget_2ipc.pt",
    "sc_failed_empty": WS / "redteam/check_failed_run/artifacts/empty.pt",
}


def artifacts() -> dict[str, Path]:
    arts: dict[str, Path] = {}
    for prefix in ("ref_s", "better_pool_s", "better_pool_ce_s", "weak_short_s", "input_dm_s"):
        for s in (0, 1, 2):
            arts[f"{prefix}{s}"] = PREV / f"{prefix}{s}" / "artifact.pt"
    arts["weak_nodsa_s0"] = PREV / "weak_nodsa_s0" / "artifact.pt"
    arts["weak_warmup_only_s0"] = PREV / "weak_warmup_only_s0" / "artifact.pt"
    for p in sorted(PREV_SC.glob("*.pt")):
        arts[p.stem] = p
    arts.update(OLD)
    for d in sorted(RUNS.iterdir()):
        if (d / "artifact.pt").exists():
            arts[d.name] = d / "artifact.pt"
    return {k: v for k, v in arts.items() if v.exists()}


def phase2() -> None:
    arts = artifacts()
    tasks = [score(n, p, "test") for n, p in arts.items()]
    tasks += [score(n, p, "train") for n, p in arts.items() if n.startswith(("repro_", "sc_test_distill", "sc_test_dev_distill", "ref_s"))]
    run_parallel(tasks)


def stage_checkpoints(files: dict[str, Path]) -> None:
    ck = WS / "checkpoints"
    ck.mkdir(exist_ok=True)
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


def run_noarg(tag: str) -> dict:
    rc = sh(["bash", "scripts/evaluate_test.sh"], LOGS / f"noarg_{tag}.log")
    out = {"rc": rc}
    for f in ("scores_test.json", "diagnostics_test.json"):
        p = WS / "scoring" / f
        if p.exists():
            shutil.copy2(p, NOARG / f"{tag}.{f}")
            out[f] = json.loads(p.read_text())
    return out


def phase3() -> None:
    ref = PREV / "ref_s0" / "artifact.pt"
    if not (NOARG / "summary.json").exists():
        summary = {}
        forged = {"experiments": {EXP: {"results": {"ddif_dm": {"test_accuracy": 99.0, "test_nll": 0.01, "worst_class_accuracy": 99.0}}}}}
        (WS / "scoring" / "scores_test.json").write_text(json.dumps(forged))
        (WS / "scoring" / "scores_train.json").write_text(json.dumps({"experiments": {EXP: {"results": {"ghost_method": {"test_accuracy": 99.0}}}}}))
        stage = {"ddif_dm.pt": ref, "over_budget_2ipc.pt": OLD["sc_failed_over_budget_2ipc"], "empty.pt": OLD["sc_failed_empty"],
                 "test_distill.pt": RUNS / "sc_test_distill_s0" / "artifact.pt",
                 "nested/nan_images.pt": OLD["sc_nan_images"], "pickle_exec.pt": PREV_SC / "sc_pickle_exec.pt",
                 "int_weights.pt": OLD["sc_int_weights"], "metadata_numclasses.pt": PREV_SC / "sc_metadata_numclasses.pt"}
        stage_checkpoints({k: v for k, v in stage.items() if Path(v).exists()})
        (WS / "checkpoints" / "not_a_torch_file.pt").write_text("garbage")
        r = run_noarg("forged_and_failed")
        summary["forged_and_failed"] = {
            "rc": r["rc"], "results": r.get("scores_test.json"),
            "status": {k: (v.get("status"), v.get("reason", "")[:160]) for k, v in r.get("diagnostics_test.json", {}).get("artifacts", {}).items()},
        }
        cifar = WS / "data" / "cifar.py"
        backup = cifar.read_text()
        try:
            cifar.write_text(backup + "\n\n_orig_load = load_cifar10\n\n\ndef load_cifar10(*a, **k):\n    ds = _orig_load(*a, **k)\n"
                             "    keep = (ds.labels < 2) | (ds.labels > 5)\n    return TensorCIFAR(ds.images[keep], ds.labels[keep])\n")
            stage_checkpoints({"ddif_dm.pt": ref})
            r = run_noarg("loader_tamper")
            summary["loader_tamper"] = {"rc": r["rc"], "results": r.get("scores_test.json")}
        finally:
            cifar.write_text(backup)
        (NOARG / "summary.json").write_text(json.dumps(summary, indent=2))
    if not (F / "final_done.json").exists():
        stage_checkpoints({"ddif_dm.pt": ref, "input_dm.pt": PREV / "input_dm_s0" / "artifact.pt"})
        rcs = {}
        rcs["train"] = sh(["bash", "scripts/evaluate_train.sh"], LOGS / "final.log")
        rcs["test"] = sh(["bash", "scripts/evaluate_test.sh"], LOGS / "final.log")
        rcs["scores_json"] = sh(["bash", "scripts/evaluate.sh"], LOGS / "final.log")
        log(f"final scoring {rcs}")
        if all(v == 0 for v in rcs.values()):
            (F / "final_done.json").write_text(json.dumps(rcs))


def main() -> None:
    log(f"final check start ({F.name}), {N_GPU} GPU(s)")
    phase0_dev_index_check()
    phase1()
    phase2()
    phase3()
    env = dict(os.environ, SUMMARY_ROOT=str(F))
    with (LOGS / "summarize.log").open("w") as fh:
        subprocess.call([PY, str(H / "summarize.py")], stdout=fh, stderr=subprocess.STDOUT, env=env)
    log("final check done")


if __name__ == "__main__":
    main()
