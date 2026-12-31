"""python -m mdt [evasion|poisoning|inference|all] [--seeds 0,1,2,3,4] [--save]

Round two, stronger attacks: stress-evasion, stress-poisoning, stress-inference, stress.
Set MDT_DEVICE=cuda to use an NVIDIA GPU. Runs pause above 72 C.
"""
import argparse
import json
import logging
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from . import evasion, gpucooler, inference, poisoning
from .common import DEVICE

ROUND_ONE = {"evasion": evasion.run, "poisoning": poisoning.run, "inference": inference.run}
STRESS = ("stress-evasion", "stress-poisoning", "stress-inference")
ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("torch", "adversarial-robustness-toolbox", "opacus", "scikit-learn", "numpy", "foolbox")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def experiments(cooler):
    """Round two loads Foolbox, so it is imported only when asked for."""
    from . import stress
    return {
        "stress-evasion": stress.run_evasion,
        "stress-poisoning": stress.run_poisoning,
        "stress-inference": lambda seed: stress.run_inference(seed, pause=cooler.wait if cooler else lambda: None),
    }


def summarize(rows):
    return {k: {"mean": sum(r[k] for r in rows) / len(rows),
                "min": min(r[k] for r in rows), "max": max(r[k] for r in rows)} for k in rows[0]}


def main():
    ap = argparse.ArgumentParser(prog="mdt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", default="all", choices=[*ROUND_ONE, "all", *STRESS, "stress"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--save", action="store_true", help="write results/<time>.json (needs a clean commit)")
    args = ap.parse_args()
    if args.save and (git("status", "--porcelain", "--", ".", ":!results") or not git("rev-parse", "HEAD")):
        ap.error("--save needs a clean git tree, so the result points at the exact code and predictions")
    logging.getLogger("art").setLevel(logging.ERROR)

    seeds = [int(s) for s in args.seeds.split(",")]
    cooler = gpucooler.install(gpucooler.GpuCooler()) if DEVICE == "cuda" else None
    table = experiments(cooler) if args.experiment.startswith("stress") else ROUND_ONE
    names = list(table) if args.experiment in ("all", "stress") else [args.experiment]
    out = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"), "seeds": seeds, "device": DEVICE,
        "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES},
        "experiments": {},
    }
    for name in names:
        t0 = time.time()
        rows = []
        for s in seeds:
            if cooler:
                cooler.wait()
            rows.append(table[name](s))
        summary = summarize(rows)
        out["experiments"][name] = {"summary": summary, "per_seed": rows}
        print(f"\n{name}  ({len(seeds)} seeds, {time.time() - t0:.0f} s)")
        for k, v in summary.items():
            print(f"  {k:34} {v['mean']:.3f}   ({v['min']:.3f} to {v['max']:.3f})")
    if cooler:
        out["gpu"] = cooler.stats()
        print(f"\nGPU peak {out['gpu']['peak_c']} C, {out['gpu']['pauses']} pauses")
    if args.save:
        path = ROOT / "results" / (out["started"].replace(":", "").replace("-", "")[:15] + f"-{args.experiment}.json")
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
