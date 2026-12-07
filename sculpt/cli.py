"""Command-line interface for SCULPT (`sculpt demo`, `sculpt infer`, `sculpt info`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from . import __version__
from .data import load_observed_npz
from .inference import REPO_ROOT, run_sculpt_ensemble


def _cmd_info(_args: argparse.Namespace) -> int:
    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("sculpt_seed*.pt"))
    print(f"SCULPT v{__version__}")
    print(f"  PyTorch      : {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    print(f"  Repository   : {REPO_ROOT}")
    print(f"  Checkpoints  : {len(ckpts)} found ({', '.join(p.name for p in ckpts)})")
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    obs, _ = load_observed_npz(args.input)
    res = run_sculpt_ensemble(
        obs,
        device=args.device,
        seeds=tuple(int(x) for x in args.seeds.split(",")),
        ase_refine=args.ase_refine,
    )
    elapsed = time.perf_counter() - t0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict = dict(
        clone_proportions=res["clone_proportions"],
        candidate_tree_posterior=res["candidate_tree_posterior"],
        expected_allele_prob=res["expected_allele_prob"],
        clone_ids=np.array(res["clone_ids"]),
        mean_passes=np.array(res["mean_passes"]),
        elapsed_seconds=np.array(elapsed),
    )
    for k in ("conformal_90_lo", "conformal_90_hi", "conformal_95_lo", "conformal_95_hi"):
        if k in res:
            save_dict[k] = res[k]
    np.savez_compressed(str(out_path), **save_dict)
    summary = {
        "input": str(args.input),
        "output": str(out_path),
        "spots": int(obs.coords.shape[0]),
        "clones": int(obs.rates.shape[1]),
        "variants": int(obs.rates.shape[2]),
        "candidate_trees": int(obs.rates.shape[0]),
        "candidate_tree_posterior": [round(float(x), 4) for x in res["candidate_tree_posterior"]],
        "mean_equilibrium_passes": round(res["mean_passes"], 2),
        "elapsed_seconds": round(elapsed, 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    import os
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    demo_script = REPO_ROOT / "demo" / "run_quick_demo.py"
    cmd = [sys.executable, str(demo_script), "--device", args.device]
    return subprocess.call(cmd, env=env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sculpt",
        description="SCULPT: Spatial Clonal Unmixing via Likelihood- and Phylogeny-guided Territories",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Display SCULPT package and checkpoint configuration")
    p_info.set_defaults(func=_cmd_info)

    p_demo = sub.add_parser("demo", help="Run the self-contained 10-second verification demo")
    p_demo.add_argument("--device", default="cpu", help="Compute device (cpu, cuda, or npu)")
    p_demo.set_defaults(func=_cmd_demo)

    p_inf = sub.add_parser("infer", help="Run closed-loop SCULPT inference on an input .npz bundle")
    p_inf.add_argument("--input", "-i", required=True, help="Path to input observed .npz file")
    p_inf.add_argument("--output", "-o", required=True, help="Path to output prediction .npz file")
    p_inf.add_argument("--device", default="cpu", help="Compute device (cpu, cuda, or npu)")
    p_inf.add_argument("--seeds", default="42,43,44", help="Comma-separated frozen ensemble seeds")
    p_inf.add_argument("--ase-refine", action="store_true", help="Enable observation-only biophysical ASE calibration")
    p_inf.set_defaults(func=_cmd_infer)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
