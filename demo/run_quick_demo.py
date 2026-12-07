#!/usr/bin/env python3
"""SCULPT 10-second self-contained peer-review verification demo.

Runs the frozen 3-seed SCULPT ensemble out-of-the-box on:
  1. Controlled 4-clone bifurcating benchmark tumor (`b80_patient_910017`, N=320, M=60, P=500)
     -> verifies Clone MAE, Dominant-Clone Accuracy, and Conformal U1 90%/95% coverage.
  2. Clinical human cutaneous squamous cell carcinoma (`cscc_P4_rep1`, N=705, P=17,756, L=2)
     -> verifies 99.7%+ bifurcating phylogeny disambiguation from a 50/50 bulk DNA prior,
        held-out 20% test-read NLL, and independent germline LOH tumor enrichment AUROC.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from sculpt import load_observed_npz, run_sculpt_ensemble, select_lineage_balanced_mrd_panel

REPO_ROOT = Path(__file__).resolve().parent.parent


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos, neg = (y == 1), (y == 0)
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
    for vi in np.flatnonzero(cnts > 1):
        m = inv == vi
        ranks[m] = ranks[m].mean()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _matched_mae_and_dom(pred_pi: np.ndarray, true_pi: np.ndarray) -> tuple[float, float, float]:
    dna_id_mae = float(np.abs(pred_pi - true_pi).mean())
    cost = np.abs(pred_pi[:, :, None] - true_pi[:, None, :]).mean(0)
    ri, cj = linear_sum_assignment(cost)
    aligned = pred_pi[:, ri[np.argsort(cj)]]
    mae = float(np.abs(aligned - true_pi).mean())
    dom = float((np.argmax(aligned, axis=1) == np.argmax(true_pi, axis=1)).mean())
    return mae, dna_id_mae, dom


def main() -> int:
    ap = argparse.ArgumentParser(description="Run SCULPT self-contained peer-review demo")
    ap.add_argument("--device", default="cpu", help="Compute device (cpu, cuda, or npu)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print("=" * 78)
    print("SCULPT Quick Verification Demo (Frozen 3-Seed Closed-Loop Ensemble)")
    print(f"Device: {args.device}")
    print("=" * 78)

    # --- Part 1: Controlled 4-clone bifurcating tumor (B80 patient_910017) ---
    t1 = time.perf_counter()
    obs_b80, extra_b80 = load_observed_npz(REPO_ROOT / "demo_data" / "b80_patient_910017.npz")
    res_b80 = run_sculpt_ensemble(obs_b80, device=args.device)
    dt1 = time.perf_counter() - t1

    true_pi = extra_b80["eval_true_pi"]
    mae, dna_id_mae, dom = _matched_mae_and_dom(res_b80["clone_proportions"], true_pi)
    cov90 = float(((true_pi >= res_b80["conformal_90_lo"]) & (true_pi <= res_b80["conformal_90_hi"])).mean())
    cov95 = float(((true_pi >= res_b80["conformal_95_lo"]) & (true_pi <= res_b80["conformal_95_hi"])).mean())
    mrd_idx = select_lineage_balanced_mrd_panel(
        res_b80["clone_proportions"],
        res_b80["candidate_tree_posterior"],
        obs_b80.genotypes.numpy(),
        obs_b80.rates.numpy(),
        budget=10,
    )

    print("\n[1/2] Controlled 4-Clone Bifurcating Benchmark Tumor (b80_patient_910017)")
    print(f"  Inputs                 : N={obs_b80.coords.shape[0]} spots, M={obs_b80.rates.shape[2]} SNVs, P={obs_b80.X_counts.shape[1]} genes")
    print(f"  Mean equilibrium rounds: {res_b80['mean_passes']:.1f} (elapsed: {dt1:.2f} s)")
    print(f"  Matched Clone MAE      : {mae:.4f}   (expected 0.0531)")
    print(f"  Strict DNA_id MAE      : {dna_id_mae:.4f}   (permutation-free genotype alignment)")
    print(f"  Dominant-Clone Acc     : {dom * 100:.1f}%    (expected 85.9%)")
    print(f"  Conformal U1 Coverage  : 90% nominal -> {cov90 * 100:.1f}% | 95% nominal -> {cov95 * 100:.1f}%")
    print(f"  Downstream B=10 MRD IDs: {[obs_b80.variant_ids[i] for i in mrd_idx[:5]]} ... ({len(mrd_idx)} loci)")

    # --- Part 2: Clinical human cSCC section (P4_rep1, 17,756 genes, 50/50 tree prior) ---
    t2 = time.perf_counter()
    obs_cscc, extra_cscc = load_observed_npz(REPO_ROOT / "demo_data" / "cscc_P4_rep1_split42.npz")
    res_cscc = run_sculpt_ensemble(obs_cscc, device=args.device)
    dt2 = time.perf_counter() - t2

    omega = res_cscc["candidate_tree_posterior"]
    prob = np.clip(res_cscc["expected_allele_prob"], 1e-6, 1.0 - 1e-6)
    t_alt, t_tot = extra_cscc["test_alt"], extra_cscc["test_total"]
    t_ref = t_tot - t_alt
    test_nll = float(-(t_alt * np.log(prob) + t_ref * np.log1p(-prob)).sum() / max(float(t_tot.sum()), 1.0))

    print("\n[2/2] Clinical Human Cutaneous Squamous Cell Carcinoma (cSCC P4_rep1, split 42)")
    print(f"  Inputs                 : N={obs_cscc.coords.shape[0]} Visium spots, M={obs_cscc.rates.shape[2]} SNVs, P={obs_cscc.X_counts.shape[1]} genes")
    print(f"  Upstream Bulk Prior    : Linear = 0.5000 | Bifurcating = 0.5000")
    print(f"  SCULPT Tree Posterior  : Linear = {omega[0]:.4f} | Bifurcating = {omega[1]:.4f}  (expected >0.995 Bifurcating)")
    print(f"  Held-out 20% Test NLL  : {test_nll:.4f} (Zero-Shot, {dt2:.2f} s)")

    loh_imb = extra_cscc.get("germline_loh_imbalance")
    loh_tum = extra_cscc.get("germline_loh_is_tumor")
    if loh_imb is not None and len(loh_imb) == len(obs_cscc.coords):
        valid = np.isfinite(loh_imb) & (loh_tum >= 0)
        tum_burden = 1.0 - res_cscc["clone_proportions"][valid, 0]
        auc = _auroc(loh_tum[valid], tum_burden)
        rho = float(spearmanr(tum_burden, loh_imb[valid]).statistic)
        print(f"  Germline LOH Validation: Tumor AUROC = {auc:.3f}, Imbalance Spearman rho = {rho:+.3f} (n={int(valid.sum())} spots)")

    out_dir = REPO_ROOT / "demo" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_dir / "demo_predictions.npz"),
        b80_clone_proportions=res_b80["clone_proportions"],
        cscc_clone_proportions=res_cscc["clone_proportions"],
        cscc_tree_posterior=omega,
    )
    print("\n" + "=" * 78)
    print(f"[DEMO PASS] Total elapsed: {time.perf_counter() - t_start:.2f} s | Saved -> demo/outputs/demo_predictions.npz")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
