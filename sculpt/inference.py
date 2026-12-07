"""High-level ensemble inference, Conformal U1 calibration, and downstream MRD panel selection."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .data import SpatialObserved, precompute_expression_cache
from .likelihood import independent_alr_samples
from .model import SCULPTModel, refine_posterior_ase

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints"


def load_pretrained_model(
    seed: int = 42,
    device: str = "cpu",
    checkpoint_dir: str | Path | None = None,
) -> tuple[SCULPTModel, dict]:
    """Load a frozen pre-trained SCULPT checkpoint."""
    cdir = Path(checkpoint_dir) if checkpoint_dir is not None else DEFAULT_CKPT_DIR
    ckpt_path = cdir / f"sculpt_seed{seed}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing SCULPT checkpoint: {ckpt_path}")
    st = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = SCULPTModel(**st["model_settings"]).eval().to(device)
    model.load_state_dict(st["state_dict"], strict=True)
    return model, st


def load_pretrained_ensemble(
    seeds: Sequence[int] = (42, 43, 44),
    device: str = "cpu",
    checkpoint_dir: str | Path | None = None,
) -> list[tuple[int, SCULPTModel, dict]]:
    return [(s, *load_pretrained_model(seed=s, device=device, checkpoint_dir=checkpoint_dir)) for s in seeds]


def run_sculpt_single(
    model: SCULPTModel,
    obs: SpatialObserved,
    inference_opts: dict | None = None,
    final_samples: int = 128,
    seed: int = 42,
    ase_refine: bool = False,
) -> dict:
    """Run deterministic SCULPT equilibrium search followed by posterior sampling (and optional ASE calibration)."""
    opts = dict(
        rounds=24,
        spatial_enabled=True,
        spatial_feedback=True,
        tree_feedback=True,
        spatial_step=0.3,
        tree_step=0.5,
        use_dna_frequency_prior=True,
        guided=True,
        identifiability_enabled=True,
        neighbor_genetic=True,
        deterministic_feedback=True,
        evidence_samples=32,
        evidence_temperature=1.0,
        convergence_tolerance={"composition": 0.005, "graph": 0.02, "tree": 0.02},
        min_rounds=2,
        composition_step=0.3,
    )
    if inference_opts:
        opts.update(inference_opts)

    cached = precompute_expression_cache(obs, pca_dim=model.pca_dim, max_hvg=model.max_hvg)
    with torch.no_grad():
        y = model(cached, samples=8, seed=seed, prevalidated=True, **opts)
        if final_samples > 8:
            mu = y["mu"]
            logstd = y["logstd"]
            omega = y["candidate_weights"]
            l = mu.shape[0]
            cond_draws = torch.stack(
                [independent_alr_samples(mu[j], logstd[j], cached.clone_ids, final_samples, seed + 99000 + j) for j in range(l)]
            )
            cond_mean = cond_draws.mean(1)
            mean = (omega[:, None, None] * cond_mean).sum(0)
            gen = torch.Generator(device="cpu").manual_seed(seed + 991)
            choices = torch.multinomial(omega.detach().cpu(), final_samples, replacement=True, generator=gen).to(mu.device)
            s_ids = torch.arange(final_samples, device=mu.device)
            y["mean"] = mean
            y["conditional_mean"] = cond_mean
            y["mixture_draws"] = cond_draws[choices, s_ids]

    if ase_refine:
        ase_out = refine_posterior_ase(model, cached, y, samples=final_samples, seed=seed)
        y["zeroshot_mean"] = y["mean"]
        y["zeroshot_probability"] = y["probability"]
        y["mean"] = ase_out["mean"]
        y["probability"] = ase_out["probability"]
        y["candidate_weights"] = ase_out["candidate_weights"]
        y["ase_log_gamma"] = ase_out["ase_log_gamma"]
    return y


def run_sculpt_ensemble(
    obs: SpatialObserved,
    device: str = "cpu",
    seeds: Sequence[int] = (42, 43, 44),
    ase_refine: bool = False,
    final_samples: int = 128,
    checkpoint_dir: str | Path | None = None,
) -> dict:
    """Run the 3-seed frozen SCULPT ensemble and return posterior composition, tree weights, and Conformal U1 intervals."""
    if str(device).startswith("cpu") and "SCULPT_CPU_THREADS" not in os.environ:
        # Avoid high-core OpenMP barrier contention on small/medium spatial graphs
        torch.set_num_threads(min(2, os.cpu_count() or 1))
    cdir = Path(checkpoint_dir) if checkpoint_dir is not None else DEFAULT_CKPT_DIR
    cached = precompute_expression_cache(obs)
    means, omegas, probs, draws_all, passes, conv_flags = [], [], [], [], [], []
    per_seed_c1_90, per_seed_c1_95 = [], []

    q_path = cdir / "conformal_u1_quantiles.json"
    q_table = json.loads(q_path.read_text()) if q_path.is_file() else None

    for s, model, st in load_pretrained_ensemble(seeds=seeds, device=device, checkpoint_dir=cdir):
        out = run_sculpt_single(
            model,
            cached,
            inference_opts=st.get("inference"),
            final_samples=final_samples,
            seed=s,
            ase_refine=ase_refine,
        )
        draws_np = out["mixture_draws"].detach().cpu().numpy()
        means.append(out["mean"].detach().cpu().numpy())
        omegas.append(out["candidate_weights"].detach().cpu().numpy())
        probs.append(out["probability"].detach().cpu().numpy())
        draws_all.append(draws_np)
        passes.append(int(out["inference_passes"]))
        conv_flags.append(bool(out["converged"]))

        if q_table and f"seed{s}" in q_table:
            q90 = q_table[f"seed{s}"]["alpha_0.1"]["q_C1"]
            q95 = q_table[f"seed{s}"]["alpha_0.05"]["q_C1"]
            per_seed_c1_90.append(apply_conformal_u1(draws_np, alpha=0.10, q_c1=q90))
            per_seed_c1_95.append(apply_conformal_u1(draws_np, alpha=0.05, q_c1=q95))

    result = dict(
        clone_proportions=np.mean(means, axis=0),
        candidate_tree_posterior=np.mean(omegas, axis=0),
        expected_allele_prob=np.mean(probs, axis=0),
        posterior_draws=np.concatenate(draws_all, axis=0),
        mean_passes=float(np.mean(passes)),
        converged_fraction=float(np.mean(conv_flags)),
        clone_ids=list(obs.clone_ids),
    )
    if per_seed_c1_90:
        result["conformal_90_lo"] = np.mean([x[0] for x in per_seed_c1_90], axis=0)
        result["conformal_90_hi"] = np.mean([x[1] for x in per_seed_c1_90], axis=0)
        result["conformal_95_lo"] = np.mean([x[0] for x in per_seed_c1_95], axis=0)
        result["conformal_95_hi"] = np.mean([x[1] for x in per_seed_c1_95], axis=0)
    return result


def apply_conformal_u1(
    posterior_draws: np.ndarray,
    alpha: float = 0.10,
    q_c1: float | None = None,
    q_c2: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply post-hoc split-conformal U1 calibration (C1 additive or C2 width-scaled) with zero point-estimate drift."""
    lo_raw = np.quantile(posterior_draws, alpha / 2.0, axis=0)
    hi_raw = np.quantile(posterior_draws, 1.0 - alpha / 2.0, axis=0)
    if q_c1 is not None:
        return np.clip(lo_raw - float(q_c1), 0.0, 1.0), np.clip(hi_raw + float(q_c1), 0.0, 1.0)
    if q_c2 is not None:
        w = np.maximum(hi_raw - lo_raw, 0.02)
        pad = float(q_c2) * w
        return np.clip(lo_raw - pad, 0.0, 1.0), np.clip(hi_raw + pad, 0.0, 1.0)
    return lo_raw, hi_raw


def select_lineage_balanced_mrd_panel(
    clone_proportions: np.ndarray,
    candidate_weights: np.ndarray,
    genotypes: np.ndarray,
    rates: np.ndarray,
    budget: int = 10,
) -> list[int]:
    """Deterministic two-phase submodular ctDNA MRD marker selector (Supplementary Note 4)."""
    pi_bar = np.asarray(clone_proportions, dtype=np.float64).mean(axis=0)
    tum_pi = pi_bar[1:] / max(float(pi_bar[1:].sum()), 1e-8)
    omega = np.asarray(candidate_weights, dtype=np.float64)
    g_hat = np.tensordot(omega, np.asarray(genotypes, dtype=np.float64), axes=(0, 0))  # (C, M)
    q_hat = np.tensordot(omega, np.asarray(rates, dtype=np.float64), axes=(0, 0))      # (C, M)
    k_tum, m = g_hat[1:].shape
    budget = min(int(budget), m)

    v_hat = pi_bar @ q_hat
    w_det = 0.5 + 0.5 * np.clip(2.0 * v_hat, 0.0, 1.0)
    s_det = np.clip(v_hat / max(float(v_hat.max()), 1e-6), 0.0, 1.0)
    w_clone = np.where((tum_pi >= 0.01) & (tum_pi <= 0.15), 2.0, 1.0)

    n_anchor = max(1, int(round(0.4 * budget)))
    anchor_score = (tum_pi @ g_hat[1:]) * w_det
    selected = list(np.argsort(-anchor_score)[:n_anchor].astype(int))

    c_cov = g_hat[1:, selected].sum(axis=1) if selected else np.zeros(k_tum)
    d_pair = np.zeros((k_tum, k_tum), dtype=np.float64)
    for idx in selected:
        diff = np.abs(g_hat[1:, idx][:, None] - g_hat[1:, idx][None, :])
        d_pair += diff

    remaining = set(range(m)) - set(selected)
    while len(selected) < budget and remaining:
        best_m, best_gain = None, -1e18
        for cand in sorted(remaining):
            g_col = g_hat[1:, cand]
            cov_term = (w_clone * np.log((1.0 + c_cov + g_col) / (1.0 + c_cov))).sum()
            pair_term = 0.0
            for a in range(k_tum):
                for b in range(a + 1, k_tum):
                    pair_term += w_clone[a] * w_clone[b] * np.log(
                        (1.0 + d_pair[a, b] + abs(g_col[a] - g_col[b])) / (1.0 + d_pair[a, b])
                    )
            gain = (cov_term + (0.35 / max(k_tum, 1)) * pair_term) * w_det[cand] + 0.15 * s_det[cand]
            if gain > best_gain:
                best_gain = float(gain)
                best_m = cand
        selected.append(int(best_m))
        remaining.remove(best_m)
        c_cov += g_hat[1:, best_m]
        d_pair += np.abs(g_hat[1:, best_m][:, None] - g_hat[1:, best_m][None, :])
    return selected
