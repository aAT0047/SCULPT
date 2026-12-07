"""Unit and integration test suite for SCULPT."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch

from sculpt import (
    SCULPTModel,
    SpatialObserved,
    load_observed_npz,
    load_pretrained_model,
    run_sculpt_ensemble,
)
from sculpt.likelihood import beta_binomial_log_prob as bb_lp

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_sparse_active_locus_exact_equivalence():
    """Active-locus sparse Beta-Binomial evaluation must match dense (N x M) sum to float precision."""
    rng = torch.Generator().manual_seed(123)
    total = torch.randint(0, 6, (48, 30), generator=rng).to(torch.float32)
    total[total < 4] = 0.0  # ~80% zeros, mimicking real spatial transcriptomics
    alt = (total * torch.rand((48, 30), generator=rng)).floor()
    prob = torch.rand((8, 48, 30), generator=rng).clamp(0.02, 0.98)

    dense_sum = bb_lp(alt[None], total[None], prob, concentration=40.0, sparse_active=False).sum(dim=(-1, -2))
    sparse_sum = bb_lp(alt[None], total[None], prob, concentration=40.0, sparse_active=True).sum(dim=(-1, -2))
    assert torch.allclose(dense_sum, sparse_sum, atol=1e-4, rtol=1e-5)


def test_gene_column_permutation_invariance():
    """Frozen SCULPT predictions must be strictly invariant to arbitrary gene column permutations."""
    obs, _ = load_observed_npz(REPO_ROOT / "demo_data" / "b80_patient_910017.npz")
    model, st = load_pretrained_model(seed=42, device="cpu")

    p = obs.X_counts.shape[1]
    perm = torch.randperm(p, generator=torch.Generator().manual_seed(2026))
    inv_perm = torch.argsort(perm)
    vgi_perm = torch.where(obs.variant_gene_index >= 0, inv_perm[obs.variant_gene_index.clamp_min(0)], obs.variant_gene_index)
    obs_perm = replace(
        obs,
        X_counts=obs.X_counts[:, perm],
        gene_ids=[obs.gene_ids[i] for i in perm.tolist()] if obs.gene_ids else None,
        variant_gene_index=vgi_perm,
        cached_expr_pca=None,
        cached_expr_scalars=None,
        cached_locus_expr=None,
    )

    with torch.no_grad():
        y1 = model(obs, samples=8, seed=42, **st["inference"])
        y2 = model(obs_perm, samples=8, seed=42, **st["inference"])
    assert torch.allclose(y1["mean"], y2["mean"], atol=1e-5)
    assert torch.allclose(y1["candidate_weights"], y2["candidate_weights"], atol=1e-5)


def test_expression_free_modality_support():
    """SCULPT must natively handle expression-absent (X_counts=None) assays without architecture changes."""
    obs, _ = load_observed_npz(REPO_ROOT / "demo_data" / "b80_patient_910017.npz")
    obs_no_x = replace(
        obs,
        X_counts=None,
        gene_ids=None,
        variant_gene_index=None,
        cached_expr_pca=None,
        cached_expr_scalars=None,
        cached_locus_expr=None,
    ).validate()
    model, st = load_pretrained_model(seed=42, device="cpu")
    with torch.no_grad():
        out = model(obs_no_x, samples=8, seed=42, **st["inference"])
    assert out["has_expression"] is False
    assert out["mean"].shape == (obs.coords.shape[0], obs.rates.shape[1])
    assert torch.allclose(out["mean"].sum(dim=-1), torch.ones(obs.coords.shape[0]), atol=1e-5)


def test_truth_leakage_guard():
    """SpatialObserved.validate() must reject candidate trees containing ground-truth/oracle fields."""
    obs, _ = load_observed_npz(REPO_ROOT / "demo_data" / "b80_patient_910017.npz")
    poisoned_trees = [dict(obs.candidate_trees[0], true_topology=True)] + obs.candidate_trees[1:]
    bad_obs = replace(obs, candidate_trees=poisoned_trees)
    with pytest.raises(ValueError, match="forbidden"):
        bad_obs.validate()


def test_end_to_end_demo_accuracy():
    """3-seed frozen ensemble must reproduce expected B80 accuracy and cSCC bifurcating tree disambiguation."""
    obs_b80, extra_b80 = load_observed_npz(REPO_ROOT / "demo_data" / "b80_patient_910017.npz")
    res_b80 = run_sculpt_ensemble(obs_b80, device="cpu")
    dna_id_mae = float(np.abs(res_b80["clone_proportions"] - extra_b80["eval_true_pi"]).mean())
    assert dna_id_mae < 0.06

    obs_cscc, _ = load_observed_npz(REPO_ROOT / "demo_data" / "cscc_P4_rep1_split42.npz")
    res_cscc = run_sculpt_ensemble(obs_cscc, device="cpu")
    # Candidate index 1 is the true bifurcating phylogeny
    assert float(res_cscc["candidate_tree_posterior"][1]) > 0.99
