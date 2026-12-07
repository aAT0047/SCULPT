"""Observation-only spatial+bulk data containers and gene-order-invariant spectral features."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch


@dataclass
class SpatialObserved:
    """Strict observation-only multimodal input container for SCULPT.

    Conventions:
      - Clone index 0 is ALWAYS anchored to diploid normal tissue (Q[:, 0, :] == 0).
      - `X_counts` may be omitted (`None`) for expression-free targeted spatial assays (X = empty).
      - Ground-truth or oracle target fields are strictly rejected by `validate()`.
    """

    coords: torch.Tensor                               # (N, 2) float
    section_ids: torch.Tensor                          # (N,) long
    allele_alt: torch.Tensor                           # (N, M) float
    allele_total: torch.Tensor                         # (N, M) float
    rates: torch.Tensor                                # (L, C, M) expected somatic allele rates
    genotypes: torch.Tensor                            # (L, C, M) binary/fractional genotype indicators
    candidate_weights: torch.Tensor                    # (L,) normalized candidate tree prior weights
    candidate_trees: list[dict]                        # len L
    clone_ids: list[str]                               # len C (clone_ids[0] == 'normal')
    variant_ids: list[str]                             # len M
    bulk_alt: torch.Tensor                             # (R, M) float
    bulk_total: torch.Tensor                           # (R, M) float
    n_est: torch.Tensor                                # (N,) positive cell/nuclei count estimate
    X_counts: Optional[torch.Tensor] = None            # (N, P) float or None
    gene_ids: Optional[list[str]] = None               # len P or None
    variant_gene_index: Optional[torch.Tensor] = None  # (M,) long in [-1, P) or None
    cached_expr_pca: Optional[torch.Tensor] = None     # (N, D_pca)
    cached_expr_scalars: Optional[torch.Tensor] = None # (N, 4)
    cached_locus_expr: Optional[torch.Tensor] = None   # (M, 3)

    def validate(self) -> "SpatialObserved":
        n = int(self.coords.shape[0])
        if n < 1 or self.coords.shape != (n, 2) or self.section_ids.shape != (n,):
            raise ValueError("Invalid coords (N, 2) or section_ids (N,) shape")
        if self.allele_alt.ndim != 2 or self.allele_alt.shape[0] != n or self.allele_total.shape != self.allele_alt.shape:
            raise ValueError("Allele count matrices must be aligned with shape (N, M)")
        m = int(self.allele_alt.shape[1])
        l, c, mm = self.rates.shape
        if l < 1 or c < 2 or mm != m or self.genotypes.shape != (l, c, m):
            raise ValueError("Candidate/clone/variant dimensions must align as (L, C, M)")
        if self.bulk_alt.ndim != 2 or self.bulk_total.shape != self.bulk_alt.shape or self.bulk_alt.shape[1] != m:
            raise ValueError("Bulk allele counts require shape (R, M)")
        for name in ("allele_alt", "allele_total", "bulk_alt", "bulk_total"):
            v = getattr(self, name)
            if not torch.isfinite(v).all() or (v < 0).any():
                raise ValueError(f"{name} must be finite and nonnegative")
        if (self.allele_alt > self.allele_total).any() or (self.bulk_alt > self.bulk_total).any():
            raise ValueError("Variant ALT counts cannot exceed TOTAL coverage")
        if self.X_counts is not None:
            if self.X_counts.ndim != 2 or self.X_counts.shape[0] != n:
                raise ValueError("X_counts must have shape (N, P)")
            if not torch.isfinite(self.X_counts).all() or (self.X_counts < 0).any():
                raise ValueError("X_counts must be finite and nonnegative")
            p = int(self.X_counts.shape[1])
            if self.variant_gene_index is not None:
                if self.variant_gene_index.shape != (m,):
                    raise ValueError("variant_gene_index shape mismatch")
                if (self.variant_gene_index < -1).any() or (self.variant_gene_index >= p).any():
                    raise ValueError("variant_gene_index out of range [-1, P)")
        for values, size, name in ((self.clone_ids, c, "clone"), (self.variant_ids, m, "variant")):
            if len(values) != size or len(set(values)) != size:
                raise ValueError(f"Ordered {name} IDs must be unique and aligned")
        for v in (self.coords, self.rates, self.genotypes, self.n_est, self.candidate_weights):
            if not torch.isfinite(v).all():
                raise ValueError("Nonfinite observation tensor")
        if (self.rates < 0).any() or (self.rates > 1).any() or (self.genotypes < 0).any():
            raise ValueError("Invalid rates or genotypes")
        if not torch.equal(self.rates[:, 0], torch.zeros_like(self.rates[:, 0])):
            raise ValueError("Normal component must be anchored at index 0 with expected somatic rate Q=0")
        if self.n_est.shape != (n,) or (self.n_est <= 0).any():
            raise ValueError("n_est must be strictly positive of length N")
        if self.candidate_weights.shape != (l,) or (self.candidate_weights < 0).any() or not torch.isclose(
            self.candidate_weights.sum(), self.candidate_weights.new_tensor(1.0), atol=1e-4
        ):
            raise ValueError("candidate_weights must be nonnegative and sum to 1")
        if len(self.candidate_trees) != l:
            raise ValueError("candidate_trees count mismatch")
        for tree in self.candidate_trees:
            if tree.get("clone_ids") != self.clone_ids:
                raise ValueError("Candidate tree clone_ids mismatch")
            if any("true" in str(k).lower() or "oracle" in str(k).lower() for k in tree):
                raise ValueError("Ground-truth/oracle fields are strictly forbidden inside candidate_trees")
        return self

    def to(self, device, dtype: torch.dtype = torch.float32) -> "SpatialObserved":
        updates = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, torch.Tensor):
                updates[f.name] = val.to(device=device, dtype=dtype if val.is_floating_point() else val.dtype)
        return replace(self, **updates)


def compute_universal_expression_features(
    X_counts: Optional[torch.Tensor],
    variant_gene_index: Optional[torch.Tensor],
    n_spots: int,
    n_variants: int,
    pca_dim: int = 32,
    max_hvg: int = 500,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute gene-vocabulary-agnostic, gene-order-invariant HVG spectral features."""
    if X_counts is None or X_counts.numel() == 0 or float(X_counts.detach().sum()) <= 0.0:
        return (
            torch.zeros((n_spots, pca_dim), dtype=torch.float32),
            torch.zeros((n_spots, 4), dtype=torch.float32),
            torch.zeros((n_variants, 3), dtype=torch.float32),
        )

    X = X_counts.detach().cpu().to(torch.float64).numpy()
    n, p = X.shape
    lib = X.sum(axis=1, keepdims=True)
    logcpm = np.log1p(1e4 * X / np.maximum(lib, 1.0))

    locus_expr = np.zeros((n_variants, 3), dtype=np.float32)
    if variant_gene_index is not None:
        vgi = variant_gene_index.detach().cpu().numpy().astype(np.int64)
        valid = (vgi >= 0) & (vgi < p)
        if valid.any():
            cols = vgi[valid]
            host_log = logcpm[:, cols]
            host_raw = X[:, cols]
            locus_expr[valid, 0] = (host_log.mean(axis=0) / 5.0).astype(np.float32)
            locus_expr[valid, 1] = (host_raw > 0).mean(axis=0).astype(np.float32)
            locus_expr[valid, 2] = 1.0

    var = logcpm.var(axis=0)
    nonzero_var = np.flatnonzero(var > 1e-12)
    if len(nonzero_var) == 0:
        E_pca = np.zeros((n, pca_dim), dtype=np.float64)
    else:
        if len(nonzero_var) > max_hvg:
            top_idx = nonzero_var[np.argpartition(-var[nonzero_var], max_hvg)[:max_hvg]]
        else:
            top_idx = nonzero_var
        Z = logcpm[:, top_idx]
        mean = Z.mean(axis=0, keepdims=True)
        std = Z.std(axis=0, keepdims=True)
        Z = np.clip((Z - mean) / np.maximum(std, 1e-4), -5.0, 5.0)
        Z = Z - Z.mean(axis=0, keepdims=True)
        p_eff = max(1, Z.shape[1])

        if n <= 1024:
            G = (Z @ Z.T) / float(p_eff)
            G = 0.5 * (G + G.T)
            evals, evecs = np.linalg.eigh(G)
            order = np.argsort(evals)[::-1]
            k = min(pca_dim, n, p_eff)
            top_evals = np.maximum(evals[order[:k]], 0.0)
            U = evecs[:, order[:k]]
            sv = np.sqrt(top_evals)
        else:
            U_full, S_full, _ = np.linalg.svd(Z, full_matrices=False)
            k = min(pca_dim, U_full.shape[1])
            U = U_full[:, :k]
            sv = S_full[:k] / math.sqrt(float(p_eff))

        E_pca = np.zeros((n, pca_dim), dtype=np.float64)
        for j in range(k):
            if sv[j] <= 1e-8:
                continue
            u = U[:, j]
            max_abs = np.abs(u).max()
            near_max = np.abs(u) >= max_abs * (1.0 - 1e-6)
            s_val = u[near_max].sum()
            if abs(s_val) < 1e-10:
                s_val = (u**3).sum()
            sign = 1.0 if s_val >= 0.0 else -1.0
            E_pca[:, j] = sign * u * sv[j]

    rms = float(np.sqrt((E_pca**2).mean() + 1e-8))
    if rms > 1e-6:
        E_pca = E_pca / rms

    log_lib = np.log1p(lib[:, 0])
    z_lib = np.clip((log_lib - log_lib.mean()) / max(float(log_lib.std()), 1e-4), -4.0, 4.0)
    det_frac = (X > 0).mean(axis=1)
    z_det = np.clip((det_frac - det_frac.mean()) / max(float(det_frac.std()), 1e-4), -4.0, 4.0)
    pca_norm = np.sqrt((E_pca**2).mean(axis=1))
    has_expr = np.ones(n, dtype=np.float64)
    scalars = np.column_stack([z_lib, z_det, pca_norm, has_expr]).astype(np.float32)

    return (
        torch.from_numpy(E_pca.astype(np.float32)),
        torch.from_numpy(scalars),
        torch.from_numpy(locus_expr),
    )


def precompute_expression_cache(obs: SpatialObserved, pca_dim: int = 32, max_hvg: int = 500) -> SpatialObserved:
    n = int(obs.coords.shape[0])
    m = int(obs.allele_total.shape[1])
    pca, scalars, locus_expr = compute_universal_expression_features(
        obs.X_counts, obs.variant_gene_index, n, m, pca_dim=pca_dim, max_hvg=max_hvg
    )
    return replace(obs, cached_expr_pca=pca, cached_expr_scalars=scalars, cached_locus_expr=locus_expr)


def load_observed_npz(path: str | Path) -> tuple[SpatialObserved, dict]:
    """Load an observed spatial+bulk `.npz` bundle and any optional evaluation metadata."""
    with np.load(str(path), allow_pickle=True) as z:
        coords = torch.from_numpy(z["coords"].astype(np.float32))
        n = len(coords)
        sec = torch.from_numpy(z["section_ids"].astype(np.int64)) if "section_ids" in z else torch.zeros(n, dtype=torch.long)
        alt = torch.from_numpy(z["allele_alt"].astype(np.float32))
        tot = torch.from_numpy(z["allele_total"].astype(np.float32))
        rates = torch.from_numpy(z["rates"].astype(np.float32))
        geno = torch.from_numpy(z["genotypes"].astype(np.float32)) if "genotypes" in z else (rates > 0).to(torch.float32)
        cw = torch.from_numpy(z["candidate_weights"].astype(np.float32))
        cw = cw / cw.sum()
        trees_raw = z["candidate_trees"]
        if isinstance(trees_raw, np.ndarray) and trees_raw.ndim == 0:
            trees = json.loads(str(trees_raw.item()))
        elif isinstance(trees_raw, (str, bytes)):
            trees = json.loads(trees_raw)
        else:
            trees = [dict(t) for t in trees_raw.tolist()]
        clone_ids = [str(x) for x in z["clone_ids"].tolist()]
        variant_ids = [str(x) for x in z["variant_ids"].tolist()]
        bulk_alt = torch.from_numpy(z["bulk_alt"].astype(np.float32))
        bulk_tot = torch.from_numpy(z["bulk_total"].astype(np.float32))
        n_est = torch.from_numpy(z["n_est"].astype(np.float32)) if "n_est" in z else torch.ones(n, dtype=torch.float32)
        x_cnt = None
        if "X_counts" in z and z["X_counts"].size > 0:
            x_cnt = torch.from_numpy(z["X_counts"].astype(np.float32))
        gene_ids = [str(x) for x in z["gene_ids"].tolist()] if "gene_ids" in z and z["gene_ids"].size > 0 else None
        vgi = torch.from_numpy(z["variant_gene_index"].astype(np.int64)) if "variant_gene_index" in z and z["variant_gene_index"].size > 0 else None

        obs = SpatialObserved(
            coords=coords,
            section_ids=sec,
            allele_alt=alt,
            allele_total=tot,
            rates=rates,
            genotypes=geno,
            candidate_weights=cw,
            candidate_trees=trees,
            clone_ids=clone_ids,
            variant_ids=variant_ids,
            bulk_alt=bulk_alt,
            bulk_total=bulk_tot,
            n_est=n_est,
            X_counts=x_cnt,
            gene_ids=gene_ids,
            variant_gene_index=vgi,
        ).validate()

        extra = {}
        for k in ("eval_true_pi", "eval_true_tree_index", "test_alt", "test_total", "germline_loh_imbalance", "germline_loh_is_tumor"):
            if k in z:
                extra[k] = z[k].copy()
        return obs, extra
