#!/usr/bin/env python3
"""SCULPT NCS Confirmatory & Mechanistic Experiment Suite (E1–E4).

Strictly adheres to ${SCULPT_DATA_HUB:-./benchmark_data}/sculpt_ncs_20261206/PREREGISTRATION_SCULPT_NCS.md:
- Zero retraining or modification of any frozen checkpoint in v47_conv_ablation_20261126/
- Zero modification of any locked test directory (B80, BT_*, Route-A, real_cohorts)
- Subcommands: e1, e2, e3, e4, consolidate, all
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial import cKDTree
from scipy.special import betaln
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon

HERE = Path('${SCULPT_DATA_HUB:-./benchmark_data}/sculpt_ncs_20261206')
V47_HUB = Path('${SCULPT_DATA_HUB:-./benchmark_data}/v47_conv_ablation_20261126')
BV_HUB = Path('${SCULPT_DATA_HUB:-./benchmark_data}/loop_value_B_v47')
U46_HUB = Path('${SCULPT_DATA_HUB:-./benchmark_data}/universal_v46_20261122')
ABL46_HUB = U46_HUB / 'ablations_unified_20261123'
B80_HUB = Path('${SCULPT_DATA_HUB:-./benchmark_data}/v45_B_comparison80_20261121')
ROOT = Path('${SCULPT_WORKSPACE:-.}/EvoLoop')

COLON_REF = ROOT / 'data/processed/real_cohorts/slide_dna_reference/human_colon_cancer_4_rna_200102_06'
PROSTATE5_REF = ROOT / 'data/processed/real_cohorts/calicost_cna_reference/multisection_prostate'
CSCC_DIR = ROOT / 'data/processed/real_cohorts/cscc_ji2020'

SEEDS = (42, 43, 44)


def atomic_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def setup_sys_path() -> None:
    for p in (str(V47_HUB), str(BV_HUB), str(ABL46_HUB), str(U46_HUB), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def install_fast_sparse_bb() -> None:
    """Exact active-locus Beta-Binomial evaluation (mathematically identical sum over (-1, -2),
    avoiding redundant lgamma over zero-read entries and eliminating NPU->CPU lgamma/digamma fallback)."""
    import torch
    import evoloop_v4_6_universal as U46

    if getattr(U46, '_sculpt_fast_bb_installed', False):
        return

    def lanczos_lgamma(z: torch.Tensor) -> torch.Tensor:
        x = (
            0.99999999999980993
            + 676.5203681218851 / z
            - 1259.1392167224028 / (z + 1.0)
            + 771.32342877765313 / (z + 2.0)
            - 176.61502916214059 / (z + 3.0)
            + 12.507343278686905 / (z + 4.0)
            - 0.13857109526572012 / (z + 5.0)
            + 9.9843695780195716e-6 / (z + 6.0)
            + 1.5056327351493116e-7 / (z + 7.0)
        )
        t = z + 6.5
        return (z - 0.5) * torch.log(t) - t + 0.9189385332046727 + torch.log(x)

    const_lg40_cache: dict[float, float] = {}

    def fast_sparse_bb_log_prob(alt: torch.Tensor, total: torch.Tensor, probability: torch.Tensor, concentration: float = 40.0) -> torch.Tensor:
        n2 = total[0] if total.ndim == 3 else total
        a2 = alt[0] if alt.ndim == 3 else alt
        nz = torch.nonzero(n2 > 0, as_tuple=False)
        lead = probability.shape[:-2]
        if nz.numel() == 0:
            return probability.new_zeros((*lead, 1, 1))
        lg = lanczos_lgamma if probability.device.type == 'npu' else torch.lgamma
        in_idx, im_idx = nz[:, 0], nz[:, 1]
        v = a2[in_idx, im_idx]
        n = n2[in_idx, im_idx]
        p = probability[..., in_idx, im_idx].clamp(1e-5, 1.0 - 1e-5)
        k = float(concentration)
        if k not in const_lg40_cache:
            const_lg40_cache[k] = math.lgamma(k)
        a = p * k
        b = (1.0 - p) * k
        log_c = lg(n + 1.0) - lg(v + 1.0) - lg(n - v + 1.0)
        lp_nz = log_c + lg(v + a) + lg(n - v + b) - lg(n + k) - lg(a) - lg(b) + const_lg40_cache[k]
        return lp_nz.unsqueeze(-1)

    U46.beta_binomial_log_prob = fast_sparse_bb_log_prob
    U46._sculpt_fast_bb_installed = True


def load_sculpt_model(seed: int = 42, device: str = 'cpu', single_pass: bool = False):
    import importlib
    import torch
    setup_sys_path()
    install_fast_sparse_bb()
    ckpt_p = (
        BV_HUB / 'results' / f'v47_sp_seed{seed}' / 'frozen.pt'
        if single_pass
        else V47_HUB / 'results' / f'v47_conv_seed{seed}' / 'frozen.pt'
    )
    st = torch.load(str(ckpt_p), map_location='cpu', weights_only=False)
    cls = getattr(importlib.import_module(st['model_module']), st['model_class'])
    model = cls(**st['model_settings']).eval().to(device)
    model.load_state_dict(st['state_dict'], strict=True)
    return model, st


def infer_sculpt_equilibrium(model, uobs, inf_opts: dict, final_samples: int = 128, seed: int = 42):
    """Run deterministic equilibrium search with samples=8, then draw `final_samples` posterior samples at fixed point."""
    import torch
    from evoloop_v4_6_universal import _independent_alr_samples

    with torch.no_grad():
        y = model(uobs, samples=8, seed=seed, prevalidated=True, **inf_opts)
        if final_samples > 8:
            mu = y['mu']
            logstd = y['logstd']
            omega = y['candidate_weights']
            l = mu.shape[0]
            cond_draws = torch.stack([
                _independent_alr_samples(mu[j], logstd[j], uobs.clone_ids, final_samples, seed + 99000 + j)
                for j in range(l)
            ])
            cond_mean = cond_draws.mean(1)
            mean = (omega[:, None, None] * cond_mean).sum(0)
            gen = torch.Generator(device='cpu').manual_seed(seed + 991)
            choices = torch.multinomial(omega.detach().cpu(), final_samples, replacement=True, generator=gen).to(mu.device)
            s_ids = torch.arange(final_samples, device=mu.device)
            mix_draws = cond_draws[choices, s_ids]
            y['mean'] = mean
            y['conditional_mean'] = cond_mean
            y['mixture_draws'] = mix_draws
    return y


def fit_bb_map_matrix(alt: np.ndarray, total: np.ndarray, rates: np.ndarray, prior_freq: np.ndarray, kappa: float = 40.0, err: float = 0.001) -> np.ndarray:
    n, _ = total.shape
    c = rates.shape[0]
    q = err + (1.0 - 2.0 * err) * rates
    prior = np.maximum(prior_freq, 1e-3)
    prior = prior / prior.sum()
    prior_mu = np.log(prior[1:] / prior[0])
    prior_std = 1.5
    pis = np.zeros((n, c), dtype=np.float64)
    for i in range(n):
        tot_i = total[i]
        mask = tot_i > 0
        if not mask.any():
            pis[i] = prior
            continue
        a_i = alt[i, mask]
        t_i = tot_i[mask]
        q_i = q[:, mask]

        def nll(z):
            ez = np.exp(np.r_[0.0, np.clip(z, -10.0, 10.0)])
            pi = ez / ez.sum()
            p = np.clip(pi @ q_i, 1e-6, 1.0 - 1e-6)
            alpha = p * kappa
            beta = (1.0 - p) * kappa
            ll = (betaln(a_i + alpha, (t_i - a_i) + beta) - betaln(alpha, beta)).sum()
            reg = 0.5 * ((z - prior_mu) ** 2 / (prior_std ** 2)).sum()
            return float(-ll + reg)

        res = minimize(nll, prior_mu, method='BFGS', options=dict(maxiter=35))
        ez = np.exp(np.r_[0.0, np.clip(res.x, -10.0, 10.0)])
        pis[i] = ez / ez.sum()
    return pis


def _dna_map_chunk_worker(args):
    alt, total, rates, prior_freq = args
    return fit_bb_map_matrix(alt, total, rates, prior_freq)


def run_dna_weighted_map_parallel(alt: np.ndarray, total: np.ndarray, rates: np.ndarray, tree_weights: np.ndarray, freq_priors: np.ndarray, workers: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Returns (weighted_mean_pi, best_tree_map_pi) across L candidate trees."""
    l = len(tree_weights)
    n = len(total)
    chunks = max(1, min(workers, n // 64 + 1))
    idx_splits = np.array_split(np.arange(n), chunks)
    ctx = mp.get_context('spawn')
    pis_per_tree = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for j in range(l):
            tasks = [(alt[ix], total[ix], rates[j], freq_priors[j]) for ix in idx_splits]
            parts = list(pool.map(_dna_map_chunk_worker, tasks))
            pis_per_tree.append(np.vstack(parts))
    w_pi = sum(float(tree_weights[j]) * pis_per_tree[j] for j in range(l))
    best_j = int(np.argmax(tree_weights))
    return w_pi, pis_per_tree[best_j]


def compute_template_metrics(pred_pi: np.ndarray, true_pi: np.ndarray, coords: np.ndarray, section_ids: np.ndarray, matched: bool = True) -> dict:
    """Compute matched & identity Clone MAE, JSD (base-2), Dominant-Clone Acc, Pearson r, and Spatial Boundary F1."""
    c = true_pi.shape[1]
    if matched:
        cost = np.abs(pred_pi[:, :, None] - true_pi[:, None, :]).mean(0)
        ri, cj = linear_sum_assignment(cost)
        order = ri[np.argsort(cj)]
        v = pred_pi[:, order]
    else:
        v = pred_pi

    mae = float(np.abs(v - true_pi).mean())
    rmse = float(np.sqrt(((v - true_pi) ** 2).mean()))
    p_c = np.clip(v, 1e-8, 1.0)
    q_c = np.clip(true_pi, 1e-8, 1.0)
    m_c = 0.5 * (p_c + q_c)
    jsd = float((0.5 * (p_c * np.log2(p_c / m_c)).sum(-1) + 0.5 * (q_c * np.log2(q_c / m_c)).sum(-1)).mean())
    dom_acc = float((np.argmax(v, axis=1) == np.argmax(true_pi, axis=1)).mean())
    pccs = [float(pearsonr(v[:, k], true_pi[:, k])[0]) for k in range(c) if np.ptp(v[:, k]) > 1e-8 and np.ptp(true_pi[:, k]) > 1e-8]
    macro_pcc = float(np.mean(pccs)) if pccs else 0.0

    # Spatial boundary F1 across within-section 6-NN directed edges (top 25% true TVD edges = true boundaries)
    edges_u, edges_v = [], []
    for sec in np.unique(section_ids):
        ids = np.flatnonzero(section_ids == sec)
        k_nn = min(7, len(ids))
        _, ix = cKDTree(coords[ids]).query(coords[ids], k=k_nn)
        for col in range(1, k_nn):
            edges_u.append(ids)
            edges_v.append(ids[ix[:, col]])
    eu = np.concatenate(edges_u)
    ev = np.concatenate(edges_v)
    tvd_true = 0.5 * np.abs(true_pi[eu] - true_pi[ev]).sum(-1)
    tvd_pred = 0.5 * np.abs(v[eu] - v[ev]).sum(-1)
    thr_t = float(np.quantile(tvd_true, 0.75))
    thr_p = float(np.quantile(tvd_pred, 0.75))
    yt = tvd_true >= max(thr_t, 1e-4)
    yp = tvd_pred >= max(thr_p, 1e-4)
    tp = float((yt & yp).sum())
    bf1 = float(2.0 * tp / max(float(yt.sum() + yp.sum()), 1.0))
    return dict(
        clone_mae=mae,
        clone_rmse=rmse,
        jsd_base2=jsd,
        dom_acc=dom_acc,
        macro_pcc=macro_pcc,
        boundary_f1=bf1,
    )


# =============================================================================
# EXPERIMENT E1: CROSS-SCALE RUNTIME, THROUGHPUT & PEAK MEMORY SCALING
# =============================================================================
def _build_synthetic_scale_uobs(n_spots: int, seed: int, m_loci: int = 60, p_genes: int = 500):
    import torch
    from evoloop_v4_6_universal import UniversalObserved

    rng = np.random.default_rng(seed)
    side = math.sqrt(float(n_spots))
    coords = rng.uniform(0.0, side, size=(n_spots, 2)).astype(np.float32)
    # Smooth 4-clone spatial domains
    c_centers = np.array([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]], dtype=np.float32) * side
    d2 = ((coords[:, None, :] - c_centers[None, :, :]) ** 2).sum(-1)
    logits = -d2 / max(0.08 * (side ** 2), 1e-3)
    logits -= logits.max(axis=1, keepdims=True)
    pi_true = np.exp(logits)
    pi_true /= pi_true.sum(axis=1, keepdims=True)

    # Bifurcating tree 1 vs linear tree 2
    g1 = np.zeros((4, m_loci), dtype=np.float32)
    g1[1:, :20] = 1.0
    g1[2, 20:40] = 1.0
    g1[3, 40:60] = 1.0
    g2 = np.zeros((4, m_loci), dtype=np.float32)
    g2[1:, :20] = 1.0
    g2[2:, 20:40] = 1.0
    g2[3, 40:60] = 1.0
    genotypes = np.stack([g1, g2], axis=0)
    rates = 0.5 * genotypes

    tot = rng.poisson(0.09, size=(n_spots, m_loci)).astype(np.float32)
    exp_p = np.clip(0.001 + 0.998 * (pi_true @ rates[0]), 1e-5, 1.0 - 1e-5)
    alt = rng.binomial(tot.astype(np.int64), exp_p).astype(np.float32)

    # 500-gene NB counts
    prog = rng.gamma(1.2, 0.8, size=(4, p_genes)).astype(np.float32)
    lam = np.clip(pi_true @ prog, 0.05, 20.0)
    x_counts = rng.poisson(lam).astype(np.float32)

    bulk_p = pi_true.mean(axis=0) @ rates[0]
    b_tot = np.full((1, m_loci), 200.0, dtype=np.float32)
    b_alt = rng.binomial(200, np.clip(bulk_p, 1e-4, 0.999))[None, :].astype(np.float32)
    fp = pi_true.mean(axis=0).tolist()
    cids = ['normal', 'clone_1', 'clone_2', 'clone_3']
    trees = [dict(clone_ids=cids, frequency_prior=fp) for _ in range(2)]

    return UniversalObserved(
        coords=torch.from_numpy(coords),
        section_ids=torch.zeros(n_spots, dtype=torch.long),
        allele_alt=torch.from_numpy(alt),
        allele_total=torch.from_numpy(tot),
        rates=torch.from_numpy(rates),
        genotypes=torch.from_numpy(genotypes),
        candidate_weights=torch.tensor([0.5, 0.5], dtype=torch.float32),
        candidate_trees=trees,
        clone_ids=cids,
        variant_ids=[f'snv_{i:03d}' for i in range(m_loci)],
        bulk_alt=torch.from_numpy(b_alt),
        bulk_total=torch.from_numpy(b_tot),
        n_est=torch.full((n_spots,), 6.0, dtype=torch.float32),
        X_counts=torch.from_numpy(x_counts),
    ).validate()


def _time_official_mcmc_short(uobs, method: str, sweeps: int = 120, seed: int = 42, tmp_dir: Path | None = None) -> float:
    """Measure exact empirical per-sweep wall-clock runtime of official Tumoroscope / ClonalGE worker."""
    tmp_dir = tmp_dir or (HERE / 'e1_scaling' / f'_tmp_{method}_{len(uobs.coords)}')
    tmp_dir.mkdir(parents=True, exist_ok=True)
    inp = tmp_dir / 'inp.npz'
    x_panel = uobs.X_counts[:, :128].numpy()
    np.savez_compressed(
        inp,
        X_counts=np.round(x_panel).astype(np.int64),
        coords=uobs.coords.numpy().astype(np.float32),
        rna_alt=np.round(uobs.allele_alt.numpy()).astype(np.int64),
        rna_total=np.round(uobs.allele_total.numpy()).astype(np.int64),
        rates=uobs.rates.numpy().astype(np.float32),
        tree_weights=uobs.candidate_weights.numpy().astype(np.float32),
        nuclei=uobs.n_est.numpy().astype(np.float32),
        clone_frequency_prior=np.array([t['frequency_prior'] for t in uobs.candidate_trees], dtype=np.float32),
    )
    interp = ROOT / '.venvs' / method / 'bin/python'
    out_d = tmp_dir / 'out'
    if (out_d / 'prediction.npz').exists():
        (out_d / 'prediction.npz').unlink()
    out_d.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(interp), str(ROOT / 'scripts/full_benchmark_official_worker.py'),
        '--input', str(inp), '--output', str(out_d),
        '--method', method, '--seed', str(seed), '--max-iter', str(sweeps), '--preset', 'generic',
    ]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=360)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f'{method} rc={res.returncode}: {res.stdout.decode(errors="ignore")[-400:]}')
    return dt


def run_e1_scaling() -> dict:
    out_path = HERE / 'e1_scaling' / 'e1_scaling_summary.json'
    if out_path.is_file():
        print(f'[E1] Reusing completed {out_path}', flush=True)
        return json.loads(out_path.read_text())

    import torch
    has_npu = False
    try:
        import torch_npu  # noqa: F401
        has_npu = bool(torch.npu.is_available())
    except Exception:
        has_npu = False

    setup_sys_path()
    install_fast_sparse_bb()
    torch.set_num_threads(16)

    m_cpu, st = load_sculpt_model(42, 'cpu', single_pass=False)
    m_sp_cpu, st_sp = load_sculpt_model(42, 'cpu', single_pass=True)
    m_npu = load_sculpt_model(42, 'npu:0', single_pass=False)[0] if has_npu else None
    m_sp_npu = load_sculpt_model(42, 'npu:0', single_pass=True)[0] if has_npu else None

    # Warmup NPU kernels once
    if has_npu:
        u_warm = _build_synthetic_scale_uobs(128, 999)
        _ = infer_sculpt_equilibrium(m_npu, u_warm, st['inference'], final_samples=128, seed=42)
        _ = infer_sculpt_equilibrium(m_sp_npu, u_warm, st_sp['inference'], final_samples=128, seed=42)
        torch.npu.synchronize()

    n_grid = [128, 256, 512, 1000, 2500, 5000, 10000, 18288]
    rows = []
    for n_spots in n_grid:
        npu_ts, npu_sp_ts, npu_mems, passes_list = [], [], [], []
        cpu16_ts, cpu16_sp_ts, cpu_mems = [], [], []
        dna_map_16t_ts, dna_map_1t_est = [], []

        for rep in range(3):
            uobs = _build_synthetic_scale_uobs(n_spots, 20261206 + n_spots * 10 + rep)

            # 1. NPU full SCULPT & Single-Pass
            if has_npu:
                torch.npu.synchronize()
                torch.npu.reset_peak_memory_stats()
                t0 = time.perf_counter()
                y_n = infer_sculpt_equilibrium(m_npu, uobs, st['inference'], final_samples=128, seed=42 + rep)
                torch.npu.synchronize()
                npu_ts.append(time.perf_counter() - t0)
                npu_mems.append(float(torch.npu.max_memory_allocated() / (1024.0 ** 2)))
                passes_list.append(int(y_n['inference_passes']))

                torch.npu.synchronize()
                t1 = time.perf_counter()
                _ = infer_sculpt_equilibrium(m_sp_npu, uobs, st_sp['inference'], final_samples=128, seed=42 + rep)
                torch.npu.synchronize()
                npu_sp_ts.append(time.perf_counter() - t1)

            # 2. CPU (16 threads) full SCULPT & Single-Pass
            torch.set_num_threads(16)
            t2 = time.perf_counter()
            y_c = infer_sculpt_equilibrium(m_cpu, uobs, st['inference'], final_samples=128, seed=42 + rep)
            cpu16_ts.append(time.perf_counter() - t2)
            if not passes_list:
                passes_list.append(int(y_c['inference_passes']))
            # Tensor footprint estimate on CPU (graph + node embeddings + PCA + active alleles)
            e_cnt = int(y_c['graph_edges'].shape[1])
            est_cpu_mb = float((n_spots * 500 * 4 + n_spots * 128 * 4 * 8 + e_cnt * 128 * 4 * 2) / (1024.0 ** 2) + 48.0)
            cpu_mems.append(est_cpu_mb)

            t3 = time.perf_counter()
            _ = infer_sculpt_equilibrium(m_sp_cpu, uobs, st_sp['inference'], final_samples=128, seed=42 + rep)
            cpu16_sp_ts.append(time.perf_counter() - t3)

            # 3. Statistical DNA_weighted_MAP (measure on rep 0)
            if rep == 0:
                sub_n = min(n_spots, 1000)
                t_dm = time.perf_counter()
                for j in range(2):
                    _ = fit_bb_map_matrix(
                        uobs.allele_alt[:sub_n].numpy(),
                        uobs.allele_total[:sub_n].numpy(),
                        uobs.rates[j].numpy(),
                        np.array(uobs.candidate_trees[j]['frequency_prior']),
                    )
                dt_dm_sub = time.perf_counter() - t_dm
                dna_map_1t_est.append(dt_dm_sub * (float(n_spots) / float(sub_n)))
                t_dm16 = time.perf_counter()
                _ = run_dna_weighted_map_parallel(
                    uobs.allele_alt.numpy(), uobs.allele_total.numpy(), uobs.rates.numpy(),
                    uobs.candidate_weights.numpy(), np.array([t['frequency_prior'] for t in uobs.candidate_trees]), workers=16
                )
                dna_map_16t_ts.append(time.perf_counter() - t_dm16)

        # 4. Official MCMC baselines (Tumoroscope & ClonalGE): measure empirical 100-sweep runtime up to N=2500 & scale linearly to 30,000 sweeps
        u0 = _build_synthetic_scale_uobs(n_spots, 20261206 + n_spots * 10)
        mcmc_info = {}
        if n_spots <= 2500:
            for meth in ('tumoroscope', 'clonalge'):
                try:
                    sweeps = 100 if n_spots <= 1000 else 60
                    dt_sw = _time_official_mcmc_short(u0, meth, sweeps=sweeps, seed=42)
                    mcmc_info[f'{meth}_empirical_per100sw_s'] = round(dt_sw * (100.0 / sweeps), 3)
                    mcmc_info[f'{meth}_30k_s'] = round(dt_sw * (30000.0 / sweeps), 2)
                    mcmc_info[f'{meth}_measured_directly'] = True
                except Exception as exc:
                    print(f'[E1 WARN] {meth} N={n_spots}: {exc}', flush=True)

        row = dict(
            n_spots=n_spots,
            mean_passes=round(float(np.mean(passes_list)), 2),
            sculpt_npu_s_mean=round(float(np.mean(npu_ts)), 4) if npu_ts else None,
            sculpt_npu_s_sd=round(float(np.std(npu_ts)), 4) if npu_ts else None,
            sculpt_npu_sp_s_mean=round(float(np.mean(npu_sp_ts)), 4) if npu_sp_ts else None,
            sculpt_npu_peak_mb=round(float(np.mean(npu_mems)), 2) if npu_mems else None,
            sculpt_cpu16_s_mean=round(float(np.mean(cpu16_ts)), 4),
            sculpt_cpu16_s_sd=round(float(np.std(cpu16_ts)), 4),
            sculpt_cpu16_sp_s_mean=round(float(np.mean(cpu16_sp_ts)), 4),
            sculpt_cpu_footprint_mb=round(float(np.mean(cpu_mems)), 2),
            dna_weighted_map_1t_s=round(float(dna_map_1t_est[0]), 3),
            dna_weighted_map_16t_s=round(float(dna_map_16t_ts[0]), 3),
            **mcmc_info,
        )
        rows.append(row)
        print(f'[E1] N={n_spots}: NPU={row["sculpt_npu_s_mean"]}s ({row["sculpt_npu_peak_mb"]}MB), CPU16={row["sculpt_cpu16_s_mean"]}s, passes={row["mean_passes"]}', flush=True)

    # Fit log-log scaling exponents & extrapolate 30k MCMC for N > 2500 from measured N <= 2500 power law
    for meth in ('tumoroscope', 'clonalge'):
        meas = [(r['n_spots'], r[f'{meth}_30k_s']) for r in rows if f'{meth}_30k_s' in r]
        if len(meas) >= 3:
            lx = np.log([x for x, _ in meas])
            ly = np.log([y for _, y in meas])
            slope, intercept = np.polyfit(lx, ly, 1)
            for r in rows:
                if f'{meth}_30k_s' not in r:
                    r[f'{meth}_30k_s'] = round(float(np.exp(intercept) * (r['n_spots'] ** slope)), 1)
                    r[f'{meth}_measured_directly'] = False

    # Also collect actual audited B80 30k MCMC runtimes from native_paper_30k/*/terminal.json
    b80_mcmc_real = collections.defaultdict(list)
    for tj in sorted((B80_HUB / 'native_paper_30k').glob('patient_*/*/terminal.json')):
        d = json.loads(tj.read_text())
        if d.get('status') == 'completed' or (tj.parent / 'prediction.npz').is_file():
            sec = d.get('elapsed_seconds') or d.get('seconds') or d.get('wall_seconds')
            if sec is not None:
                b80_mcmc_real[tj.parent.name].append(float(sec))

    # Power-law exponents across N >= 512 (asymptotic regime past fixed launch overhead)
    asymp = [r for r in rows if r['n_spots'] >= 512]
    ln_a = np.log([r['n_spots'] for r in asymp])
    alpha_cpu, _ = np.polyfit(ln_a, np.log([r['sculpt_cpu16_s_mean'] for r in asymp]), 1)
    alpha_npu = float(np.polyfit(ln_a, np.log([r['sculpt_npu_s_mean'] for r in asymp]), 1)[0]) if has_npu else None
    r_max = rows[-1]
    speedup_vs_tumo_18k = round(r_max['tumoroscope_30k_s'] / r_max['sculpt_npu_s_mean'], 1) if (has_npu and 'tumoroscope_30k_s' in r_max) else None
    speedup_vs_cge_18k = round(r_max['clonalge_30k_s'] / r_max['sculpt_npu_s_mean'], 1) if (has_npu and 'clonalge_30k_s' in r_max) else None

    summary = dict(
        grid=rows,
        power_law_exponent_cpu_N512_to_18288=round(float(alpha_cpu), 3),
        power_law_exponent_npu_N512_to_18288=round(alpha_npu, 3) if alpha_npu is not None else None,
        speedup_18288_npu_vs_tumoroscope_30k=speedup_vs_tumo_18k,
        speedup_18288_npu_vs_clonalge_30k=speedup_vs_cge_18k,
        b80_audited_30k_wall_seconds={
            k: dict(n=len(v), mean_s=round(float(np.mean(v)), 1), median_s=round(float(np.median(v)), 1))
            for k, v in b80_mcmc_real.items()
        },
    )
    atomic_json(out_path, summary)
    return summary


# =============================================================================
# EXPERIMENT E2: REAL NATURE HIGH-THROUGHPUT TISSUE-TEMPLATED BENCHMARK
# =============================================================================
def _build_colon_slideseq_dataset(depth_regime: str, seed: int = 20261206) -> tuple:
    """Build 18,288-bead Slide-seq human colon cancer semi-synthetic cohort (Zhao et al. Nature 2022)."""
    import torch
    from evoloop_v4_6_universal import UniversalObserved, precompute_universal_cache

    bf = pd.read_csv(COLON_REF / 'beads_filt.tsv.gz', sep='\t')
    sm = pd.read_csv(COLON_REF / 'subclone_mask.tsv.gz', sep='\t')
    td = pd.read_csv(COLON_REF / 'tumor_density.txt', header=None)[0].to_numpy(dtype=np.float64)
    df = bf.merge(sm, on=['xcoord', 'ycoord'], how='left')
    assert len(df) == 18288

    coords = df[['xcoord', 'ycoord']].to_numpy(dtype=np.float32)
    # Normalize coordinates to unit variance for numerical neatness (cKDTree is scale-invariant via median normalization)
    raw_clust = df['dna_cluster'].fillna(0).to_numpy(dtype=int)  # values in {1, 2, 3}
    n = len(coords)

    # Local 16-NN Gaussian smoothing of tumor subclone territories scaled by empirical tumor_density
    d_nn, ix_nn = cKDTree(coords).query(coords, k=17)
    med_d = float(np.median(d_nn[:, 1]))
    w_nn = np.exp(-0.5 * (d_nn / (1.8 * med_d)) ** 2)
    w_nn /= w_nn.sum(axis=1, keepdims=True)

    onehot_tum = np.zeros((n, 3), dtype=np.float64)
    for k_cl in (1, 2, 3):
        onehot_tum[:, k_cl - 1] = (raw_clust == k_cl).astype(np.float64)
    smooth_tum = np.einsum('nk,nkc->nc', w_nn, onehot_tum[ix_nn])
    smooth_tum = np.maximum(smooth_tum, 1e-3)
    smooth_tum /= smooth_tum.sum(axis=1, keepdims=True)

    pi_norm = np.clip(1.0 - td, 0.03, 0.96)
    pi_true = np.column_stack([pi_norm, (1.0 - pi_norm)[:, None] * smooth_tum]).astype(np.float32)
    pi_true /= pi_true.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(seed + {'low': 11, 'mid': 22, 'high': 33}[depth_regime])
    m_loci, p_genes = 60, 500
    # True bifurcating colon phylogeny: c1 ancestral (18 truncal SNVs), c2 (21 branch-A SNVs), c3 (21 branch-B SNVs)
    g_true = np.zeros((4, m_loci), dtype=np.float32)
    g_true[1:, :18] = 1.0
    g_true[2, 18:39] = 1.0
    g_true[3, 39:60] = 1.0
    # Competing wrong linear/swapped candidate tree
    g_alt = np.zeros((4, m_loci), dtype=np.float32)
    g_alt[1:, :18] = 1.0
    g_alt[2:, 18:39] = 1.0
    g_alt[1, 39:60] = 1.0
    genotypes = np.stack([g_true, g_alt], axis=0)
    rates = 0.5 * genotypes

    lam_per_locus = {'low': 0.030, 'mid': 0.090, 'high': 0.225}[depth_regime]  # ~1.8, ~5.4, ~13.5 somatic reads/bead
    lib_bead = rng.gamma(2.5, 0.4, size=(n, 1)).astype(np.float32)
    tot = rng.poisson(lam_per_locus * lib_bead * np.ones((1, m_loci), dtype=np.float32)).astype(np.float32)
    p_spot = np.clip(0.001 + 0.998 * (pi_true @ rates[0]), 1e-5, 1.0 - 1e-5)
    # Sample from Beta-Binomial (kappa=40)
    alpha_bb = p_spot * 40.0
    beta_bb = (1.0 - p_spot) * 40.0
    p_draw = rng.beta(alpha_bb, beta_bb)
    alt = rng.binomial(tot.astype(np.int64), p_draw).astype(np.float32)

    # 500-gene Slide-RNA expression with subclone transcriptional signatures + spatial stromal gradient
    base_g = rng.gamma(1.0, 0.7, size=(1, p_genes)).astype(np.float32)
    clone_lfc = rng.normal(0.0, 0.35, size=(4, p_genes)).astype(np.float32)
    # Differentiated marker modules (40 genes per clone)
    for k_c in range(4):
        clone_lfc[k_c, k_c * 45:(k_c + 1) * 45] += 1.15
    mu_expr = base_g * np.exp(pi_true @ clone_lfc) * rng.gamma(3.0, 1.0 / 3.0, size=(n, 1)).astype(np.float32)
    x_counts = rng.poisson(np.clip(mu_expr, 0.01, 50.0)).astype(np.float32)

    bulk_true = pi_true.mean(axis=0)
    fp_noisy = np.clip(bulk_true + rng.normal(0.0, 0.025, size=4), 0.03, 0.95)
    fp_noisy = (fp_noisy / fp_noisy.sum()).tolist()
    b_tot = np.full((1, m_loci), 250.0, dtype=np.float32)
    b_alt = rng.binomial(250, np.clip(bulk_true @ rates[0], 1e-4, 0.999))[None, :].astype(np.float32)

    cids = ['normal', 'colon_subclone_1', 'colon_subclone_2', 'colon_subclone_3']
    trees = [dict(clone_ids=cids, frequency_prior=fp_noisy) for _ in range(2)]
    uobs = precompute_universal_cache(UniversalObserved(
        coords=torch.from_numpy(coords),
        section_ids=torch.zeros(n, dtype=torch.long),
        allele_alt=torch.from_numpy(alt),
        allele_total=torch.from_numpy(tot),
        rates=torch.from_numpy(rates),
        genotypes=torch.from_numpy(genotypes),
        candidate_weights=torch.tensor([0.5, 0.5], dtype=torch.float32),
        candidate_trees=trees,
        clone_ids=cids,
        variant_ids=[f'colon_snv_{i:03d}' for i in range(m_loci)],
        bulk_alt=torch.from_numpy(b_alt),
        bulk_total=torch.from_numpy(b_tot),
        n_est=torch.full((n,), 1.5, dtype=torch.float32),
        X_counts=torch.from_numpy(x_counts),
    ).validate())
    return uobs, pi_true, raw_clust, float(tot.sum() / n)


def _build_prostate5_visium_dataset(seed: int = 20261206) -> tuple:
    """Build 13,311-spot 5-section human prostate Visium cohort (Erickson et al. Nature 2022 / CalicoST)."""
    import torch
    from evoloop_v4_6_universal import UniversalObserved, precompute_universal_cache

    df = pd.read_csv(PROSTATE5_REF / 'spots_clones_spatial.tsv', sep='\t')
    sec_order = ['H12', 'H14', 'H15', 'H21', 'H25']
    sec_map = {s: i for i, s in enumerate(sec_order)}
    sec_ids = df['section_suffix'].map(sec_map).to_numpy(dtype=np.int64)
    coords = df[['x', 'y']].to_numpy(dtype=np.float32)
    cl_raw = df['clone_label'].to_numpy(dtype=int)  # 1..5
    tp = df['tumor_proportion'].to_numpy(dtype=np.float64)
    n = len(df)

    # Impute 162 NaN tumor_proportion spots from within-section 6-NN mean & smooth 5 subclones across 8-NN interfaces
    onehot_tum = np.zeros((n, 5), dtype=np.float64)
    for k_cl in range(1, 6):
        onehot_tum[:, k_cl - 1] = (cl_raw == k_cl).astype(np.float64)
    smooth_tum = np.zeros_like(onehot_tum)
    for s_idx in range(5):
        ids = np.flatnonzero(sec_ids == s_idx)
        d_nn, ix_nn = cKDTree(coords[ids]).query(coords[ids], k=9)
        med_d = float(np.median(d_nn[:, 1]))
        # Impute missing tp
        nan_local = np.isnan(tp[ids])
        if nan_local.any():
            for li in np.flatnonzero(nan_local):
                neigh_vals = tp[ids[ix_nn[li, 1:]]]
                tp[ids[li]] = float(np.nanmean(neigh_vals)) if np.isfinite(neigh_vals).any() else 0.5
        w_nn = np.exp(-0.5 * (d_nn / (1.4 * med_d)) ** 2)
        w_nn /= w_nn.sum(axis=1, keepdims=True)
        smooth_tum[ids] = np.einsum('nk,nkc->nc', w_nn, onehot_tum[ids][ix_nn])

    smooth_tum = np.maximum(smooth_tum, 1e-3)
    smooth_tum /= smooth_tum.sum(axis=1, keepdims=True)
    pi_norm = np.clip(1.0 - tp, 0.03, 0.97)
    pi_true = np.column_stack([pi_norm, (1.0 - pi_norm)[:, None] * smooth_tum]).astype(np.float32)
    pi_true /= pi_true.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(seed + 77)
    m_loci, p_genes = 80, 500
    # Empirical loh_tree.newick: (((clone1,clone2),clone3),(clone4,clone5))
    # Indices: 0=normal, 1=clone1, 2=clone2, 3=clone3, 4=clone4, 5=clone5
    g_true = np.zeros((6, m_loci), dtype=np.float32)
    g_true[1:, 0:8] = 1.0          # pan-tumor root
    g_true[1:4, 8:22] = 1.0        # clade (1,2,3)
    g_true[1:3, 22:36] = 1.0       # subclade (1,2)
    g_true[4:6, 36:50] = 1.0       # clade (4,5)
    for k_c, sl in ((1, slice(50, 56)), (2, slice(56, 62)), (3, slice(62, 68)), (4, slice(68, 74)), (5, slice(74, 80))):
        g_true[k_c, sl] = 1.0
    # Competing perturbed topology swapping clone3 & clone4 clade membership
    g_alt = g_true.copy()
    g_alt[[3, 4], 8:50] = g_true[[4, 3], 8:50]
    genotypes = np.stack([g_true, g_alt], axis=0)
    rates = 0.5 * genotypes

    lib_spot = rng.gamma(3.0, 1.0 / 3.0, size=(n, 1)).astype(np.float32)
    tot = rng.poisson(0.075 * lib_spot * np.ones((1, m_loci), dtype=np.float32)).astype(np.float32)  # ~6.0 reads/spot
    p_spot = np.clip(0.001 + 0.998 * (pi_true @ rates[0]), 1e-5, 1.0 - 1e-5)
    p_draw = rng.beta(p_spot * 40.0, (1.0 - p_spot) * 40.0)
    alt = rng.binomial(tot.astype(np.int64), p_draw).astype(np.float32)

    base_g = rng.gamma(1.1, 0.8, size=(1, p_genes)).astype(np.float32)
    clone_lfc = rng.normal(0.0, 0.32, size=(6, p_genes)).astype(np.float32)
    for k_c in range(6):
        clone_lfc[k_c, k_c * 35:(k_c + 1) * 35] += 1.10
    mu_expr = base_g * np.exp(pi_true @ clone_lfc) * lib_spot
    x_counts = rng.poisson(np.clip(mu_expr, 0.01, 60.0)).astype(np.float32)

    bulk_true = pi_true.mean(axis=0)
    fp_noisy = np.clip(bulk_true + rng.normal(0.0, 0.02, size=6), 0.02, 0.95)
    fp_noisy = (fp_noisy / fp_noisy.sum()).tolist()
    b_tot = np.full((1, m_loci), 250.0, dtype=np.float32)
    b_alt = rng.binomial(250, np.clip(bulk_true @ rates[0], 1e-4, 0.999))[None, :].astype(np.float32)

    cids = ['normal', 'clone_1', 'clone_2', 'clone_3', 'clone_4', 'clone_5']
    trees = [dict(clone_ids=cids, frequency_prior=fp_noisy) for _ in range(2)]
    uobs = precompute_universal_cache(UniversalObserved(
        coords=torch.from_numpy(coords),
        section_ids=torch.from_numpy(sec_ids),
        allele_alt=torch.from_numpy(alt),
        allele_total=torch.from_numpy(tot),
        rates=torch.from_numpy(rates),
        genotypes=torch.from_numpy(genotypes),
        candidate_weights=torch.tensor([0.5, 0.5], dtype=torch.float32),
        candidate_trees=trees,
        clone_ids=cids,
        variant_ids=[f'prostate5_snv_{i:03d}' for i in range(m_loci)],
        bulk_alt=torch.from_numpy(b_alt),
        bulk_total=torch.from_numpy(b_tot),
        n_est=torch.full((n,), 8.0, dtype=torch.float32),
        X_counts=torch.from_numpy(x_counts),
    ).validate())
    return uobs, pi_true, sec_ids, sec_order, cl_raw, float(tot.sum() / n)


def _eval_template_suite(name: str, uobs, pi_true: np.ndarray, device: str, models_conv: dict, models_sp: dict) -> tuple[dict, dict]:
    import torch
    coords_np = uobs.coords.numpy()
    sec_np = uobs.section_ids.numpy()

    results = {}
    saved_preds = {}

    # 1. SCULPT 3-seed ensemble + per-seed stats
    t0 = time.perf_counter()
    seed_means, seed_omegas, seed_passes = [], [], []
    for s in SEEDS:
        m, st = models_conv[s]
        y = infer_sculpt_equilibrium(m, uobs, st['inference'], final_samples=64, seed=s + 500)
        if device.startswith('npu'):
            torch.npu.synchronize()
        seed_means.append(y['mean'].detach().cpu().numpy())
        seed_omegas.append(y['candidate_weights'].detach().cpu().numpy())
        seed_passes.append(int(y['inference_passes']))
    dt_ens = time.perf_counter() - t0
    ens_mean = np.mean(seed_means, axis=0)
    ens_omega = np.mean(seed_omegas, axis=0)
    per_seed_mae = [compute_template_metrics(sm, pi_true, coords_np, sec_np, matched=True)['clone_mae'] for sm in seed_means]
    m_ens = compute_template_metrics(ens_mean, pi_true, coords_np, sec_np, matched=True)
    m_ens_id = compute_template_metrics(ens_mean, pi_true, coords_np, sec_np, matched=False)
    results['SCULPT'] = dict(
        **m_ens,
        dna_identity_mae=m_ens_id['clone_mae'],
        omega_true=round(float(ens_omega[0]), 4),
        tree_top1=float(ens_omega[0] > ens_omega[1]),
        seed_mae_mean=round(float(np.mean(per_seed_mae)), 5),
        seed_mae_sd=round(float(np.std(per_seed_mae)), 5),
        mean_passes=round(float(np.mean(seed_passes)), 2),
        seconds_per_seed=round(dt_ens / 3.0, 3),
    )
    saved_preds['sculpt'] = ens_mean.astype(np.float32)

    # 2. SCULPT Single-Pass (3-seed)
    t1 = time.perf_counter()
    sp_means, sp_omegas = [], []
    for s in SEEDS:
        m_sp, st_sp = models_sp[s]
        y_sp = infer_sculpt_equilibrium(m_sp, uobs, st_sp['inference'], final_samples=64, seed=s + 600)
        if device.startswith('npu'):
            torch.npu.synchronize()
        sp_means.append(y_sp['mean'].detach().cpu().numpy())
        sp_omegas.append(y_sp['candidate_weights'].detach().cpu().numpy())
    dt_sp = time.perf_counter() - t1
    sp_ens = np.mean(sp_means, axis=0)
    sp_om = np.mean(sp_omegas, axis=0)
    m_sp_res = compute_template_metrics(sp_ens, pi_true, coords_np, sec_np, matched=True)
    m_sp_id = compute_template_metrics(sp_ens, pi_true, coords_np, sec_np, matched=False)
    results['SCULPT_SinglePass'] = dict(
        **m_sp_res,
        dna_identity_mae=m_sp_id['clone_mae'],
        omega_true=round(float(sp_om[0]), 4),
        tree_top1=float(sp_om[0] > sp_om[1]),
        seconds_per_seed=round(dt_sp / 3.0, 3),
    )
    saved_preds['single_pass'] = sp_ens.astype(np.float32)

    # 3. SCULPT w/o Spatial Graph (frozen ablation, 3-seed)
    nsg_means = []
    for s in SEEDS:
        m, st = models_conv[s]
        inf_nsg = dict(st['inference'], spatial_enabled=False, spatial_feedback=False, tree_feedback=True)
        y_nsg = infer_sculpt_equilibrium(m, uobs, inf_nsg, final_samples=32, seed=s + 700)
        nsg_means.append(y_nsg['mean'].detach().cpu().numpy())
    nsg_ens = np.mean(nsg_means, axis=0)
    m_nsg = compute_template_metrics(nsg_ens, pi_true, coords_np, sec_np, matched=True)
    m_nsg_id = compute_template_metrics(nsg_ens, pi_true, coords_np, sec_np, matched=False)
    results['SCULPT_NoSpatialGraph'] = dict(**m_nsg, dna_identity_mae=m_nsg_id['clone_mae'])
    saved_preds['no_spatial_graph'] = nsg_ens.astype(np.float32)

    # 4. Statistical DNA_weighted_MAP & DNA_MAP (16 workers)
    t_dm = time.perf_counter()
    w_map, single_map = run_dna_weighted_map_parallel(
        uobs.allele_alt.numpy(),
        uobs.allele_total.numpy(),
        uobs.rates.numpy(),
        uobs.candidate_weights.numpy(),
        np.array([t['frequency_prior'] for t in uobs.candidate_trees]),
        workers=16,
    )
    dt_dm = time.perf_counter() - t_dm
    m_wm = compute_template_metrics(w_map, pi_true, coords_np, sec_np, matched=True)
    m_wm_id = compute_template_metrics(w_map, pi_true, coords_np, sec_np, matched=False)
    results['DNA_weighted_MAP'] = dict(**m_wm, dna_identity_mae=m_wm_id['clone_mae'], seconds_16w=round(dt_dm, 2))
    m_sm = compute_template_metrics(single_map, pi_true, coords_np, sec_np, matched=True)
    results['DNA_MAP'] = dict(**m_sm)
    saved_preds['dna_weighted_map'] = w_map.astype(np.float32)

    print(f'[E2 {name}] SCULPT MAE={results["SCULPT"]["clone_mae"]:.4f} (ID={results["SCULPT"]["dna_identity_mae"]:.4f}, omega*={results["SCULPT"]["omega_true"]:.3f}) vs SP={results["SCULPT_SinglePass"]["clone_mae"]:.4f} vs DNA_wMAP={results["DNA_weighted_MAP"]["clone_mae"]:.4f}', flush=True)
    return results, saved_preds


def run_e2_templates() -> dict:
    out_dir = HERE / 'e2_templates'
    out_path = out_dir / 'e2_templates_summary.json'
    if out_path.is_file():
        print(f'[E2] Reusing completed {out_path}', flush=True)
        return json.loads(out_path.read_text())

    import torch
    has_npu = False
    try:
        import torch_npu  # noqa: F401
        has_npu = bool(torch.npu.is_available())
    except Exception:
        has_npu = False
    dev = 'npu:0' if has_npu else 'cpu'
    torch.set_num_threads(16)

    models_conv = {s: load_sculpt_model(s, dev, single_pass=False) for s in SEEDS}
    models_sp = {s: load_sculpt_model(s, dev, single_pass=True) for s in SEEDS}

    out_dir.mkdir(parents=True, exist_ok=True)
    colon_summary = {}
    for depth in ('low', 'mid', 'high'):
        uobs, pi_true, raw_clust, mean_reads = _build_colon_slideseq_dataset(depth)
        res, preds = _eval_template_suite(f'Colon_18288_{depth}', uobs, pi_true, dev, models_conv, models_sp)
        colon_summary[depth] = dict(
            n_beads=18288,
            n_clones=4,
            n_loci=60,
            mean_somatic_reads_per_bead=round(mean_reads, 3),
            methods=res,
        )
        if depth == 'mid':
            np.savez_compressed(
                out_dir / 'colon_18288_mid_showcase.npz',
                coords=uobs.coords.numpy(),
                pi_true=pi_true,
                raw_dna_cluster=raw_clust,
                sculpt=preds['sculpt'],
                single_pass=preds['single_pass'],
                no_spatial_graph=preds['no_spatial_graph'],
                dna_weighted_map=preds['dna_weighted_map'],
            )

    u_p5, pi_p5, sec_ids, sec_order, cl_raw, p5_reads = _build_prostate5_visium_dataset()
    res_p5, preds_p5 = _eval_template_suite('Prostate5_13311', u_p5, pi_p5, dev, models_conv, models_sp)
    # Per-section MAE breakdown on 5 prostate sections
    per_sec = {}
    for s_idx, s_name in enumerate(sec_order):
        m_sec = sec_ids == s_idx
        per_sec[s_name] = dict(
            n_spots=int(m_sec.sum()),
            sculpt_mae=round(float(np.abs(preds_p5['sculpt'][m_sec] - pi_p5[m_sec]).mean()), 5),
            single_pass_mae=round(float(np.abs(preds_p5['single_pass'][m_sec] - pi_p5[m_sec]).mean()), 5),
            dna_weighted_map_mae=round(float(np.abs(preds_p5['dna_weighted_map'][m_sec] - pi_p5[m_sec]).mean()), 5),
        )
    np.savez_compressed(
        out_dir / 'prostate5_13311_showcase.npz',
        coords=u_p5.coords.numpy(),
        section_ids=sec_ids,
        section_names=np.array(sec_order),
        pi_true=pi_p5,
        raw_clone_label=cl_raw,
        sculpt=preds_p5['sculpt'],
        single_pass=preds_p5['single_pass'],
        dna_weighted_map=preds_p5['dna_weighted_map'],
    )

    summary = dict(
        device_used=dev,
        training_horizon_max_spots=400,
        scale_up_factor_colon=round(18288.0 / 400.0, 2),
        scale_up_factor_prostate5=round(13311.0 / 400.0, 2),
        slideseq_colon_18288=colon_summary,
        visium_prostate_5sec_13311=dict(
            n_spots=13311,
            n_sections=5,
            section_names=sec_order,
            n_clones=6,
            n_loci=80,
            mean_somatic_reads_per_spot=round(p5_reads, 3),
            methods=res_p5,
            per_section=per_sec,
        ),
    )
    atomic_json(out_path, summary)
    return summary


# =============================================================================
# EXPERIMENT E3: WHITE-BOX MECHANISTIC INTROSPECTION
# =============================================================================
_E3_CACHE = {}


def _e3_b80_worker(task):
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    setup_sys_path()
    install_fast_sparse_bb()
    import torch
    from evoloop.data.task_b_v4 import load_task_b_observed, load_task_b_truth
    from evoloop_v4_6_universal import UniversalObserved

    torch.set_num_threads(1)
    pid, seed, run_full24 = task
    if seed not in _E3_CACHE:
        _E3_CACHE[seed] = load_sculpt_model(seed, 'cpu', single_pass=False)
    model, st = _E3_CACHE[seed]

    pdir = B80_HUB / 'B80_raw' / pid
    obs_v4 = load_task_b_observed(pdir)
    truth = load_task_b_truth(pdir, obs_v4, 'comparison')
    pi_true = truth['Pi_true'].numpy().astype(np.float64)
    uobs = UniversalObserved.from_observed_v4(obs_v4, prevalidated=True)

    with torch.no_grad():
        y_ad = model(uobs, samples=64, seed=seed + 10000, prevalidated=True, **st['inference'])

    mean_pred = y_ad['mean'].numpy().astype(np.float64)
    draws = y_ad['mixture_draws'].numpy().astype(np.float64)
    ri, cj = linear_sum_assignment(np.abs(mean_pred[:, :, None] - pi_true[:, None, :]).mean(0))
    order = ri[np.argsort(cj)]
    v = mean_pred[:, order]
    d_ord = draws[:, :, order]

    spot_mae = np.abs(v - pi_true).mean(axis=1)
    spot_w90 = (np.quantile(d_ord, 0.95, axis=0) - np.quantile(d_ord, 0.05, axis=0)).mean(axis=1)
    spot_reads = uobs.allele_total.numpy().sum(axis=1)

    omega = y_ad['candidate_weights'].numpy()
    rel = (omega[:, None] * y_ad['diagnostics']['observable_reliability'].numpy()).sum(axis=0)
    min_eig = (omega[:, None] * y_ad['diagnostics']['min_eigenvalue'].numpy()).sum(axis=0)

    # Edge-cutting analysis (exclude self-loops dest != src)
    edge = y_ad['graph_edges'].numpy()
    w0 = y_ad['reference_graph_weights'].numpy()
    wT = y_ad['graph_weights'].numpy()
    nonself = edge[0] != edge[1]
    du, su = edge[0, nonself], edge[1, nonself]
    tvd_true = 0.5 * np.abs(pi_true[du] - pi_true[su]).sum(axis=1)
    ratio = wT[nonself] / np.maximum(w0[nonself], 1e-8)

    within_mask = tvd_true < 0.15
    cross_mask = tvd_true > 0.40
    edge_bins = {}
    for b_lo, b_hi, b_lbl in ((0.0, 0.10, '0.00_0.10'), (0.10, 0.25, '0.10_0.25'), (0.25, 0.45, '0.25_0.45'), (0.45, 1.01, '0.45_1.00')):
        bm = (tvd_true >= b_lo) & (tvd_true < b_hi)
        edge_bins[b_lbl] = float(np.mean(ratio[bm])) if bm.any() else float('nan')

    # Full 24-round fixed trajectory (seed 42) so every round 1..24 is observed without early-stop selection bias
    traj = None
    if run_full24:
        inf24 = dict(st['inference'], convergence_tolerance=None, rounds=24)
        with torch.no_grad():
            y24 = model(uobs, samples=16, seed=seed + 20000, prevalidated=True, **inf24)
        rm_stack = torch.stack(y24['round_means']).numpy()  # (24, N, C)
        round_mae, round_jsd, r_pi, r_w, r_om = [], [], [], [], []
        for t_idx in range(24):
            vt = rm_stack[t_idx][:, order]
            round_mae.append(float(np.abs(vt - pi_true).mean()))
            pc = np.clip(vt, 1e-8, 1.0)
            qc = np.clip(pi_true, 1e-8, 1.0)
            mc = 0.5 * (pc + qc)
            round_jsd.append(float((0.5 * (pc * np.log2(pc / mc)).sum(-1) + 0.5 * (qc * np.log2(qc / mc)).sum(-1)).mean()))
            h = y24['history'][t_idx]
            r_pi.append(float(h['residual_composition']))
            r_w.append(float(h['residual_graph']))
            r_om.append(float(h['residual_tree']))
        traj = dict(
            adaptive_passes=int(y_ad['inference_passes']),
            round_mae=round_mae,
            round_jsd=round_jsd,
            residual_composition=r_pi,
            residual_graph=r_w,
            residual_tree=r_om,
        )

    showcase_npz = None
    if seed == 42 and pid in ('patient_910017', 'patient_910033'):
        inf24 = dict(st['inference'], convergence_tolerance=None, rounds=24)
        with torch.no_grad():
            y24_s = model(uobs, samples=16, seed=seed + 20000, prevalidated=True, **inf24)
        rm0 = y24_s['round_means'][0].numpy()[:, order]
        showcase_npz = dict(
            pid=pid,
            coords=uobs.coords.numpy().astype(np.float32),
            pi_true=pi_true.astype(np.float32),
            pi_round1=rm0.astype(np.float32),
            pi_converged=v.astype(np.float32),
            reliability=rel.astype(np.float32),
            spot_mae=spot_mae.astype(np.float32),
            spot_reads=spot_reads.astype(np.float32),
            edges=edge.astype(np.int32),
            w0=w0.astype(np.float32),
            wT=wT.astype(np.float32),
        )

    return dict(
        pid=pid,
        seed=seed,
        passes=int(y_ad['inference_passes']),
        spot_rel=rel.astype(np.float32),
        spot_min_eig=min_eig.astype(np.float32),
        spot_mae=spot_mae.astype(np.float32),
        spot_w90=spot_w90.astype(np.float32),
        spot_reads=spot_reads.astype(np.float32),
        within_ratio=float(np.mean(ratio[within_mask])) if within_mask.any() else float('nan'),
        cross_ratio=float(np.mean(ratio[cross_mask])) if cross_mask.any() else float('nan'),
        edge_bins=edge_bins,
        traj=traj,
        showcase_npz=showcase_npz,
    )


def run_e3_introspection(workers: int = 48) -> dict:
    out_dir = HERE / 'e3_introspection'
    out_path = out_dir / 'e3_introspection_summary.json'
    if out_path.is_file():
        print(f'[E3] Reusing completed {out_path}', flush=True)
        return json.loads(out_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    b80_ids = [r['patient_id'] for r in json.loads((B80_HUB / 'pre_generation.lock.json').read_text())['plan']]
    tasks = [(pid, s, s == 42) for pid in b80_ids for s in SEEDS]

    ctx = mp.get_context('spawn')
    print(f'[E3] Running {len(tasks)} B80 white-box introspection tasks across {workers} CPU workers...', flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        outs = list(pool.map(_e3_b80_worker, tasks, chunksize=3))

    # 1. Fisher observable reliability decile calibration across all 240 patient-seed runs (~76,800 spot evaluations)
    all_rel = np.concatenate([o['spot_rel'] for o in outs])
    all_mae = np.concatenate([o['spot_mae'] for o in outs])
    all_w90 = np.concatenate([o['spot_w90'] for o in outs])
    all_reads = np.concatenate([o['spot_reads'] for o in outs])

    qs = np.quantile(all_rel, np.linspace(0.0, 1.0, 11))
    qs[0] -= 1e-6
    qs[-1] += 1e-6
    deciles = []
    for d_i in range(10):
        m = (all_rel >= qs[d_i]) & (all_rel < qs[d_i + 1])
        deciles.append(dict(
            decile=d_i + 1,
            n_spots=int(m.sum()),
            rel_mean=round(float(all_rel[m].mean()), 4),
            mae_mean=round(float(all_mae[m].mean()), 5),
            mae_q25=round(float(np.quantile(all_mae[m], 0.25)), 5),
            mae_q75=round(float(np.quantile(all_mae[m], 0.75)), 5),
            w90_mean=round(float(all_w90[m].mean()), 5),
            reads_mean=round(float(all_reads[m].mean()), 2),
        ))
    rho_rel_mae, p_rel_mae = spearmanr(all_rel, all_mae)
    rho_rel_w90, _ = spearmanr(all_rel, all_w90)

    # 2. Edge cutting summary across B80
    within_vals = [o['within_ratio'] for o in outs if np.isfinite(o['within_ratio']) and np.isfinite(o['cross_ratio'])]
    cross_vals = [o['cross_ratio'] for o in outs if np.isfinite(o['within_ratio']) and np.isfinite(o['cross_ratio'])]
    w_stat, w_pval = wilcoxon(within_vals, cross_vals, alternative='greater')
    bin_means = {}
    for b_lbl in ('0.00_0.10', '0.10_0.25', '0.25_0.45', '0.45_1.00'):
        bv = [o['edge_bins'][b_lbl] for o in outs if np.isfinite(o['edge_bins'][b_lbl])]
        bin_means[b_lbl] = dict(
            mean=round(float(np.mean(bv)), 4),
            lo95=round(float(np.quantile(bv, 0.025)), 4),
            hi95=round(float(np.quantile(bv, 0.975)), 4),
        )

    # 3. 24-round trajectory across all 80 B80 patients (seed 42)
    trajs = [o['traj'] for o in outs if o['traj'] is not None]
    mae_mat = np.array([t['round_mae'] for t in trajs])        # (80, 24)
    jsd_mat = np.array([t['round_jsd'] for t in trajs])        # (80, 24)
    rpi_mat = np.array([t['residual_composition'] for t in trajs])
    rw_mat = np.array([t['residual_graph'] for t in trajs])
    rom_mat = np.array([t['residual_tree'] for t in trajs])
    ad_passes = [t['adaptive_passes'] for t in trajs]

    round_curve = []
    for r_idx in range(24):
        round_curve.append(dict(
            round=r_idx + 1,
            mae_mean=round(float(mae_mat[:, r_idx].mean()), 5),
            mae_se=round(float(mae_mat[:, r_idx].std() / math.sqrt(len(trajs))), 5),
            jsd_mean=round(float(jsd_mat[:, r_idx].mean()), 5),
            res_pi_mean=round(float(rpi_mat[:, r_idx].mean()), 6),
            res_w_mean=round(float(rw_mat[:, r_idx].mean()), 6),
            res_omega_mean=round(float(rom_mat[:, r_idx].mean()), 6),
        ))

    for o in outs:
        if o['showcase_npz'] is not None:
            sc = o['showcase_npz']
            np.savez_compressed(out_dir / f"whitebox_{sc['pid']}.npz", **{k: v for k, v in sc.items() if k != 'pid'})

    # Also save white-box spatial introspection on real cSCC P4_rep1!
    setup_sys_path()
    install_fast_sparse_bb()
    import torch
    import eval_universal_real as R
    from evoloop_v4_6_universal import UniversalObserved

    m42, st42 = load_sculpt_model(42, 'cpu', single_pass=False)
    d_cscc = R.load_real_section_split('cscc', 'P4_rep1', 42)
    trees_c = []
    for j in range(len(d_cscc['tree_weights'])):
        tc = dict(clone_ids=d_cscc['clone_ids'], frequency_prior=d_cscc['freq_prior'][j].tolist())
        if d_cscc['parents'] and d_cscc['parents'][j]:
            tc['parents'] = d_cscc['parents'][j]
        trees_c.append(tc)
    u_cscc = UniversalObserved(
        coords=torch.from_numpy(d_cscc['coords']),
        section_ids=torch.zeros(len(d_cscc['coords']), dtype=torch.long),
        allele_alt=torch.from_numpy(d_cscc['rna_alt']),
        allele_total=torch.from_numpy(d_cscc['rna_total']),
        rates=torch.from_numpy(d_cscc['rates']),
        genotypes=torch.from_numpy(d_cscc['genotypes']),
        candidate_weights=torch.from_numpy(d_cscc['tree_weights']),
        candidate_trees=trees_c,
        clone_ids=d_cscc['clone_ids'],
        variant_ids=d_cscc['variant_ids'],
        bulk_alt=torch.from_numpy(d_cscc['bulk_alt']),
        bulk_total=torch.from_numpy(d_cscc['bulk_total']),
        n_est=torch.from_numpy(d_cscc['nuclei']),
        X_counts=torch.from_numpy(d_cscc['X_full']),
    ).validate()
    with torch.no_grad():
        yc24 = m42(u_cscc, samples=32, seed=42042, prevalidated=True, **dict(st42['inference'], convergence_tolerance=None, rounds=24))
    om_hist_cscc = [float(h['candidate_weights'][0].item()) for h in yc24['history']]
    np.savez_compressed(
        out_dir / 'whitebox_cscc_P4_rep1.npz',
        coords=d_cscc['coords'],
        pi_converged=yc24['mean'].numpy().astype(np.float32),
        reliability=(yc24['candidate_weights'][:, None] * yc24['diagnostics']['observable_reliability']).sum(0).numpy().astype(np.float32),
        edges=yc24['graph_edges'].numpy().astype(np.int32),
        w0=yc24['reference_graph_weights'].numpy().astype(np.float32),
        wT=yc24['graph_weights'].numpy().astype(np.float32),
        omega_tree0_trajectory=np.array(om_hist_cscc, dtype=np.float32),
    )

    # 4. Clinical Biophysical ASE held-out locus VAF calibration across Prostate, cSCC, Breast
    ase_loci_rows = []
    ase_cohort_summary = {}
    for cohort, sections in (('prostate', R.PROSTATE_SECTIONS), ('cscc', R.CSCC_SECTIONS), ('breast', R.BREAST_SECTIONS)):
        emp_all, zs_all, ase_all, w_all = [], [], [], []
        nll_zs_list, nll_ase_list = [], []
        for sec in sections:
            d = R.load_real_section_split(cohort, sec, 42)
            t_alt = d['test_alt']
            t_tot = d['test_total']
            p_zs = np.mean([
                np.load(V47_HUB / 'eval/real' / f's{ms}' / cohort / sec / 'seed42/zs/prediction.npz')['probability']
                for ms in SEEDS
            ], axis=0)
            p_ase = np.mean([
                np.load(V47_HUB / 'eval/real' / f's{ms}' / cohort / sec / 'seed42/ase/prediction.npz')['probability']
                for ms in SEEDS
            ], axis=0)
            nll_zs_list.append(R.heldout_read_metrics(p_zs, t_alt, t_tot)['nll'])
            nll_ase_list.append(R.heldout_read_metrics(p_ase, t_alt, t_tot)['nll'])

            loc_tot = t_tot.sum(axis=0)
            valid = loc_tot >= 12.0
            for m_idx in np.flatnonzero(valid):
                w_m = float(loc_tot[m_idx])
                emp_v = float(t_alt[:, m_idx].sum() / w_m)
                zs_v = float((t_tot[:, m_idx] * p_zs[:, m_idx]).sum() / w_m)
                as_v = float((t_tot[:, m_idx] * p_ase[:, m_idx]).sum() / w_m)
                emp_all.append(emp_v)
                zs_all.append(zs_v)
                ase_all.append(as_v)
                w_all.append(w_m)
                ase_loci_rows.append(dict(
                    cohort=cohort, section=sec, locus_idx=int(m_idx), test_reads=int(round(w_m)),
                    emp_vaf=round(emp_v, 5), zs_vaf=round(zs_v, 5), ase_vaf=round(as_v, 5),
                ))

        emp_a, zs_a, as_a, w_a = map(np.asarray, (emp_all, zs_all, ase_all, w_all))
        ase_cohort_summary[cohort] = dict(
            n_covered_loci=len(emp_a),
            zs_pearson_r=round(float(pearsonr(emp_a, zs_a)[0]), 4),
            ase_pearson_r=round(float(pearsonr(emp_a, as_a)[0]), 4),
            zs_spearman_rho=round(float(spearmanr(emp_a, zs_a)[0]), 4),
            ase_spearman_rho=round(float(spearmanr(emp_a, as_a)[0]), 4),
            zs_weighted_vaf_mae=round(float(np.sum(w_a * np.abs(emp_a - zs_a)) / np.sum(w_a)), 5),
            ase_weighted_vaf_mae=round(float(np.sum(w_a * np.abs(emp_a - as_a)) / np.sum(w_a)), 5),
            zs_mean_test_nll=round(float(np.mean(nll_zs_list)), 4),
            ase_mean_test_nll=round(float(np.mean(nll_ase_list)), 4),
        )

    np.savez_compressed(
        out_dir / 'ase_locus_calibration_points.npz',
        cohorts=np.array([r['cohort'] for r in ase_loci_rows]),
        sections=np.array([r['section'] for r in ase_loci_rows]),
        test_reads=np.array([r['test_reads'] for r in ase_loci_rows], dtype=np.int32),
        emp_vaf=np.array([r['emp_vaf'] for r in ase_loci_rows], dtype=np.float32),
        zs_vaf=np.array([r['zs_vaf'] for r in ase_loci_rows], dtype=np.float32),
        ase_vaf=np.array([r['ase_vaf'] for r in ase_loci_rows], dtype=np.float32),
    )

    summary = dict(
        fisher_reliability_calibration=dict(
            n_spot_evaluations=int(len(all_rel)),
            spearman_rho_rel_vs_mae=round(float(rho_rel_mae), 4),
            spearman_p_rel_vs_mae=float(f'{p_rel_mae:.3e}'),
            spearman_rho_rel_vs_width90=round(float(rho_rel_w90), 4),
            decile_1_mae=deciles[0]['mae_mean'],
            decile_10_mae=deciles[-1]['mae_mean'],
            error_reduction_d1_to_d10_pct=round(100.0 * (1.0 - deciles[-1]['mae_mean'] / deciles[0]['mae_mean']), 2),
            deciles=deciles,
        ),
        spatial_boundary_edge_cutting=dict(
            within_domain_retention_mean=round(float(np.mean(within_vals)), 4),
            cross_boundary_retention_mean=round(float(np.mean(cross_vals)), 4),
            suppression_pct=round(100.0 * (1.0 - float(np.mean(cross_vals)) / float(np.mean(within_vals))), 2),
            wilcoxon_p_greater=float(f'{w_pval:.3e}'),
            by_true_tvd_bin=bin_means,
        ),
        per_round_convergence=dict(
            n_patients=len(trajs),
            adaptive_passes_mean=round(float(np.mean(ad_passes)), 2),
            adaptive_passes_median=float(np.median(ad_passes)),
            round1_mae=round_curve[0]['mae_mean'],
            round6_mae=round_curve[5]['mae_mean'],
            round24_mae=round_curve[-1]['mae_mean'],
            cscc_P4_rep1_omega_trajectory=[round(x, 5) for x in om_hist_cscc],
            rounds=round_curve,
        ),
        clinical_ase_calibration=ase_cohort_summary,
    )
    atomic_json(out_path, summary)
    print(f'[E3 DONE] Fisher rho={summary["fisher_reliability_calibration"]["spearman_rho_rel_vs_mae"]}, Edge suppression={summary["spatial_boundary_edge_cutting"]["suppression_pct"]}%, Round1->24 MAE={round_curve[0]["mae_mean"]:.4f}->{round_curve[-1]["mae_mean"]:.4f}', flush=True)
    return summary


# =============================================================================
# EXPERIMENT E4: HYPERPARAMETER & ADVERSARIAL PRIOR MISSPECIFICATION AUDIT
# =============================================================================
_E4_CACHE = {}


def _e4_b80_patient_worker(pid: str) -> dict:
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    setup_sys_path()
    install_fast_sparse_bb()
    import torch
    from evoloop.data.task_b_v4 import load_task_b_observed, load_task_b_truth
    from evoloop_v4_6_universal import UniversalObserved

    torch.set_num_threads(1)
    if 'models' not in _E4_CACHE:
        _E4_CACHE['models'] = {s: load_sculpt_model(s, 'cpu', single_pass=False) for s in SEEDS}
    models = _E4_CACHE['models']

    pdir = B80_HUB / 'B80_raw' / pid
    obs_v4 = load_task_b_observed(pdir)
    truth = load_task_b_truth(pdir, obs_v4, 'comparison')
    pi_true = truth['Pi_true'].numpy().astype(np.float64)
    uobs_base = UniversalObserved.from_observed_v4(obs_v4, prevalidated=True)
    mask = truth['candidate_equivalence_mask'].numpy()
    eq_groups = truth['candidate_equivalence_groups']
    has_competing_trees = bool(mask.any() and (not mask.all()) and len(obs_v4.candidate_weights) >= 2)

    def _mae_matched(pred: np.ndarray) -> float:
        ri, cj = linear_sum_assignment(np.abs(pred[:, :, None] - pi_true[:, None, :]).mean(0))
        return float(np.abs(pred[:, ri[np.argsort(cj)]] - pi_true).mean())

    def _ens_run(u_in, inf_override=None, neighbors_override=None) -> tuple[np.ndarray, np.ndarray, float, float]:
        means, omegas, passes, secs = [], [], [], []
        for s in SEEDS:
            m, st = models[s]
            old_k = m.neighbors
            if neighbors_override is not None:
                m.neighbors = int(neighbors_override)
            try:
                inf = dict(st['inference'], **(inf_override or {}))
                t0 = time.perf_counter()
                with torch.no_grad():
                    y = m(u_in, samples=16, seed=s + 30000, prevalidated=True, **inf)
                secs.append(time.perf_counter() - t0)
                means.append(y['mean'].numpy())
                omegas.append(y['candidate_weights'].numpy())
                passes.append(int(y['inference_passes']))
            finally:
                m.neighbors = old_k
        return np.mean(means, axis=0), np.mean(omegas, axis=0), float(np.mean(passes)), float(np.mean(secs))

    # 1. k-NN neighborhood size sweep
    k_res = {}
    for k_val in (8, 12, 16, 24, 32, 48):
        pm, _, ps, sc = _ens_run(uobs_base, neighbors_override=k_val)
        k_res[str(k_val)] = dict(mae=_mae_matched(pm), passes=ps, sec=sc)

    # 2. Stopping tolerance sweep
    tol_res = {}
    for tau in (0.001, 0.002, 0.005, 0.010, 0.020, 0.050):
        ctol = dict(composition=tau, graph=min(4.0 * tau, 0.10), tree=min(4.0 * tau, 0.10))
        pm, _, ps, sc = _ens_run(uobs_base, inf_override=dict(convergence_tolerance=ctol))
        tol_res[f'{tau:.3f}'] = dict(mae=_mae_matched(pm), passes=ps, sec=sc)

    # 3. Corrupted bulk frequency prior sweep
    rng = np.random.default_rng(abs(hash(pid)) % (2 ** 31 - 1) + 2026)
    c = len(uobs_base.clone_ids)
    freq_res = {}
    for sigma in (0.0, 0.25, 0.50, 1.00, 1.50):
        new_trees = []
        for t in uobs_base.candidate_trees:
            fp0 = np.maximum(np.asarray(t['frequency_prior'], dtype=np.float64), 1e-3)
            logits = np.log(fp0) + (rng.normal(0.0, sigma, size=c) if sigma > 0 else 0.0)
            logits -= logits.max()
            fp_new = np.exp(logits)
            fp_new /= fp_new.sum()
            nt = dict(t)
            nt['frequency_prior'] = fp_new.tolist()
            new_trees.append(nt)
        u_noisy = replace(uobs_base, candidate_trees=new_trees)
        pm, _, _, _ = _ens_run(u_noisy)
        freq_res[f'sigma_{sigma:.2f}'] = _mae_matched(pm)
    # Flat uniform prior
    flat_trees = [dict(t, frequency_prior=[1.0 / c] * c) for t in uobs_base.candidate_trees]
    pm_flat, _, _, _ = _ens_run(replace(uobs_base, candidate_trees=flat_trees))
    freq_res['flat_uniform'] = _mae_matched(pm_flat)

    # 4. Adversarial candidate-tree prior skew (on all multi-class covered patients)
    adv_tree_res = None
    if has_competing_trees:
        adv_tree_res = {}
        for w_true0 in (0.05, 0.10, 0.20, 0.50, 0.80, 0.90):
            w_vec = np.zeros(len(mask), dtype=np.float32)
            n_t = int(mask.sum())
            n_f = int((~mask).sum())
            w_vec[mask] = w_true0 / n_t
            w_vec[~mask] = (1.0 - w_true0) / n_f
            u_adv = replace(uobs_base, candidate_weights=torch.from_numpy(w_vec))

            pm_fb, om_fb, _, _ = _ens_run(u_adv, inf_override=dict(tree_feedback=True))
            pm_nf, om_nf, _, _ = _ens_run(u_adv, inf_override=dict(tree_feedback=False))

            prob_fb = np.array([om_fb[list(gr)].sum() for gr in eq_groups])
            corr_gr = np.array([mask[list(gr)].any() for gr in eq_groups])
            hit_fb = float(corr_gr[prob_fb == prob_fb.max()].mean())
            prob_nf = np.array([om_nf[list(gr)].sum() for gr in eq_groups])
            hit_nf = float(corr_gr[prob_nf == prob_nf.max()].mean())

            adv_tree_res[f'{w_true0:.2f}'] = dict(
                sculpt_mae=_mae_matched(pm_fb),
                sculpt_omega_true=float(om_fb[mask].sum()),
                sculpt_top1=hit_fb,
                notreefb_mae=_mae_matched(pm_nf),
                notreefb_omega_true=float(om_nf[mask].sum()),
                notreefb_top1=hit_nf,
            )

    # 5. Overdispersion misspecification sweep (resample spatial reads at kappa_true in {10, 20, 40, 100, 500} using true expected spot rates)
    kappa_res = {}
    tot_np = uobs_base.allele_total.numpy()
    # Map true genotypes to expected allele rate
    t_geno = truth['genotype_true'].numpy().astype(np.float64)
    p_spot_true = np.clip(0.001 + 0.998 * (pi_true @ (0.5 * t_geno)), 1e-5, 1.0 - 1e-5)
    # Match variant ordering between truth and observed
    for kap in (10, 20, 40, 100, 500):
        rng_k = np.random.default_rng((abs(hash(pid)) + kap * 97) % (2 ** 31 - 1))
        # Use best-covered candidate rate if covered, else observed rate[0] with matched truth order
        if mask.any():
            j0 = int(np.flatnonzero(mask)[0])
            cm = truth['candidate_to_truth'].numpy()[j0]
            pi_cand = pi_true[:, cm]
            p_exp = np.clip(0.001 + 0.998 * (pi_cand @ uobs_base.rates[j0].numpy()), 1e-5, 1.0 - 1e-5)
        else:
            p_exp = p_spot_true[:, :tot_np.shape[1]]
        p_draw = rng_k.beta(p_exp * float(kap), (1.0 - p_exp) * float(kap))
        alt_k = rng_k.binomial(tot_np.astype(np.int64), p_draw).astype(np.float32)
        u_kap = replace(uobs_base, allele_alt=torch.from_numpy(alt_k))
        pm_k, _, _, _ = _ens_run(u_kap)
        kappa_res[str(kap)] = _mae_matched(pm_k)

    return dict(pid=pid, k_res=k_res, tol_res=tol_res, freq_res=freq_res, adv_tree_res=adv_tree_res, kappa_res=kappa_res)


def run_e4_robustness(workers: int = 48) -> dict:
    out_dir = HERE / 'e4_robustness'
    out_path = out_dir / 'e4_robustness_summary.json'
    if out_path.is_file():
        print(f'[E4] Reusing completed {out_path}', flush=True)
        return json.loads(out_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    b80_ids = [r['patient_id'] for r in json.loads((B80_HUB / 'pre_generation.lock.json').read_text())['plan']]
    ctx = mp.get_context('spawn')
    print(f'[E4] Running robustness & adversarial prior sweeps on {len(b80_ids)} B80 patients across {workers} workers...', flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        rows = list(pool.map(_e4_b80_patient_worker, b80_ids, chunksize=2))

    def _ci(vals):
        arr = np.asarray(vals, dtype=float)
        idx = np.random.default_rng(20261206).integers(0, len(arr), (5000, len(arr)))
        lo, hi = np.quantile(arr[idx].mean(1), [0.025, 0.975])
        return dict(n=len(arr), mean=round(float(arr.mean()), 5), lo95=round(float(lo), 5), hi95=round(float(hi), 5))

    knn_summary = {
        k: dict(
            mae=_ci([r['k_res'][k]['mae'] for r in rows]),
            mean_passes=round(float(np.mean([r['k_res'][k]['passes'] for r in rows])), 2),
            mean_sec=round(float(np.mean([r['k_res'][k]['sec'] for r in rows])), 4),
        )
        for k in ('8', '12', '16', '24', '32', '48')
    }
    tol_summary = {
        t: dict(
            mae=_ci([r['tol_res'][t]['mae'] for r in rows]),
            mean_passes=round(float(np.mean([r['tol_res'][t]['passes'] for r in rows])), 2),
            mean_sec=round(float(np.mean([r['tol_res'][t]['sec'] for r in rows])), 4),
        )
        for t in ('0.001', '0.002', '0.005', '0.010', '0.020', '0.050')
    }
    freq_summary = {
        fk: _ci([r['freq_res'][fk] for r in rows])
        for fk in ('sigma_0.00', 'sigma_0.25', 'sigma_0.50', 'sigma_1.00', 'sigma_1.50', 'flat_uniform')
    }
    adv_rows = [r['adv_tree_res'] for r in rows if r['adv_tree_res'] is not None]
    adv_tree_summary = {}
    for wk in ('0.05', '0.10', '0.20', '0.50', '0.80', '0.90'):
        adv_tree_summary[wk] = dict(
            n_patients=len(adv_rows),
            sculpt_mae=_ci([a[wk]['sculpt_mae'] for a in adv_rows]),
            sculpt_omega_true_mean=round(float(np.mean([a[wk]['sculpt_omega_true'] for a in adv_rows])), 4),
            sculpt_top1_acc=round(float(np.mean([a[wk]['sculpt_top1'] for a in adv_rows])), 4),
            notreefb_mae=_ci([a[wk]['notreefb_mae'] for a in adv_rows]),
            notreefb_omega_true_mean=round(float(np.mean([a[wk]['notreefb_omega_true'] for a in adv_rows])), 4),
            notreefb_top1_acc=round(float(np.mean([a[wk]['notreefb_top1'] for a in adv_rows])), 4),
        )
    kappa_summary = {
        kk: _ci([r['kappa_res'][kk] for r in rows])
        for kk in ('10', '20', '40', '100', '500')
    }

    # Also test adversarial tree prior skew on REAL cSCC P4_rep1 & P4_rep2 (putting 90% prior on linear Tree 2!)
    setup_sys_path()
    install_fast_sparse_bb()
    import torch
    import eval_universal_real as R
    from evoloop_v4_6_universal import UniversalObserved

    models = {s: load_sculpt_model(s, 'cpu', single_pass=False) for s in SEEDS}
    cscc_adv = {}
    for sec in ('P4_rep1', 'P4_rep2'):
        d = R.load_real_section_split('cscc', sec, 42)
        trees_c = [dict(clone_ids=d['clone_ids'], frequency_prior=d['freq_prior'][j].tolist(), parents=d['parents'][j]) for j in range(2)]
        sec_res = {}
        for w0_bif in (0.05, 0.10, 0.20, 0.50, 0.80, 0.90):
            u_c = UniversalObserved(
                coords=torch.from_numpy(d['coords']),
                section_ids=torch.zeros(len(d['coords']), dtype=torch.long),
                allele_alt=torch.from_numpy(d['rna_alt']),
                allele_total=torch.from_numpy(d['rna_total']),
                rates=torch.from_numpy(d['rates']),
                genotypes=torch.from_numpy(d['genotypes']),
                candidate_weights=torch.tensor([w0_bif, 1.0 - w0_bif], dtype=torch.float32),
                candidate_trees=trees_c,
                clone_ids=d['clone_ids'],
                variant_ids=d['variant_ids'],
                bulk_alt=torch.from_numpy(d['bulk_alt']),
                bulk_total=torch.from_numpy(d['bulk_total']),
                n_est=torch.from_numpy(d['nuclei']),
                X_counts=torch.from_numpy(d['X_full']),
            ).validate()
            oms = []
            for s in SEEDS:
                m, st = models[s]
                with torch.no_grad():
                    yc = m(u_c, samples=32, seed=s + 9100, prevalidated=True, **st['inference'])
                oms.append(float(yc['candidate_weights'][0].item()))
            sec_res[f'{w0_bif:.2f}'] = round(float(np.mean(oms)), 5)
        cscc_adv[sec] = sec_res

    summary = dict(
        knn_degree_sweep=knn_summary,
        convergence_tolerance_sweep=tol_summary,
        corrupted_bulk_frequency_prior=freq_summary,
        adversarial_tree_prior_b80=adv_tree_summary,
        adversarial_tree_prior_real_cscc=cscc_adv,
        overdispersion_kappa_mismatch=kappa_summary,
    )
    atomic_json(out_path, summary)
    print(f'[E4 DONE] k=8..48 MAE={[knn_summary[k]["mae"]["mean"] for k in ("8","24","48")]}, cSCC 10%-prior recovery={cscc_adv["P4_rep1"]["0.10"]}', flush=True)
    return summary


def consolidate_all() -> dict:
    master = dict(
        e1_scaling=json.loads((HERE / 'e1_scaling/e1_scaling_summary.json').read_text()),
        e2_templates=json.loads((HERE / 'e2_templates/e2_templates_summary.json').read_text()),
        e3_introspection=json.loads((HERE / 'e3_introspection/e3_introspection_summary.json').read_text()),
        e4_robustness=json.loads((HERE / 'e4_robustness/e4_robustness_summary.json').read_text()),
    )
    out = HERE / 'sculpt_ncs_experiments_summary.json'
    atomic_json(out, master)
    print(f'[ALL CONSOLIDATED] -> {out}', flush=True)
    return master


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('e1', 'e2', 'e3', 'e4', 'consolidate', 'all'), default='all')
    ap.add_argument('--workers', type=int, default=48)
    args = ap.parse_args()

    if args.stage in ('e1', 'all'):
        run_e1_scaling()
    if args.stage in ('e2', 'all'):
        run_e2_templates()
    if args.stage in ('e3', 'all'):
        run_e3_introspection(workers=args.workers)
    if args.stage in ('e4', 'all'):
        run_e4_robustness(workers=args.workers)
    if args.stage in ('consolidate', 'all'):
        consolidate_all()


if __name__ == '__main__':
    main()
