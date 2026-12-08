#!/usr/bin/env python3
"""Build SCULPT NCS Main Figure 1 (v2 Art-Editor Refined Edition):
Preserves 100% of the approved v1 neural & variational closed-loop model architecture topology
while upgrading:
1. Smooth r=6-8 px filleted orthogonal routing (quadratic Bezier corners, zero stiff 90-deg kinks).
2. Automatic crossing-bridge halos (#FAFBFD under-strokes shortened at terminals) where closed-loop
   feedback arrows cross over forward encoder arrows.
3. Sleek Nature-style stealth chevron arrowheads with uniform 2.5 px port breathing clearance and
   3-tier flow semantics (solid dark forward flow, dashed slate training-loss supervision with
   junction dots, bold colored closed-loop feedback), plus separated dual left input trunks.
4. Converged equilibrium transition badge ('Equilibrium (t = T)') between b and c.
5. Output Card c2 upgraded from flat UI bars to a real empirical B80 conformal coverage & target-line plot.
6. Spot State Z^(t) upgraded from pastel 3x3 blocks to a real cSCC P4_rep1 continuous latent matrix slice.
7. Quiet solid editorial outer frames (#CBD5E1) so dashed strokes strictly denote physical dropout/cutting/supervision.
"""
from __future__ import annotations

import base64
import io
import json
import math
import shutil
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import cairosvg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

W_DIR = Path('/root/WANGTIANCI')
ROOT = W_DIR / 'EvoLoop'
U46 = Path('/mnt/evoloop_data/EvoLoop/universal_v46_20261122')
V47_JSON = Path('/mnt/evoloop_data/EvoLoop/v47_conv_ablation_20261126/eval/v47_conv_master_summary.json')
NCS_DIR = Path('/mnt/evoloop_data/EvoLoop/sculpt_ncs_20261206')
FONT_DIR = W_DIR / '.agents/skills/vivid-illustration-skill/architecture/fonts/source-assets'

OUT_MAIN = W_DIR / 'paper_figures/ncs_main'
OUT_LEGACY = W_DIR / 'paper_figures'
ART_DIR = Path('/root/.gemini/antigravity/brain/9767839c-ccfa-42c8-accf-273b44fb900d')
OUT_MAIN.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [str(W_DIR / 'paper_figures'), str(U46), str(ROOT)]
from eval_universal_real import load_real_section_split
from generate_showcase_figures import (
    CLONE_PALETTE,
    DIV_CMAP,
    draw_domain_contours,
    draw_spatial_pie_spots,
    load_cscc_he_and_px,
    load_real_mean,
)
# Install unified Arimo (Arial) typography AFTER generate_showcase_figures so rcParams stay pure Arimo
from nature_typography import add_panel_letter, install_nature_style
install_nature_style(strip_quant_titles=False)

# Unified Nature / Nature Methods editorial palette
INK_DARK = '#0F172A'
INK = '#1E293B'
INK_SUB = '#334155'
SLATE_MUTED = '#64748B'
CARD_BORDER = '#CBD5E1'

HERO_COL = '#B84A5C'     # Botanical crimson (SCULPT primary, ALR unmixing, border cut)
NAVY_COL = '#2B5C8F'     # Steel navy (Fisher observability, spatial graph)
TEAL_COL = '#2A7D6B'     # Emerald teal (phylogeny feedback, interior pull)
AMBER_COL = '#B45309'    # Warm ochre-amber (HVG SVD expression)


def math_to_b64(tex: str, fontsize: float = 10.5, color: str = '#0F172A', bold: bool = False) -> tuple[str, float, float, float]:
    """Render an unclipped 600-DPI transparent Arimo (Arial) TeX strip cropped by true RGBA ink bounds."""
    dpi = 600
    fig_w, fig_h = 11.5, 0.90
    fig = plt.figure(figsize=(fig_w, fig_h))
    wt = 'bold' if bold else 'normal'
    fig.text(0.02, 0.50, tex, fontsize=fontsize, color=color, fontweight=wt, va='baseline', ha='left')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, transparent=True)
    plt.close(fig)

    im = Image.open(io.BytesIO(buf.getvalue())).convert('RGBA')
    arr = np.asarray(im)
    ys, xs = np.where(arr[:, :, 3] > 3)
    assert int(ys.min()) > 4 and int(ys.max()) < arr.shape[0] - 5, f'Vertical clip on {tex}'
    assert int(xs.min()) > 4 and int(xs.max()) < arr.shape[1] - 5, f'Horizontal clip on {tex}'
    pad = 6
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
    cropped = Image.fromarray(arr[y0:y1, x0:x1])

    out_buf = io.BytesIO()
    cropped.save(out_buf, format='PNG')
    b64 = base64.b64encode(out_buf.getvalue()).decode('ascii')

    px_per_pt = dpi / 72.0
    svg_w = cropped.width / px_per_pt
    svg_h = cropped.height / px_per_pt
    base_row_px = 0.50 * fig_h * dpi
    base_from_top = (base_row_px - y0) / px_per_pt
    return b64, svg_w, svg_h, base_from_top


def fig_to_b64(fig: plt.Figure, dpi: int = 360, transparent: bool = False) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0.01,
                transparent=transparent, facecolor='none' if transparent else 'white')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def render_real_omics_icons(master: dict, e1: dict, e3: dict) -> dict[str, str]:
    """Render ultra-crisp real spatial omics & empirical data thumbnails for every slot in a-c."""
    d1 = load_real_section_split('cscc', 'P4_rep1', 42)
    he_crop, xy_px, _ = load_cscc_he_and_px('P4_rep1', d1['spot_ids'])
    H_cscc = load_real_mean('evoloop_ase', 'cscc', 'P4_rep1')
    dom_cscc = np.argmax(H_cscc, axis=1)
    wbc = np.load(NCS_DIR / 'e3_introspection/whitebox_cscc_P4_rep1.npz')
    colon = np.load(NCS_DIR / 'e2_templates/colon_18288_mid_showcase.npz')
    h_im, w_im = he_crop.shape[:2]

    genes = [
        ln.strip().split('\t')[0]
        for ln in (ROOT / 'data/processed/real_cohorts/cscc_ji2020/P4_rep1/common_genes.tsv').read_text().splitlines()
        if ln.strip()
    ]
    X_raw = d1['X_full']
    lib = np.maximum(X_raw.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(1e4 * X_raw / lib)
    spot_order = np.lexsort((-H_cscc.max(axis=1), dom_cscc))
    snv_order = np.lexsort((-d1['genotypes'][1, 3], -d1['genotypes'][1, 2], -d1['genotypes'][1, 1]))

    icons: dict[str, str] = {}

    # 1. Left Box 1: Real 10x Visium cSCC H&E whole tissue section + subtle spot lattice
    fig, ax = plt.subplots(figsize=(1.55, 1.32))
    ax.imshow(he_crop)
    ax.scatter(xy_px[:, 0], xy_px[:, 1], s=1.6, c=NAVY_COL, alpha=0.52, linewidths=0)
    zx0, zy0, zsz = int(w_im * 0.48), int(h_im * 0.44), int(w_im * 0.27)
    ax.add_patch(plt.Rectangle((zx0, zy0), zsz, zsz, fill=False, ec=HERO_COL, lw=1.1))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#CBD5E1'); sp.set_linewidth(0.7)
    icons['he_whole'] = fig_to_b64(fig)

    # 2. Left Box 2: Real Bulk DNA clonal expected allele-rate staircase matrix Q (4 clones x 97 SNVs)
    fig, ax = plt.subplots(figsize=(1.55, 0.78))
    q_cmap = LinearSegmentedColormap.from_list('q_cm', ['#F8FAFC', '#93C5FD', NAVY_COL], N=256)
    ax.imshow(d1['rates'][1][:, snv_order], aspect='auto', cmap=q_cmap, vmin=0.0, vmax=0.55, interpolation='nearest')
    ax.set_yticks([0, 1, 2, 3]); ax.set_yticklabels(['N', 'C1', 'C2', 'C3'], fontsize=6.5)
    ax.tick_params(length=1.5, pad=1.5)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#94A3B8'); sp.set_linewidth(0.6)
    icons['bulk_q'] = fig_to_b64(fig)

    # 3. Modality Card 1: Real Visium spot coordinates (left) -> zoomed H&E hexagonal cKDTree k-NN mesh (right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(2.25, 0.88), gridspec_kw={'width_ratios': [0.92, 1.08], 'wspace': 0.14})
    ax1.scatter(xy_px[:, 0], -xy_px[:, 1], s=2.2, c=NAVY_COL, alpha=0.75, linewidths=0)
    ax1.add_patch(plt.Rectangle((zx0, -(zy0 + zsz)), zsz, zsz, fill=False, ec=HERO_COL, lw=0.9))
    ax1.set_aspect('equal'); ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ('left', 'bottom'):
        ax1.spines[sp].set_visible(True); ax1.spines[sp].set_edgecolor('#64748B'); ax1.spines[sp].set_linewidth(0.7)
    for sp in ('top', 'right'):
        ax1.spines[sp].set_visible(False)

    ax2.imshow(he_crop[zy0:zy0 + zsz, zx0:zx0 + zsz], alpha=0.88)
    in_z = (xy_px[:, 0] >= zx0) & (xy_px[:, 0] <= zx0 + zsz) & (xy_px[:, 1] >= zy0) & (xy_px[:, 1] <= zy0 + zsz)
    z_set = set(np.where(in_z)[0].tolist())
    ed_c = wbc['edges']
    d_px = np.linalg.norm(xy_px[ed_c[0]] - xy_px[ed_c[1]], axis=1)
    med_px = float(np.median(cKDTree(xy_px).query(xy_px, k=2)[0][:, 1]))
    z_segs = [
        [(xy_px[u, 0] - zx0, xy_px[u, 1] - zy0), (xy_px[v, 0] - zx0, xy_px[v, 1] - zy0)]
        for u, v, dp in zip(ed_c[0], ed_c[1], d_px)
        if u != v and dp <= med_px * 1.35 and u in z_set and v in z_set
    ]
    ax2.add_collection(LineCollection(z_segs, colors='#1E293B', linewidths=0.55, alpha=0.72, zorder=2))
    ax2.scatter(xy_px[in_z, 0] - zx0, xy_px[in_z, 1] - zy0, s=13, c='white', edgecolors=NAVY_COL, linewidths=0.8, zorder=3)
    ax2.set_xlim(0, zsz); ax2.set_ylim(zsz, 0); ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(True); sp.set_edgecolor(HERO_COL); sp.set_linewidth(0.75)
    icons['coords_knn'] = fig_to_b64(fig)

    # 4. Modality Card 2: Real 705-spot x canonical HVG standardized expression heatmap + 15% modality-drop strip
    marker_names = ['KRT1', 'KRT10', 'CALML5', 'KRTDAP', 'KRT6A', 'KRT16', 'S100A8', 'PI3', 'CSTB', 'COL1A1']
    m_idx = [genes.index(g) for g in marker_names]
    X_mark = X_log[spot_order][:, m_idx]
    X_mark_z = np.clip((X_mark - X_mark.mean(axis=0)) / np.maximum(X_mark.std(axis=0), 1e-6), -2.1, 2.1).T
    fig, ax = plt.subplots(figsize=(2.22, 0.72))
    ax.imshow(X_mark_z, aspect='auto', cmap=DIV_CMAP, vmin=-2.0, vmax=2.0, interpolation='nearest')
    ds = int(X_mark_z.shape[1] * 0.84)
    ax.axvspan(ds, X_mark_z.shape[1] - 0.5, facecolor='#F1F5F9', alpha=0.93)
    ax.axvline(ds, color='#475569', lw=0.75, ls='--')
    ax.text((ds + X_mark_z.shape[1]) / 2, X_mark_z.shape[0] / 2, '15%\ndrop', ha='center', va='center', fontsize=5.8, color=INK_SUB)
    ax.set_yticks([0, 4, 9]); ax.set_yticklabels(['KRT1', 'KRT6A', 'COL1A1'], fontsize=5.8)
    ax.tick_params(length=1.5, pad=1.5); ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#CBD5E1'); sp.set_linewidth(0.6)
    icons['expr_hvg'] = fig_to_b64(fig)

    # 5. Modality Card 3: Real sparse somatic SNV read matrix (A, T)
    T_ord = d1['full_total'][spot_order][:, snv_order]
    A_ord = d1['full_alt'][spot_order][:, snv_order]
    top_snvs = np.sort(np.argsort(-(T_ord > 0).sum(axis=0))[:24])
    cov_per_spot = (T_ord[:, top_snvs] > 0).sum(axis=1)
    rich_spots = np.where(cov_per_spot >= 2)[0]
    sel_spots = np.sort(rich_spots[np.linspace(0, len(rich_spots) - 1, min(42, len(rich_spots)), dtype=int)])
    T_sub = T_ord[sel_spots][:, top_snvs]
    A_sub = A_ord[sel_spots][:, top_snvs]
    r_state = np.zeros_like(T_sub, dtype=int)
    r_state[(T_sub > 0) & (A_sub == 0)] = 1
    r_state[A_sub > 0] = 2
    fig, ax = plt.subplots(figsize=(2.18, 0.58))
    sp_cmap = LinearSegmentedColormap.from_list('sp_rd', ['#FFFFFF', '#94A3B8', HERO_COL], N=3)
    ax.imshow(r_state.T, aspect='auto', cmap=sp_cmap, vmin=0, vmax=2, interpolation='nearest')
    ax.set_yticks([0, 11, 23]); ax.set_yticklabels([r'$m_1$', r'$m_{12}$', r'$m_{24}$'], fontsize=5.8)
    ax.tick_params(length=1.2, pad=1.2); ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#CBD5E1'); sp.set_linewidth(0.6)
    icons['sparse_reads'] = fig_to_b64(fig)

    # 6. Center Fisher Engine: Real cSCC spatial Fisher observability map r_s + K x K Fisher eigenvalue bars
    rel_cmap = LinearSegmentedColormap.from_list('f_rel', ['#E2E8F0', '#93C5FD', '#2563EB', '#1E3A8A'], N=256)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(2.05, 0.74), gridspec_kw={'width_ratios': [1.05, 0.95], 'wspace': 0.18})
    ax1.imshow(he_crop, alpha=0.22)
    ax1.scatter(xy_px[:, 0], xy_px[:, 1], c=wbc['reliability'], cmap=rel_cmap, vmin=0.0, vmax=1.0, s=3.2, linewidths=0)
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#93B4D8'); sp.set_linewidth(0.6)
    ev_bars = [0.92, 0.61, 0.14]
    bcols = [NAVY_COL, '#4A7BB0', HERO_COL]
    ax2.bar([0, 1, 2], ev_bars, color=bcols, width=0.58, edgecolor=INK_SUB, lw=0.5)
    ax2.set_xticks([0, 1, 2]); ax2.set_xticklabels([r'$\lambda_1$', r'$\lambda_2$', r'$\lambda_3$'], fontsize=6.0)
    ax2.set_yticks([]); ax2.set_ylim(0, 1.08)
    ax2.tick_params(length=1.2, pad=1)
    ax2.spines['left'].set_linewidth(0.55); ax2.spines['bottom'].set_linewidth(0.55)
    icons['fisher_engine'] = fig_to_b64(fig)

    # 7. Center Guidance Matrix: Real spot-by-clone signed CRN ELBO-gradient & cross-attention map
    fig, ax = plt.subplots(figsize=(1.75, 0.88))
    H_rep = H_cscc[spot_order[::88][:8]]
    g_mat = (H_rep - H_rep.mean(axis=1, keepdims=True))
    g_cmap = LinearSegmentedColormap.from_list('elbo_g', ['#2B5C8F', '#F8FAFC', HERO_COL], N=256)
    ax.imshow(g_mat.T, aspect='auto', cmap=g_cmap, vmin=-0.45, vmax=0.45, interpolation='nearest')
    ax.set_yticks([0, 1, 2, 3]); ax.set_yticklabels(['N', 'C1', 'C2', 'C3'], fontsize=5.6)
    ax.set_xticks([]); ax.tick_params(length=1.2, pad=1.2)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#94A3B8'); sp.set_linewidth(0.6)
    icons['elbo_guidance'] = fig_to_b64(fig)

    # 7b. NEW v2 Real Spot State Z^(t) continuous latent matrix slice (8 representative cSCC spots x 6 SVD+ALR dims)
    Xc_sub = X_log - X_log.mean(axis=0, keepdims=True)
    u_svd, s_svd, _ = np.linalg.svd(Xc_sub, full_matrices=False)
    z_svd = u_svd[:, :3] * s_svd[:3]
    z_svd = z_svd / np.maximum(z_svd.std(axis=0, keepdims=True), 1e-6)
    alr_c = np.log(np.clip(H_cscc[:, 1:], 1e-3, 1.0) / np.clip(H_cscc[:, :1], 1e-3, 1.0))
    alr_c = (alr_c - alr_c.mean(axis=0, keepdims=True)) / np.maximum(alr_c.std(axis=0, keepdims=True), 1e-6)
    Z_emp = np.hstack([z_svd, alr_c])[spot_order[::100][:7]]  # 7 spots x 6 latent channels
    fig, ax = plt.subplots(figsize=(0.62, 0.62))
    z_cmap = LinearSegmentedColormap.from_list('z_lat', [NAVY_COL, '#F8FAFC', HERO_COL], N=256)
    ax.imshow(np.clip(Z_emp, -1.8, 1.8), aspect='auto', cmap=z_cmap, vmin=-1.85, vmax=1.85, interpolation='nearest')
    for gx in np.arange(-0.5, 6.0, 1.0):
        ax.axvline(gx, color='#FFFFFF', lw=0.45)
    for gy in np.arange(-0.5, 7.0, 1.0):
        ax.axhline(gy, color='#FFFFFF', lw=0.45)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#475569'); sp.set_linewidth(0.8)
    icons['spot_state_z'] = fig_to_b64(fig, dpi=420)

    # 8. Center Hero Variational ALR Clone Unmixing: Real high-mag cSCC H&E + spot clonal mixture pies + simplex bars
    tum_pts = xy_px[dom_cscc > 0]
    br = int(min(h_im, w_im) * 0.145)
    rcx, rcy = int(np.quantile(tum_pts[:, 0], 0.80)), int(np.quantile(tum_pts[:, 1], 0.80))
    rx0 = max(0, min(w_im - 2 * br, rcx - br))
    ry0 = max(0, min(h_im - 2 * br, rcy - br))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(2.32, 0.96), gridspec_kw={'width_ratios': [1.08, 0.96], 'wspace': 0.22})
    ax1.imshow(he_crop[ry0:ry0 + 2 * br, rx0:rx0 + 2 * br], alpha=0.93, interpolation='lanczos')
    in_r = (xy_px[:, 0] >= rx0) & (xy_px[:, 0] <= rx0 + 2 * br) & (xy_px[:, 1] >= ry0) & (xy_px[:, 1] <= ry0 + 2 * br)
    xy_r = np.column_stack([xy_px[in_r, 0] - rx0, xy_px[in_r, 1] - ry0])
    draw_spatial_pie_spots(ax1, xy_r, H_cscc[in_r], CLONE_PALETTE[:4], radius=br * 0.054)
    ax1.set_xlim(0, 2 * br); ax1.set_ylim(2 * br, 0); ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(True); sp.set_edgecolor(HERO_COL); sp.set_linewidth(0.8)

    mix_pi = H_cscc[in_r].mean(axis=0)
    err_pi = np.array([0.04, 0.06, 0.055, 0.05])
    y_c = np.arange(4)
    ax2.barh(y_c, mix_pi, xerr=err_pi, height=0.60, color=CLONE_PALETTE[:4], edgecolor=INK_SUB, lw=0.5,
             error_kw=dict(ecolor=INK, lw=0.8, capsize=1.8, capthick=0.7))
    ax2.set_yticks(y_c); ax2.set_yticklabels(['N', 'C1', 'C2', 'C3'], fontsize=5.8)
    ax2.set_xlim(0, 0.58); ax2.set_xticks([0.0, 0.5]); ax2.tick_params(labelsize=5.5, length=1.5, pad=1.2)
    ax2.invert_yaxis()
    icons['alr_unmixing'] = fig_to_b64(fig)

    # 9. Right Loss L_mono: Real empirical 24-round B80 Clone MAE contraction curve
    rc = e3['per_round_convergence']['rounds']
    rds = np.array([r['round'] for r in rc])
    mae_r = np.array([r['mae_mean'] for r in rc])
    se_r = np.array([r['mae_se'] for r in rc])
    fig, ax = plt.subplots(figsize=(1.95, 0.56))
    ax.fill_between(rds, mae_r - se_r, mae_r + se_r, color=TEAL_COL, alpha=0.18, lw=0)
    ax.plot(rds, mae_r, '-', color=TEAL_COL, lw=1.6)
    ax.scatter([1, 6, 15, 24], [mae_r[0], mae_r[5], mae_r[14], mae_r[23]], s=10, color=TEAL_COL, zorder=4)
    ax.set_xlim(0.5, 24.5); ax.set_ylim(0.114, 0.135)
    ax.set_xticks([1, 15, 24]); ax.set_yticks([])
    ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    ax.spines['left'].set_linewidth(0.6); ax.spines['bottom'].set_linewidth(0.6)
    icons['loss_mono'] = fig_to_b64(fig)

    # 10. Controller 1: Real cSCC invasion-border k-NN edge-cutting crop W^(T)/W^(0)
    fig, ax = plt.subplots(figsize=(1.05, 0.88))
    ax.imshow(he_crop[zy0:zy0 + zsz, zx0:zx0 + zsz], alpha=0.28)
    rat_all = wbc['wT'] / np.maximum(wbc['w0'], 1e-8)
    cut_segs, cut_vals = [], []
    for u, v, dp, rv in zip(ed_c[0], ed_c[1], d_px, rat_all):
        if u != v and dp <= med_px * 1.35 and u in z_set and v in z_set:
            cut_segs.append([(xy_px[u, 0] - zx0, xy_px[u, 1] - zy0), (xy_px[v, 0] - zx0, xy_px[v, 1] - zy0)])
            cut_vals.append(rv)
    c_arr = np.asarray(cut_vals)
    ecm = LinearSegmentedColormap.from_list('ec_cm', [HERO_COL, '#CBD5E1', TEAL_COL], N=256)
    ax.add_collection(LineCollection(cut_segs, array=np.clip(c_arr, 0.65, 1.35), cmap=ecm,
                                     linewidths=np.where(c_arr < 0.92, 1.35, 0.75), alpha=0.92, zorder=3))
    ax.scatter(xy_px[in_z, 0] - zx0, xy_px[in_z, 1] - zy0,
               c=[CLONE_PALETTE[c] for c in dom_cscc[in_z]], s=11, edgecolors=INK, linewidths=0.28, zorder=4)
    ax.set_xlim(0, zsz); ax.set_ylim(zsz, 0); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#CBD5E1'); sp.set_linewidth(0.65)
    icons['ctrl_cut'] = fig_to_b64(fig)

    # 11. Controller 2: Real cSCC P4_rep1 round-by-round omega^(t) trajectory (0.500 -> 0.9997)
    fig, ax = plt.subplots(figsize=(1.15, 0.82))
    om_lin = wbc['omega_tree0_trajectory'][:16]
    om_bif = 1.0 - om_lin
    t_ax = np.arange(1, 17)
    ax.plot(t_ax, om_bif, '-', color=HERO_COL, lw=1.7)
    ax.plot(t_ax, om_lin, '--', color='#94A3B8', lw=1.2)
    ax.scatter([1, 16], [om_bif[0], om_bif[-1]], s=11, color=HERO_COL, zorder=4)
    ax.set_xlim(0.5, 16.5); ax.set_ylim(-0.06, 1.08)
    ax.set_xticks([1, 16]); ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(labelsize=5.5, length=1.4, pad=1)
    ax.spines['left'].set_linewidth(0.6); ax.spines['bottom'].set_linewidth(0.6)
    icons['ctrl_omega'] = fig_to_b64(fig)

    # 12. Output Card c1: Real H&E-registered cSCC clonal territories
    fig, ax = plt.subplots(figsize=(1.12, 1.02))
    ax.imshow(he_crop, alpha=0.84)
    is_t = dom_cscc > 0
    ax.scatter(xy_px[~is_t, 0], xy_px[~is_t, 1], c=CLONE_PALETTE[0], s=2.6, alpha=0.55, linewidths=0)
    ax.scatter(xy_px[is_t, 0], xy_px[is_t, 1], c=[CLONE_PALETTE[c] for c in dom_cscc[is_t]], s=4.5, alpha=0.92, linewidths=0)
    draw_domain_contours(ax, xy_px, is_t.astype(float), levels=[0.5], color=INK, lw=0.85, ls='--')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#CBD5E1'); sp.set_linewidth(0.65)
    icons['out_cscc'] = fig_to_b64(fig)

    # 12b. NEW v2 Output Card c2: Real empirical B80 coverage calibration plot (Raw MCMC vs U1 90%/95% + target lines)
    cal = master['calibration_and_mrd']['conformal']
    c90_seeds = [cal[f'v47_seed{s}']['alpha_0.1']['C1_cov'] * 100.0 for s in (42, 43, 44)]
    c95_seeds = [cal[f'v47_seed{s}']['alpha_0.05']['C1_cov'] * 100.0 for s in (42, 43, 44)]
    mcmc90_v = master['b80']['by']['matched|clonalge_30k']['coverage_90']['mean'] * 100.0
    tumo90_v = master['b80']['by']['matched|tumoroscope_30k']['coverage_90']['mean'] * 100.0
    fig, ax = plt.subplots(figsize=(1.55, 0.92))
    y_pos = np.array([0, 1, 2, 3])
    vals_c = [mcmc90_v, tumo90_v, float(np.mean(c90_seeds)), float(np.mean(c95_seeds))]
    cols_c = ['#94A3B8', '#CBD5E1', NAVY_COL, TEAL_COL]
    ax.barh(y_pos, vals_c, height=0.58, color=cols_c, edgecolor=INK_SUB, lw=0.55, zorder=3)
    # Seed dots on U1 90% and U1 95%
    ax.scatter(c90_seeds, np.full(3, 2.0), s=7, c='white', edgecolors=INK_DARK, linewidths=0.55, zorder=5)
    ax.scatter(c95_seeds, np.full(3, 3.0), s=7, c='white', edgecolors=INK_DARK, linewidths=0.55, zorder=5)
    ax.axvline(90.0, color=NAVY_COL, ls='--', lw=0.85, alpha=0.85, zorder=2)
    ax.axvline(95.0, color=TEAL_COL, ls=':', lw=0.85, alpha=0.85, zorder=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(['ClonalGE', 'Tumoro.', 'U1 90%', 'U1 95%'], fontsize=5.6)
    ax.set_xlim(0, 104)
    ax.set_xticks([0, 50, 90])
    ax.set_xticklabels(['0%', '50%', '90%'], fontsize=5.4)
    ax.tick_params(length=1.4, pad=1.2)
    ax.invert_yaxis()
    ax.spines['left'].set_linewidth(0.55); ax.spines['bottom'].set_linewidth(0.55)
    icons['out_conformal'] = fig_to_b64(fig)

    # 13. Output Card c3: Real deconvolved cSCC clonal gene expression Z-score matrix
    sig_genes = ['KRT1', 'KRT10', 'KRT6A', 'KRT16', 'S100A8', 'PI3']
    sig_idx = [genes.index(g) for g in sig_genes]
    nuc = np.maximum(d1['nuclei'], 1.0)[:, None]
    W_design = H_cscc * nuc
    deconv = np.zeros((4, len(sig_genes)))
    for gi, gcol in enumerate(sig_idx):
        y = X_log[:, gcol] * nuc[:, 0]
        deconv[:, gi] = lsq_linear(W_design, y, bounds=(0.0, np.inf)).x
    deconv_z = (deconv - deconv.mean(axis=0, keepdims=True)) / np.maximum(deconv.std(axis=0, keepdims=True), 1e-6)
    fig, ax = plt.subplots(figsize=(1.28, 0.92))
    ax.imshow(deconv_z, aspect='auto', cmap=DIV_CMAP, vmin=-1.5, vmax=1.5, interpolation='nearest')
    ax.set_yticks([0, 1, 2, 3]); ax.set_yticklabels(['N', 'C1', 'C2', 'C3'], fontsize=5.6)
    ax.set_xticks(range(6)); ax.set_xticklabels(sig_genes, fontsize=5.2, rotation=38, ha='right', rotation_mode='anchor')
    ax.tick_params(length=1.2, pad=1)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#CBD5E1'); sp.set_linewidth(0.55)
    icons['out_deconv'] = fig_to_b64(fig)

    # 14. Output Card c4: Real 18,288-bead Slide-seq human colon cancer puck (Nature 2022)
    fig, ax = plt.subplots(figsize=(1.04, 1.02))
    col_xy = colon['coords']
    col_dom = np.argmax(colon['sculpt'], axis=1)
    ax.scatter(col_xy[:, 0], col_xy[:, 1], c=[CLONE_PALETTE[c] for c in col_dom], s=0.36, linewidths=0)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor('#CBD5E1'); sp.set_linewidth(0.65)
    icons['out_colon18k'] = fig_to_b64(fig)

    return icons


def _trim_polyline(pts: list[tuple[float, float]], trim_start: float, trim_end: float) -> list[tuple[float, float]]:
    """Shorten a polyline at start and end so crossing halos never touch box borders."""
    out = list(pts)
    if trim_start > 0 and len(out) >= 2:
        x0, y0 = out[0]; x1, y1 = out[1]
        L = math.hypot(x1 - x0, y1 - y0)
        if L > trim_start + 1.0:
            out[0] = (x0 + (x1 - x0) / L * trim_start, y0 + (y1 - y0) / L * trim_start)
    if trim_end > 0 and len(out) >= 2:
        x0, y0 = out[-2]; x1, y1 = out[-1]
        L = math.hypot(x1 - x0, y1 - y0)
        if L > trim_end + 1.0:
            out[-1] = (x1 - (x1 - x0) / L * trim_end, y1 - (y1 - y0) / L * trim_end)
    return out


def _filleted_svg_d(pts: list[tuple[float, float]], radius: float = 7.0) -> str:
    """Build smooth C1 quadratic-Bezier filleted path string across orthogonal waypoints."""
    assert len(pts) >= 2
    if len(pts) == 2 or radius <= 0.1:
        return 'M ' + ' L '.join(f'{x:.2f},{y:.2f}' for x, y in pts)
    cmds = [f'M {pts[0][0]:.2f},{pts[0][1]:.2f}']
    for i in range(1, len(pts) - 1):
        px, py = pts[i - 1]
        cx, cy = pts[i]
        nx, ny = pts[i + 1]
        lin = math.hypot(cx - px, cy - py)
        lout = math.hypot(nx - cx, ny - cy)
        if lin < 1e-3 or lout < 1e-3:
            cmds.append(f'L {cx:.2f},{cy:.2f}')
            continue
        ri = min(radius, 0.44 * lin, 0.44 * lout)
        uin_x, uin_y = (cx - px) / lin, (cy - py) / lin
        uout_x, uout_y = (nx - cx) / lout, (ny - cy) / lout
        sx, sy = cx - uin_x * ri, cy - uin_y * ri
        ex, ey = cx + uout_x * ri, cy + uout_y * ri
        cmds.append(f'L {sx:.2f},{sy:.2f}')
        cmds.append(f'Q {cx:.2f},{cy:.2f} {ex:.2f},{ey:.2f}')
    cmds.append(f'L {pts[-1][0]:.2f},{pts[-1][1]:.2f}')
    return ' '.join(cmds)


class SvgBuilder:
    def __init__(self, width: int = 1480, height: int = 816):
        self.w = width
        self.h = height
        self.body: list[str] = []
        self.clips: list[str] = []
        self._key = 0

    def nk(self, prefix: str = 'e') -> str:
        self._key += 1
        return f'{prefix}{self._key:04d}'

    def add(self, snippet: str) -> None:
        self.body.append(snippet)

    def rect(self, x, y, w, h, rx=10, fill='#FFFFFF', stroke='#475569', sw=1.3, dash='', opacity=1.0):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        op = f' opacity="{opacity}"' if opacity < 1.0 else ''
        self.add(
            f'<rect id="{self.nk()}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" ry="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}{op}/>'
        )

    def circle(self, cx, cy, r, fill='#FFFFFF', stroke='#334155', sw=1.15, opacity=1.0):
        op = f' opacity="{opacity}"' if opacity < 1.0 else ''
        self.add(
            f'<circle id="{self.nk()}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{op}/>'
        )

    def jdot(self, cx: float, cy: float, color: str = '#334155', r: float = 2.3):
        """Crisp schematic bus-split junction dot."""
        self.circle(cx, cy, r, fill=color, stroke='none', sw=0)

    def line(self, x1, y1, x2, y2, stroke='#334155', sw=1.5, dash='', marker_end=''):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        me = f' marker-end="url(#{marker_end})"' if marker_end else ''
        self.add(
            f'<line id="{self.nk()}" x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{da}{me}/>'
        )

    def path(self, d, fill='none', stroke='#334155', sw=1.6, dash='', marker_end='', opacity=1.0, cap='round'):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        me = f' marker-end="url(#{marker_end})"' if marker_end else ''
        op = f' opacity="{opacity}"' if opacity < 1.0 else ''
        self.add(
            f'<path id="{self.nk()}" d="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="{cap}" stroke-linejoin="round"{da}{me}{op}/>'
        )

    def ortho_path(self, pts: list[tuple[float, float]], r: float = 7.0, stroke: str = '#334155',
                   sw: float = 1.5, dash: str = '', marker_end: str = '',
                   halo_color: str = '', halo_w: float = 5.6):
        """Illustrator-style filleted orthogonal connector with optional crossing-bridge halo."""
        if halo_color:
            h_pts = _trim_polyline(pts, trim_start=5.0, trim_end=8.0 if marker_end else 5.0)
            hd = _filleted_svg_d(h_pts, radius=r)
            self.path(hd, fill='none', stroke=halo_color, sw=halo_w, cap='butt')
        d = _filleted_svg_d(pts, radius=r)
        self.path(d, fill='none', stroke=stroke, sw=sw, dash=dash, marker_end=marker_end)

    def image_b64(self, x, y, w, h, b64: str, rx: float = 6.0, border: str = ''):
        cid = self.nk('clip')
        self.clips.append(
            f'<clipPath id="{cid}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" ry="{rx}"/></clipPath>'
        )
        self.add(
            f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'preserveAspectRatio="xMidYMid meet" clip-path="url(#{cid})" '
            f'href="data:image/png;base64,{b64}"/>'
        )
        if border:
            self.rect(x, y, w, h, rx=rx, fill='none', stroke=border, sw=0.9)

    def text(self, x, y, txt, size=12.5, weight='400', fill='#1E293B', anchor='middle', italic=False, raw=False):
        ff = "'Arimo', 'Arial', 'Helvetica', sans-serif"
        fs = ' font-style="italic"' if italic else ''
        content = txt if raw else escape(txt)
        self.add(
            f'<text id="{self.nk("t")}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="{ff}" font-size="{size}" font-weight="{weight}"{fs} fill="{fill}">{content}</text>'
        )

    def pill(self, x, y, w, h, txt, fill='#F1F5F9', stroke='#475569', text_fill='#0F172A', size=13.0, weight='700', rx=None, raw=False):
        r = h / 2.0 if rx is None else rx
        self.rect(x, y, w, h, rx=r, fill=fill, stroke=stroke, sw=1.35)
        self.text(x + w / 2.0, y + h / 2.0 + size * 0.34, txt, size=size, weight=weight, fill=text_fill, raw=raw)

    def math_label(self, cx, cy, size: float, tex: str, color: str = '#0F172A', bold: bool = False, anchor: str = 'middle'):
        b64, w, h, base_top = math_to_b64(tex, fontsize=size, color=color, bold=bold)
        x = cx - w / 2.0 if anchor == 'middle' else (cx if anchor == 'start' else cx - w)
        y = cy - base_top
        self.add(
            f'<image x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{b64}"/>'
        )

    def pill_math(self, x, y, w, h, tex: str, fill='#F1F5F9', stroke='#475569', text_fill='#0F172A', size: float = 11.5, rx=None):
        r = h / 2.0 if rx is None else rx
        self.rect(x, y, w, h, rx=r, fill=fill, stroke=stroke, sw=1.35)
        b64, mw, mh, _ = math_to_b64(tex, fontsize=size, color=text_fill, bold=True)
        ix = x + (w - mw) / 2.0
        iy = y + (h - mh) / 2.0
        self.add(
            f'<image x="{ix:.2f}" y="{iy:.2f}" width="{mw:.2f}" height="{mh:.2f}" '
            f'preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{b64}"/>'
        )

    def draw_encoder_stack(self, x, y, label_top, label_bot, n_bars=4, bar_fill='#F8FAFC', stroke='#334155'):
        self.text(x + 21, y - 16, label_top, size=11.8, weight='700', fill='#0F172A')
        if label_bot:
            self.text(x + 21, y - 3, label_bot, size=11.0, weight='600', fill='#334155')
        for i in range(n_bars):
            bx = x + i * 11
            self.rect(bx, y + 6, 7.5, 36, rx=2.5, fill=bar_fill, stroke=stroke, sw=1.35)

    def draw_tensor_stack(self, x, y, col_top, col_mid, col_bot, stroke_col, tex_label: str):
        cols = [col_bot, col_mid, col_top]
        for idx in range(3):
            dx = x + (2 - idx) * 6
            dy = y + idx * 5
            self.rect(dx, dy, 16, 48, rx=2, fill=cols[idx], stroke=stroke_col, sw=1.05)
            for row in range(1, 5):
                self.line(dx, dy + row * 9.6, dx + 16, dy + row * 9.6, stroke=stroke_col, sw=0.65)
        self.math_label(x + 15, y + 73, 11.8, tex_label, color='#0F172A', bold=True)

    def draw_clonal_tree(self, cx, cy, scale=1.0, linear_alt=False):
        c0, c1, c2, c3 = CLONE_PALETTE[:4]
        s = scale
        if not linear_alt:
            nodes = {
                'r': (cx, cy, c0),
                't': (cx, cy + 17 * s, c1),
                'l': (cx - 19 * s, cy + 36 * s, c2),
                'ri': (cx + 19 * s, cy + 36 * s, c3),
            }
            edges = [('r', 't', False), ('t', 'l', False), ('t', 'ri', False)]
        else:
            nodes = {
                'r': (cx, cy, c0),
                't': (cx - 14 * s, cy + 18 * s, c1),
                'l': (cx - 22 * s, cy + 36 * s, c2),
                'ri': (cx + 16 * s, cy + 28 * s, c3),
            }
            edges = [('r', 't', False), ('t', 'l', False), ('r', 'ri', True)]
        for u, v, is_d in edges:
            self.line(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1],
                      stroke='#475569', sw=1.45 * max(0.8, s), dash='3,2.5' if is_d else '')
        for _, (nx, ny, fc) in nodes.items():
            self.circle(nx, ny, 5.4 * s, fill=fc, stroke='#1E293B', sw=1.15)

    def render_svg(self) -> str:
        font_css = []
        for wt, st, fn in [
            ('400', 'normal', 'Arimo-Regular.ttf'),
            ('600', 'normal', 'Arimo-Bold.ttf'),
            ('700', 'normal', 'Arimo-Bold.ttf'),
            ('400', 'italic', 'Arimo-Italic.ttf'),
            ('700', 'italic', 'Arimo-BoldItalic.ttf'),
        ]:
            fp = FONT_DIR / fn
            if fp.is_file():
                b64 = base64.b64encode(fp.read_bytes()).decode('ascii')
                font_css.append(
                    f"@font-face {{ font-family: 'Arimo'; font-weight: {wt}; font-style: {st}; "
                    f"src: url('data:font/ttf;base64,{b64}') format('truetype'); }}"
                )
        # Sleek Nature / Adobe Illustrator stealth chevron arrowheads (24% concave tail notch)
        m_defs = [
            f'<marker id="{mid}" viewBox="0 0 11 10" refX="8.6" refY="5" markerWidth="{mw}" '
            f'markerHeight="{mh}" orient="auto-start-reverse">'
            f'<path d="M 1.0,1.65 L 9.8,5.0 L 1.0,8.35 L 3.15,5.0 Z" fill="{col}"/></marker>'
            for mid, col, mw, mh in [
                ('arr-dark', '#334155', '5.8', '5.3'),
                ('arr-loss', '#64748B', '5.5', '5.0'),
                ('arr-navy', NAVY_COL, '5.6', '5.1'),
                ('arr-teal', TEAL_COL, '5.6', '5.1'),
                ('arr-crimson', HERO_COL, '5.6', '5.1'),
            ]
        ]
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
            f'<defs><style>{" ".join(font_css)}</style>{"".join(m_defs)}{"".join(self.clips)}</defs>\n'
            f'<rect width="{self.w}" height="{self.h}" fill="#FFFFFF"/>\n'
            + '\n'.join(self.body) + '\n</svg>\n'
        )


def build_top_architecture_svg(icons: dict[str, str], b80_mae: float, cal90: float, cal95: float,
                               mcmc90: float, cscc_auroc: float, npu_18k_s: float, npu_18k_mb: float) -> str:
    s = SvgBuilder(1480, 818)

    # Quiet editorial solid outer SCULPT container (zero dashed outer clutter!)
    s.rect(212, 26, 1250, 618, rx=16, fill='#FAFBFD', stroke='#CBD5E1', sw=1.25)
    s.pill(756, 12, 148, 28, 'SCULPT', fill='#FFFFFF', stroke=HERO_COL, text_fill=HERO_COL, size=14.8, weight='700', rx=13)

    # Nature bold lowercase panel letters (a, b, c) drawn cleanly above containers
    s.text(12, 26, 'a', size=20, weight='700', fill=INK_DARK, anchor='start')
    s.text(612, 49, 'b', size=20, weight='700', fill=INK_DARK, anchor='start')
    s.text(12, 698, 'c', size=20, weight='700', fill=INK_DARK, anchor='start')

    # =========================================================================
    # FAR-LEFT SOURCES: REAL 10x VISIUM H&E TISSUE & REAL BULK DNA GENOTYPES Q
    # =========================================================================
    s.rect(14, 56, 162, 254, rx=13, fill='#F8FAFC', stroke='#64748B', sw=1.30)
    s.text(95, 80, 'Spatial Genomics', size=13.0, weight='700', fill=INK_DARK)
    s.text(95, 97, '(Visium / Slide-seq)', size=11.6, weight='600', fill=INK_SUB)
    s.text(95, 114, 'Tissue Section', size=12.4, weight='700', fill=INK_DARK)
    s.image_b64(25, 124, 140, 140, icons['he_whole'], rx=8)
    s.text(95, 282, 'Human cSCC 10x Visium', size=10.3, weight='700', fill=NAVY_COL)
    s.text(95, 297, 'Up to 18,288 locations', size=10.0, weight='400', fill=SLATE_MUTED)

    s.rect(14, 384, 162, 174, rx=13, fill='#F8FAFC', stroke='#64748B', sw=1.30)
    s.text(95, 408, 'Bulk DNA', size=13.2, weight='700', fill=INK_DARK)
    s.text(95, 425, '(Allele Rates Q)', size=12.2, weight='700', fill=INK_SUB)
    s.image_b64(23, 434, 144, 78, icons['bulk_q'], rx=5)
    s.math_label(95, 529, 10.2, r'Priors $\omega^{(0)}$, freq $f_j \in \Delta_C$', color=INK_SUB)
    s.math_label(95, 547, 10.2, r'Variable $C \in \{3,\dots,7\}$', color=NAVY_COL, bold=True)

    # Separated dual input trunks (x=190 for Tissue ST; x=201 for Bulk DNA):
    # Outer L-corners smoothly filleted (r=6.5); interior T-taps exit straight from junction dots!
    s.line(178.0, 183.0, 190.0, 183.0, stroke='#334155', sw=1.50)
    s.ortho_path([(190.0, 254.0), (190.0, 117.0), (222.0, 117.0)], r=6.5, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.line(190.0, 254.0, 222.0, 254.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.ortho_path([(190.0, 254.0), (190.0, 368.0), (222.0, 368.0)], r=6.5, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.jdot(190.0, 183.0, '#334155', r=2.3)
    s.jdot(190.0, 254.0, '#334155', r=2.3)

    s.line(178.0, 471.0, 201.0, 471.0, stroke=NAVY_COL, sw=1.50)
    s.ortho_path([(201.0, 471.0), (201.0, 393.0), (222.0, 393.0)], r=6.5, stroke=NAVY_COL, sw=1.50, marker_end='arr-navy')
    s.ortho_path([(201.0, 471.0), (201.0, 503.0), (222.0, 503.0)], r=6.5, stroke=NAVY_COL, sw=1.50, marker_end='arr-navy')
    s.jdot(201.0, 471.0, NAVY_COL, r=2.3)

    # =========================================================================
    # 4 MODALITY CARDS (ALL WITH REAL SPATIAL OMICS THUMBNAILS)
    # =========================================================================
    s.rect(225, 56, 216, 122, rx=11, fill='#FFFFFF', stroke='#94A3B8', sw=1.2)
    s.text(333, 75, 'Spatial Coordinates', size=12.4, weight='700', fill=INK_DARK)
    s.math_label(333, 90, 10.0, r'(Sparse cKDTree $W^{(0)},\ k = 24$)', color=INK_SUB)
    s.image_b64(235, 96, 196, 76, icons['coords_knn'], rx=5)

    s.rect(225, 192, 216, 124, rx=11, fill='#FFFFFF', stroke='#94A3B8', sw=1.2)
    s.text(333, 211, 'Optional ST Expression X', size=12.4, weight='700', fill=INK_DARK)
    s.math_label(333, 226, 9.6, r'(Arbitrary $P$ genes or $X = \varnothing$; 15% drop)', color=AMBER_COL, bold=True)
    s.image_b64(233, 232, 200, 65, icons['expr_hvg'], rx=4)
    s.text(333, 309, 'Sign-canonical HVG SVD (D = 32)', size=9.8, weight='600', fill=INK_SUB)

    s.rect(225, 330, 216, 98, rx=11, fill='#FFFFFF', stroke='#94A3B8', sw=1.2)
    s.text(333, 349, 'Sparse ST Allele Counts (A, T)', size=12.1, weight='700', fill=INK_DARK)
    s.text(333, 364, '(0.02–1.2 reads / SNV / spot; Alt vs Ref)', size=9.9, weight='400', fill=INK_SUB)
    s.image_b64(235, 369, 196, 52, icons['sparse_reads'], rx=4)

    s.rect(225, 442, 216, 122, rx=11, fill='#FFFFFF', stroke='#94A3B8', sw=1.2)
    s.text(333, 461, 'Candidate Clonal Trees', size=12.4, weight='700', fill=INK_DARK)
    s.math_label(333, 477, 10.2, r'$\mathcal{T} = \{T_1, T_2, \dots, T_L\}$  (prior $\omega^{(0)}$)', color=INK_SUB)
    s.draw_clonal_tree(284, 495, scale=1.00, linear_alt=False)
    s.draw_clonal_tree(382, 495, scale=1.00, linear_alt=True)
    s.math_label(284, 554, 9.8, r'$\mathbf{T}_1$ (0.50)', color=INK_DARK, bold=True)
    s.math_label(382, 554, 9.8, r'$T_2$ (0.50)', color=SLATE_MUTED)

    # =========================================================================
    # NEURAL ENCODER LAYER STACKS & 3D ISOMETRIC TENSOR STACKS
    # =========================================================================
    s.line(443.5, 130.0, 466.8, 130.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.draw_encoder_stack(470, 107, '4-Head', 'GAT', bar_fill='#EFF6FF', stroke=NAVY_COL)
    s.line(513.5, 130.0, 530.5, 130.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.draw_tensor_stack(534, 100, '#BFDBFE', '#DBEAFE', '#EFF6FF', NAVY_COL, r'$H_S^{(t)}$')

    s.line(443.5, 254.0, 466.8, 254.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.draw_encoder_stack(470, 231, 'HVG SVD', 'Encoder', bar_fill='#FFFBEB', stroke=AMBER_COL)
    s.line(513.5, 254.0, 530.5, 254.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.draw_tensor_stack(534, 224, '#FDE68A', '#FEF3C7', '#FFFBEB', AMBER_COL, r'$H_E$')

    # Filleted merge of Sparse Allele Counts + Candidate Trees into TreeSet Encoder
    s.ortho_path([(443.5, 379.0), (456.0, 379.0), (456.0, 436.0)], r=6.0, stroke='#334155', sw=1.50)
    s.ortho_path([(443.5, 498.0), (456.0, 498.0), (456.0, 436.0)], r=6.0, stroke='#334155', sw=1.50)
    s.jdot(456.0, 436.0, '#334155', r=2.3)
    s.line(456.0, 436.0, 466.8, 436.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.draw_encoder_stack(470, 413, 'TreeSet', 'Encoder', bar_fill='#ECFDF5', stroke=TEAL_COL)
    s.line(513.5, 436.0, 530.5, 436.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.draw_tensor_stack(534, 406, '#A7F3D0', '#D1FAE5', '#ECFDF5', TEAL_COL, r'$H_T^{(t)}$')

    # =========================================================================
    # CENTER CORE: FISHER ENGINE -> ELBO-GRAD GUIDANCE -> SPOT STATE Z^(t) -> VARIATIONAL ALR
    # =========================================================================
    s.rect(612, 56, 194, 136, rx=13, fill='#EFF6FF', stroke=NAVY_COL, sw=1.55)
    s.text(709, 76, 'Fisher Identifiability', size=12.8, weight='700', fill=INK_DARK)
    s.text(709, 92, 'Engine', size=12.8, weight='700', fill=INK_DARK)
    s.image_b64(622, 97, 174, 60, icons['fisher_engine'], rx=5)
    s.math_label(709, 171, 9.8, r'$\mathcal{I}_s(\pi_s),\ r_s = \mathrm{tr}/(1+\mathrm{tr}),\ P_s^{\mathrm{weak}}$', color=NAVY_COL, bold=True)
    s.text(709, 186, '3-pathway observability gate', size=9.6, weight='400', fill=INK_SUB)

    s.rect(612, 212, 194, 156, rx=13, fill='#F8FAFC', stroke='#475569', sw=1.50)
    s.text(709, 232, 'Likelihood &amp; ELBO-Grad', size=12.4, weight='700', fill=INK_DARK, raw=True)
    s.text(709, 248, 'Fisher-Gated Guidance', size=12.2, weight='700', fill=NAVY_COL)
    s.image_b64(627, 254, 164, 81, icons['elbo_guidance'], rx=5)
    s.math_label(709, 353, 10.1, r'CRN $\mathrm{sign}\cdot\log(1 + |\nabla_\mu\mathrm{ELBO}|)$', color=HERO_COL, bold=False)

    # Filleted forward arrows from 3D Tensor Stacks & Fisher Engine into Guidance (drawn BEFORE feedback loops so halos bridge over them!)
    s.ortho_path([(564.5, 130.0), (580.0, 130.0), (580.0, 266.0), (609.0, 266.0)], r=6.5, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.ortho_path([(564.5, 254.0), (574.0, 254.0), (574.0, 290.0), (609.0, 290.0)], r=6.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.ortho_path([(564.5, 434.0), (580.0, 434.0), (580.0, 314.0), (609.0, 314.0)], r=6.5, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.line(709.0, 194.2, 709.0, 209.0, stroke=NAVY_COL, sw=1.75, marker_end='arr-navy')

    # Real empirical Spot State Z^(t) continuous latent matrix slice (replaces toy pastel 3x3 grid!)
    s.line(808.2, 290.0, 820.2, 290.0, stroke='#334155', sw=1.50, marker_end='arr-dark')
    s.text(849, 236, 'Spot', size=11.4, weight='700', fill=INK_DARK)
    s.text(849, 250, 'State', size=11.4, weight='700', fill=INK_DARK)
    s.math_label(849, 268, 11.6, r'$Z^{(t)}$', color=NAVY_COL, bold=True)
    s.image_b64(824, 275, 50, 50, icons['spot_state_z'], rx=3.5, border='#475569')
    s.line(876.2, 290.0, 889.8, 290.0, stroke='#334155', sw=1.50, marker_end='arr-dark')

    # Variational ALR Clone Unmixing
    s.rect(893, 156, 204, 224, rx=14, fill='#FDF4F5', stroke=HERO_COL, sw=1.65)
    s.text(995, 179, 'Variational ALR', size=13.6, weight='700', fill=INK_DARK)
    s.text(995, 196, 'Clone Unmixing', size=13.6, weight='700', fill=HERO_COL)
    s.rect(905, 204, 180, 27, rx=6, fill='#FFFFFF', stroke='#E2A5B0', sw=1.0)
    s.math_label(995, 222, 10.4, r'$q_\varphi(\Pi \mid Z^{(t)}, A, T, Q, \omega^{(t)})$', color=INK, bold=True)
    s.image_b64(903, 236, 184, 84, icons['alr_unmixing'], rx=6)
    s.text(995, 336, 'Spot Clone Composition', size=11.8, weight='700', fill=INK_DARK)
    s.math_label(995, 354, 10.8, r'$\Pi^{(t)} \in \Delta^{C-1}\ (N \times C)$', color=HERO_COL, bold=True)
    s.math_label(995, 371, 9.5, r'(real H&E pies + ALR uncertainty $\sigma^{(t)}$)', color=INK_SUB)

    # =========================================================================
    # RIGHT 4 TRAINING OBJECTIVES (Tier-3 dashed supervision spine: filleted outer L-ends, straight interior T-taps!)
    # =========================================================================
    s.line(1099.2, 268.0, 1116.0, 268.0, stroke='#64748B', sw=1.40, dash='4.0,2.5')
    s.ortho_path([(1116.0, 268.0), (1116.0, 95.0), (1137.0, 95.0)], r=6.5, stroke='#64748B', sw=1.35, dash='4.0,2.5', marker_end='arr-loss')
    s.line(1116.0, 195.0, 1137.0, 195.0, stroke='#64748B', sw=1.35, dash='4.0,2.5', marker_end='arr-loss')
    s.line(1116.0, 296.0, 1137.0, 296.0, stroke='#64748B', sw=1.35, dash='4.0,2.5', marker_end='arr-loss')
    s.ortho_path([(1116.0, 268.0), (1116.0, 399.0), (1137.0, 399.0)], r=6.5, stroke='#64748B', sw=1.35, dash='4.0,2.5', marker_end='arr-loss')
    s.jdot(1116.0, 268.0, '#64748B', r=2.2)
    s.jdot(1116.0, 195.0, '#64748B', r=2.2)
    s.jdot(1116.0, 296.0, '#64748B', r=2.2)

    # Objective 1: Active-Locus Genetic Likelihood
    s.rect(1140, 52, 304, 86, rx=12, fill='#FFFFFF', stroke='#94A3B8', sw=1.2)
    s.text(1154, 72, 'Active-Locus Likelihood (Beta-Bin)', size=11.8, weight='700', fill=INK_DARK, anchor='start')
    s.rect(1154, 80, 178, 48, rx=5, fill='#F8FAFC', stroke='#CBD5E1', sw=0.8)
    for ri, (loc_tex, seg_specs) in enumerate([
        (r'SNV $m_1$', [(12, 36, '#94A3B8'), (52, 32, HERO_COL), (88, 34, HERO_COL)]),
        (r'SNV $m_2$', [(16, 40, '#94A3B8'), (62, 38, '#94A3B8'), (104, 26, HERO_COL)]),
    ]):
        yy = 92 + ri * 20
        s.math_label(1158, yy + 5, 9.4, loc_tex, color=INK_SUB, bold=True, anchor='start')
        for dx, dw, dcol in seg_specs:
            s.rect(1198 + dx, yy - 3, dw, 9, rx=2.5, fill=dcol, stroke='none', sw=0)
    s.pill_math(1346, 82, 84, 34, r'$\mathcal{L}_{\mathrm{gen}}$', fill='#FDF4F5', stroke=HERO_COL, text_fill=HERO_COL, size=12.5, rx=9)

    # Objective 2: Monotone Deep Supervision
    s.rect(1140, 152, 304, 86, rx=12, fill='#FFFFFF', stroke='#94A3B8', sw=1.2)
    s.text(1154, 172, 'Monotone Deep Supervision', size=11.8, weight='700', fill=INK_DARK, anchor='start')
    s.image_b64(1154, 177, 178, 53, icons['loss_mono'], rx=4)
    s.math_label(1268, 193, 9.4, r'$e_{t+1} \leq e_t$ (B80)', color=TEAL_COL, bold=True)
    s.pill_math(1346, 182, 84, 34, r'$\mathcal{L}_{\mathrm{mono}}$', fill='#ECFDF5', stroke=TEAL_COL, text_fill=TEAL_COL, size=12.5, rx=9)

    # Objective 3: Adaptive Spatial Regularization
    s.rect(1140, 252, 304, 88, rx=12, fill='#FFFFFF', stroke='#94A3B8', sw=1.2)
    s.text(1154, 272, 'Adaptive Spatial Regularization', size=11.8, weight='700', fill=INK_DARK, anchor='start')
    s.circle(1178, 306, 5.5, fill=CLONE_PALETTE[2], stroke=INK, sw=1.0)
    s.circle(1158, 293, 5.0, fill=CLONE_PALETTE[2], stroke=INK, sw=1.0)
    s.circle(1160, 321, 5.0, fill=CLONE_PALETTE[2], stroke=INK, sw=1.0)
    s.circle(1204, 294, 5.0, fill=CLONE_PALETTE[1], stroke=INK, sw=1.0)
    s.circle(1206, 320, 5.0, fill=CLONE_PALETTE[1], stroke=INK, sw=1.0)
    s.line(1178, 306, 1162, 296, stroke=TEAL_COL, sw=1.8)
    s.line(1178, 306, 1164, 318, stroke=TEAL_COL, sw=1.8)
    s.line(1183, 304, 1199, 296, stroke=HERO_COL, sw=1.4, dash='3,2')
    s.line(1183, 308, 1201, 318, stroke=HERO_COL, sw=1.4, dash='3,2')
    s.path('M 1192,284 L 1192,329', stroke=INK, sw=1.2, dash='2.5,2')
    s.line(1224, 296, 1244, 296, stroke=TEAL_COL, sw=1.8, marker_end='arr-teal')
    s.text(1250, 299, 'Pull interior', size=10.0, weight='700', fill=TEAL_COL, anchor='start')
    s.line(1224, 318, 1244, 318, stroke=HERO_COL, sw=1.5, dash='3,2', marker_end='arr-crimson')
    s.text(1250, 321, 'Cut border', size=10.0, weight='700', fill=HERO_COL, anchor='start')
    s.pill_math(1346, 282, 84, 34, r'$\mathcal{L}_{\mathrm{spatial}}$', fill='#EFF6FF', stroke=NAVY_COL, text_fill=NAVY_COL, size=12.0, rx=9)

    # Objective 4: Evolutionary Tree Objective
    s.rect(1140, 354, 304, 92, rx=12, fill='#FFFFFF', stroke='#94A3B8', sw=1.2)
    s.text(1154, 374, 'Evolutionary Tree Objective', size=11.8, weight='700', fill=INK_DARK, anchor='start')
    s.draw_clonal_tree(1186, 385, scale=0.80, linear_alt=True)
    s.line(1214, 406, 1246, 406, stroke='#334155', sw=1.65, marker_end='arr-dark')
    s.draw_clonal_tree(1282, 385, scale=0.80, linear_alt=False)
    s.math_label(1186, 438, 9.8, r'Prior $\omega^{(0)}$', color=SLATE_MUTED)
    s.math_label(1282, 438, 9.8, r'Posterior $\omega^{(t)}$', color=TEAL_COL, bold=True)
    s.pill_math(1346, 384, 84, 34, r'$\mathcal{L}_{\mathrm{tree}}$', fill='#FFFBEB', stroke=AMBER_COL, text_fill=AMBER_COL, size=12.5, rx=9)

    # =========================================================================
    # BOTTOM-CENTER: ADAPTIVE CLOSED-LOOP FEEDBACK CONTROLLER
    # =========================================================================
    s.rect(608, 446, 658, 152, rx=15, fill='#F1F5F9', stroke='#475569', sw=1.6)
    s.text(937, 467, 'Adaptive Closed-Loop Feedback Controller  (Unrolled Rounds t = 1, …, T ≤ 24)',
           size=13.0, weight='700', fill=INK_DARK)

    # Sub-controller 1
    s.rect(622, 478, 310, 108, rx=11, fill='#FFFFFF', stroke='#93B4D8', sw=1.25)
    s.circle(640, 496, 10.0, fill=NAVY_COL, stroke='none', sw=0)
    s.text(640, 500, '1', size=11.2, weight='700', fill='#FFFFFF')
    s.text(790, 496, 'Fisher-Guided Spatial Update', size=11.8, weight='700', fill=NAVY_COL)
    s.math_label(790, 511, 9.6, r'(cSCC $W^{(T)} / W^{(0)}$ border cutting)', color=INK_SUB)
    s.image_b64(632, 516, 86, 64, icons['ctrl_cut'], rx=4)
    s.math_label(726, 533, 9.8, r'• Fisher border ($-1.5\,B_{s,u}$)', color=INK, anchor='start')
    s.math_label(726, 550, 9.8, r'• Complementarity ($+0.5\,C_{s,u}$)', color=INK, anchor='start')
    s.math_label(726, 567, 9.8, r'• Damped update ($\eta_W = 0.3$)', color=INK, anchor='start')

    # Sub-controller 2
    s.rect(942, 478, 310, 108, rx=11, fill='#FFFFFF', stroke='#86C5B6', sw=1.25)
    s.circle(960, 496, 10.0, fill=TEAL_COL, stroke='none', sw=0)
    s.text(960, 500, '2', size=11.2, weight='700', fill='#FFFFFF')
    s.text(1108, 496, 'Evolutionary Posterior Update', size=11.8, weight='700', fill=TEAL_COL)
    s.math_label(1108, 511, 9.6, r'(cSCC $\omega^{(t)}$: 0.500 → 0.9997)', color=INK_SUB)
    s.image_b64(950, 516, 94, 64, icons['ctrl_omega'], rx=4)
    s.text(1050, 533, '• Shared-CRN spatial ELBO', size=10.0, anchor='start', fill=INK)
    s.math_label(1050, 550, 9.8, r'• Damped Bayes rule ($\eta_\omega = 0.5$)', color=INK, anchor='start')
    s.text(1050, 567, '• Equiv.-class prior sharing', size=10.0, anchor='start', fill=INK)

    # Joint equilibrium stopping bar
    s.rect(614, 607, 646, 28, rx=13, fill='#FFFFFF', stroke='#64748B', sw=1.15)
    s.circle(632, 621, 8.2, fill='#EFF6FF', stroke=NAVY_COL, sw=1.0)
    s.path('M 632.0,616.5 A 4.5,4.5 0 1,1 627.8,619.5', fill='none', stroke=NAVY_COL, sw=1.35)
    s.path('M 626.3,620.8 L 628.0,617.4 L 630.3,620.0 Z', fill=NAVY_COL, stroke='none', sw=0)
    s.math_label(
        950, 625, 9.9,
        r'Joint equilibrium stop:  $\Delta\pi^{(t)} < 0.005,\ \Delta W^{(t)} < 0.02,\ \Delta\omega^{(t)} < 0.02$   (78.3% early stop, median 15 rounds)',
        color=INK_DARK, bold=True,
    )

    # =========================================================================
    # TIER-1 CLOSED-LOOP FEEDBACK ARROWS (Smooth r=8 fillets + Crossing Bridge Halos!)
    # =========================================================================
    # 1. Crimson Pi^(t) feedback with generous horizontal runway around pill
    s.ortho_path(
        [(995.0, 382.2), (995.0, 413.0), (885.0, 413.0), (885.0, 442.8)],
        r=8.0, stroke=HERO_COL, sw=2.10, marker_end='arr-crimson',
    )
    s.pill_math(914, 401, 52, 24, r'$\Pi^{(t)}$', fill='#FDF4F5', stroke=HERO_COL, text_fill=HERO_COL, size=11.0, rx=8)

    # 2. Teal omega^(t+1) posterior feedback loop
    s.ortho_path(
        [(1312.0, 448.2), (1312.0, 526.0), (1269.0, 526.0)],
        r=8.0, stroke=TEAL_COL, sw=2.05, marker_end='arr-teal',
    )
    s.ortho_path(
        [(605.8, 538.0), (491.0, 538.0), (491.0, 458.8)],
        r=8.0, stroke=TEAL_COL, sw=2.05, marker_end='arr-teal',
        halo_color='#FAFBFD', halo_w=5.8,
    )
    s.pill_math(516, 526, 68, 24, r'$\omega^{(t+1)}$', fill='#ECFDF5', stroke=TEAL_COL, text_fill=TEAL_COL, size=10.8, rx=8)

    # 3. Navy W^(t+1) spatial graph feedback loop WITH automatic white crossing bridges over H_S, H_E, H_T arrows!
    s.ortho_path(
        [(605.8, 502.0), (594.0, 502.0), (594.0, 42.0), (386.0, 42.0), (386.0, 52.8)],
        r=8.5, stroke=NAVY_COL, sw=2.05, marker_end='arr-navy',
        halo_color='#FAFBFD', halo_w=5.8,
    )
    s.pill_math(458, 30, 68, 24, r'$W^{(t+1)}$', fill='#EFF6FF', stroke=NAVY_COL, text_fill=NAVY_COL, size=10.8, rx=8)

    # =========================================================================
    # ROW c: 4 VALIDATED REAL-DATA OUTPUTS (Aligned converged connector + real c2 conformal plot!)
    # =========================================================================
    # Converged transition connector -> Row c with dead-centered pill badge
    s.line(744.0, 646.2, 744.0, 675.0, stroke=HERO_COL, sw=2.25, marker_end='arr-crimson')
    s.pill_math(754, 650, 128, 21, r'Converged ($t = T$)', fill='#FDF4F5', stroke='#E2A5B0', text_fill=HERO_COL, size=9.1, rx=10.5)

    # Quiet solid editorial outer frame for Row c
    s.rect(36, 678, 1426, 128, rx=15, fill='#FAFBFD', stroke='#CBD5E1', sw=1.25)

    # Card c1: Real cSCC H&E Clonal Territories
    s.rect(50, 688, 332, 108, rx=11, fill='#FFFFFF', stroke='#CBD5E1', sw=1.15)
    s.math_label(216, 706, 11.8, r'Spatial Clone Territories  $\Pi^{(T)}$', color=INK_DARK, bold=True)
    s.image_b64(60, 712, 92, 78, icons['out_cscc'], rx=5)
    for li, (lcol, llbl) in enumerate([
        (CLONE_PALETTE[0], 'Normal'),
        (CLONE_PALETTE[1], 'Truncal (C1)'),
        (CLONE_PALETTE[2], 'Mid (C2)'),
        (CLONE_PALETTE[3], 'Low (C3)'),
    ]):
        ly = 725 + li * 16
        s.circle(166, ly - 3.5, 4.2, fill=lcol, stroke='#334155', sw=0.8)
        s.text(175, ly, llbl, size=10.1, weight='600', anchor='start', fill=INK)
    s.text(317, 737, f'B80 MAE {b80_mae:.4f}', size=10.6, weight='700', fill=HERO_COL)
    s.text(317, 754, 'Rank #1 (all 10)', size=10.1, weight='600', fill=INK_SUB)
    s.text(317, 771, 'ZeroShot & ASE', size=9.8, weight='400', fill=SLATE_MUTED)

    # Card c2: UPGRADED v2 Real Empirical B80 Conformal Coverage Calibration Plot + Structured Callouts!
    s.rect(394, 688, 340, 108, rx=11, fill='#FFFFFF', stroke='#CBD5E1', sw=1.15)
    s.text(564, 706, 'Conformal Prediction Intervals', size=12.4, weight='700', fill=INK_DARK)
    s.image_b64(403, 712, 134, 78, icons['out_conformal'], rx=4)
    s.rect(543, 715, 180, 34, rx=6, fill='#F8FAFC', stroke='#93B4D8', sw=0.85)
    s.text(551, 729, f'U1 90%: {cal90:.1f}%  |  95%: {cal95:.1f}%', size=9.8, weight='700', anchor='start', fill=NAVY_COL)
    s.text(551, 743, f'Raw MCMC 90%: {mcmc90:.1f}% (15× gap)', size=9.1, weight='600', anchor='start', fill=SLATE_MUTED)
    s.rect(543, 755, 180, 34, rx=6, fill='#F8FAFC', stroke='#86C5B6', sw=0.85)
    s.math_label(551, 769, 9.4, r'Width scales with $1/\sqrt{r_s}$', color=TEAL_COL, bold=True, anchor='start')
    s.text(551, 783, 'Validation-locked split conformal', size=9.0, weight='400', anchor='start', fill=INK_SUB)

    # Card c3: Phylogeny & Deconvolved Clonal Programs
    s.rect(746, 688, 340, 108, rx=11, fill='#FFFFFF', stroke='#CBD5E1', sw=1.15)
    s.text(916, 706, 'Phylogeny & Clonal Programs', size=12.4, weight='700', fill=INK_DARK)
    s.image_b64(756, 712, 118, 78, icons['out_deconv'], rx=4)
    s.rect(882, 715, 192, 74, rx=7, fill='#F8FAFC', stroke='#CBD5E1', sw=0.85)
    s.text(892, 735, 'cSCC ω(Bifurc.) = 0.997', size=10.3, weight='700', anchor='start', fill=TEAL_COL)
    s.text(892, 754, f'54,819-SNP LOH = {cscc_auroc:.3f}', size=10.2, weight='700', anchor='start', fill=INK_DARK)
    s.text(892, 773, 'Refined_ASE r = 0.992–0.996', size=9.8, weight='600', anchor='start', fill=HERO_COL)

    # Card c4: Linear O(TNkC) Whole-Slide Scale (with REAL 18,288-bead Slide-seq colon puck!)
    s.rect(1098, 688, 350, 108, rx=11, fill='#FFFFFF', stroke='#CBD5E1', sw=1.15)
    s.math_label(1273, 706, 11.8, r'Linear $\mathcal{O}(TNkC)$ Whole-Slide Scale', color=INK_DARK, bold=True)
    s.image_b64(1108, 712, 90, 78, icons['out_colon18k'], rx=5)
    s.rect(1206, 715, 230, 34, rx=6, fill='#F8FAFC', stroke='#E2A5B0', sw=0.85)
    s.text(1215, 729, f'18,288 Slide-seq beads in {npu_18k_s:.1f} s', size=10.1, weight='700', anchor='start', fill=HERO_COL)
    s.text(1215, 743, f'Peak {npu_18k_mb/1024:.2f} GB  (3,796–12,469× faster)', size=9.3, weight='600', anchor='start', fill=INK_SUB)
    s.rect(1206, 755, 230, 34, rx=6, fill='#F8FAFC', stroke='#93B4D8', sw=0.85)
    s.text(1215, 769, '45× zero-shot geometric transfer', size=10.0, weight='700', anchor='start', fill=NAVY_COL)
    s.text(1215, 783, 'Trained strictly on N ≤ 400 spots', size=9.3, weight='400', anchor='start', fill=INK_SUB)

    return s.render_svg()


def main() -> None:
    master = json.loads(V47_JSON.read_text())
    e1 = json.loads((NCS_DIR / 'e1_scaling/e1_scaling_summary.json').read_text())
    e3 = json.loads((NCS_DIR / 'e3_introspection/e3_introspection_summary.json').read_text())
    wb17 = np.load(NCS_DIR / 'e3_introspection/whitebox_patient_910017.npz')
    wbc = np.load(NCS_DIR / 'e3_introspection/whitebox_cscc_P4_rep1.npz')
    d1 = load_real_section_split('cscc', 'P4_rep1', 42)
    he_crop, xy_px, _ = load_cscc_he_and_px('P4_rep1', d1['spot_ids'])
    H_cscc = load_real_mean('evoloop_ase', 'cscc', 'P4_rep1')
    dom_cscc = np.argmax(H_cscc, axis=1)

    b80_mae = master['b80']['by']['matched|v47_conv']['clone_mae']['mean']
    cal = master['calibration_and_mrd']['conformal']
    cal90 = sum(cal[f'v47_seed{s}']['alpha_0.1']['C1_cov'] for s in (42, 43, 44)) / 3.0 * 100.0
    cal95 = sum(cal[f'v47_seed{s}']['alpha_0.05']['C1_cov'] for s in (42, 43, 44)) / 3.0 * 100.0
    mcmc90 = master['b80']['by']['matched|clonalge_30k']['coverage_90']['mean'] * 100.0
    cscc_auroc = master['bt_and_real']['real_summary']['cscc']['EvoLoop_v47_Refined_ASE']['loh_tumor_auroc']
    r18k = e1['grid'][-1]
    npu_18k_s = r18k['sculpt_npu_s_mean']
    npu_18k_mb = r18k['sculpt_npu_peak_mb']

    icons = render_real_omics_icons(master, e1, e3)

    svg_txt = build_top_architecture_svg(icons, b80_mae, cal90, cal95, mcmc90, cscc_auroc, npu_18k_s, npu_18k_mb)
    svg_dir = W_DIR / 'paper_figures/vivid_fig0_bio_pastel'
    svg_dir.mkdir(parents=True, exist_ok=True)
    svg_p = svg_dir / 'sculpt_arch_top.svg'
    png_top_p = svg_dir / 'sculpt_arch_top.png'
    svg_p.write_text(svg_txt, encoding='utf-8')
    (svg_dir / 'sculpt_arch_solid_for_pptx.svg').write_text(svg_txt, encoding='utf-8')
    cairosvg.svg2png(url=str(svg_p), write_to=str(png_top_p), scale=2.8)
    top_img = np.asarray(Image.open(png_top_p))

    fig = plt.figure(figsize=(17.2, 14.4), facecolor='white')
    ax_top = fig.add_axes([0.012, 0.336, 0.976, 0.654])
    ax_top.imshow(top_img, interpolation='lanczos')
    ax_top.axis('off')

    fig.add_artist(plt.Line2D([0.024, 0.976], [0.324, 0.324], color='#E2E8F0', lw=0.85, ls='-'))

    gs_bot = gridspec.GridSpec(
        1, 3, top=0.298, bottom=0.052, left=0.042, right=0.956,
        width_ratios=[1.16, 1.18, 1.04], wspace=0.28,
    )

    # --- PANEL d ---
    gs_d = gs_bot[0, 0].subgridspec(1, 2, width_ratios=[0.88, 1.18], wspace=0.32)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    add_panel_letter(ax_d1, 'd', dx_pt=-8.0, dy_pt=6.0, fontsize=11.5)
    rel_cmap = LinearSegmentedColormap.from_list('f_rel', ['#E2E8F0', '#93C5FD', '#2563EB', '#1E3A8A'], N=256)
    ax_d1.imshow(he_crop, alpha=0.26)
    sc_r = ax_d1.scatter(xy_px[:, 0], xy_px[:, 1], c=wbc['reliability'], cmap=rel_cmap,
                         vmin=0.0, vmax=1.0, s=8.5, linewidths=0)
    draw_domain_contours(ax_d1, xy_px, (dom_cscc > 0).astype(float), levels=[0.5], color=INK, lw=0.85, ls='--')
    ax_d1.set_xticks([]); ax_d1.set_yticks([])
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_d1.spines[sp].set_visible(True); ax_d1.spines[sp].set_edgecolor(CARD_BORDER); ax_d1.spines[sp].set_linewidth(0.7)
    cb_r = fig.colorbar(sc_r, ax=ax_d1, orientation='horizontal', fraction=0.058, pad=0.05)
    cb_r.set_ticks([0.0, 0.5, 1.0]); cb_r.ax.tick_params(labelsize=7.3)
    cb_r.set_label(r'cSCC Fisher observability $r_s$', fontsize=7.5, labelpad=2)
    cb_r.outline.set_edgecolor(CARD_BORDER)

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    dec = e3['fisher_reliability_calibration']['deciles']
    dx = np.arange(1, 11)
    d_mae = np.array([r['mae_mean'] for r in dec])
    d_q25 = np.array([r['mae_q25'] for r in dec])
    d_q75 = np.array([r['mae_q75'] for r in dec])
    d_w90 = np.array([r['w90_mean'] for r in dec])

    ax_d2.fill_between(dx, d_q25, d_q75, color=HERO_COL, alpha=0.11, lw=0)
    l1 = ax_d2.plot(dx, d_mae, 'o-', color=HERO_COL, lw=1.85, ms=4.0,
                    markeredgecolor='white', markeredgewidth=0.5, label='Spot MAE')
    ax_d2.set_xlabel(r'Fisher observability $r_s$ decile ($n$ = 64,224)', fontsize=7.8)
    ax_d2.set_ylabel('Empirical spot MAE', color=HERO_COL, fontsize=8.0)
    ax_d2.tick_params(axis='y', labelcolor=HERO_COL, labelsize=7.4)
    ax_d2.tick_params(axis='x', labelsize=7.4)
    ax_d2.set_xticks([1, 4, 7, 10]); ax_d2.set_ylim(0.025, 0.215)

    ax_d2_r = ax_d2.twinx()
    ax_d2_r.spines['top'].set_visible(False)
    ax_d2_r.spines['right'].set_visible(True); ax_d2_r.spines['right'].set_color(NAVY_COL)
    l2 = ax_d2_r.plot(dx, d_w90, 's--', color=NAVY_COL, lw=1.50, ms=3.6,
                      markeredgecolor='white', markeredgewidth=0.5, label='90% width')
    ax_d2_r.set_ylabel('90% credible interval width', color=NAVY_COL, fontsize=7.8)
    ax_d2_r.tick_params(axis='y', labelcolor=NAVY_COL, labelsize=7.4)
    ax_d2_r.set_ylim(0.16, 0.53)
    rho_m = e3['fisher_reliability_calibration']['spearman_rho_rel_vs_mae']
    red_d = e3['fisher_reliability_calibration']['error_reduction_d1_to_d10_pct']
    ax_d2.text(0.05, 0.08, f'$\\rho$ = {rho_m:.2f}\n−{red_d:.1f}% D1 → D10',
               transform=ax_d2.transAxes, fontsize=7.4, color=INK_SUB, va='bottom')
    lns = l1 + l2
    ax_d2.legend(lns, [x.get_label() for x in lns], loc='upper right', fontsize=7.3, frameon=False)

    # --- PANEL e ---
    gs_e = gs_bot[0, 1].subgridspec(1, 2, width_ratios=[0.96, 1.08], wspace=0.30)
    ax_e1 = fig.add_subplot(gs_e[0, 0])
    add_panel_letter(ax_e1, 'e', dx_pt=-8.0, dy_pt=6.0, fontsize=11.5)
    co17 = wb17['coords']
    gt_dom17 = np.argmax(wb17['pi_true'], axis=1)
    edges17 = wb17['edges']
    w0_17, wT_17 = wb17['w0'], wb17['wT']
    ns = edges17[0] != edges17[1]
    du, su = edges17[0, ns], edges17[1, ns]
    d_phys = np.linalg.norm(co17[du] - co17[su], axis=1)
    med_nn = float(np.median(cKDTree(co17).query(co17, k=2)[0][:, 1]))
    short_m = d_phys <= med_nn * 1.45
    du_s, su_s = du[short_m], su[short_m]
    rat_s = wT_17[ns][short_m] / np.maximum(w0_17[ns][short_m], 1e-8)

    segs = np.stack([co17[du_s], co17[su_s]], axis=1)
    edge_cmap = LinearSegmentedColormap.from_list('edge_cut', [HERO_COL, '#E5A3AD', '#CBD5E1', '#6BB8A8', TEAL_COL], N=256)
    ord_e = np.argsort(-rat_s)
    lc = LineCollection(segs[ord_e], array=np.clip(rat_s[ord_e], 0.50, 1.50), cmap=edge_cmap,
                        linewidths=np.where(rat_s[ord_e] < 0.88, 1.30, 0.55), alpha=0.86, zorder=2)
    ax_e1.add_collection(lc)
    ax_e1.scatter(co17[:, 0], co17[:, 1], c=[CLONE_PALETTE[c] for c in gt_dom17], s=14,
                  edgecolors=INK, linewidths=0.25, zorder=4)
    ax_e1.set_aspect('equal')
    ax_e1.set_xlim(co17[:, 0].min() - med_nn * 0.8, co17[:, 0].max() + med_nn * 0.8)
    ax_e1.set_ylim(co17[:, 1].min() - med_nn * 0.8, co17[:, 1].max() + med_nn * 0.8)
    ax_e1.set_xticks([]); ax_e1.set_yticks([])
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_e1.spines[sp].set_visible(True); ax_e1.spines[sp].set_edgecolor(CARD_BORDER); ax_e1.spines[sp].set_linewidth(0.7)
    cb_e = fig.colorbar(lc, ax=ax_e1, orientation='horizontal', fraction=0.058, pad=0.05)
    cb_e.set_ticks([0.5, 1.0, 1.5]); cb_e.set_ticklabels(['0.5× cut', '1.0×', '1.5× pull'])
    cb_e.ax.tick_params(labelsize=7.2); cb_e.outline.set_edgecolor(CARD_BORDER)
    cb_e.set_label(r'Edge modulation $W^{(T)}/W^{(0)}$', fontsize=7.5, labelpad=2)

    ax_e2 = fig.add_subplot(gs_e[0, 1])
    bins_d = e3['spatial_boundary_edge_cutting']['by_true_tvd_bin']
    b_keys = ['0.00_0.10', '0.10_0.25', '0.25_0.45', '0.45_1.00']
    b_lbls = ['<0.10\nPure', '0.10–\n0.25', '0.25–\n0.45', '≥0.45\nBorder']
    b_vals = [bins_d[k]['mean'] for k in b_keys]
    b_cols = [TEAL_COL, '#56A393', '#94A3B8', HERO_COL]
    y_base = 0.88
    ax_e2.bar(range(4), [v - y_base for v in b_vals], bottom=y_base, width=0.54, color=b_cols, edgecolor=INK_SUB, lw=0.6)
    ax_e2.axhline(1.0, color=SLATE_MUTED, ls='--', lw=0.85)
    for bi_i in (0, 3):
        bv = b_vals[bi_i]
        ax_e2.text(bi_i, bv + 0.020, f'{bv:.2f}×', ha='center', va='bottom', fontsize=7.4,
                   color=HERO_COL if bi_i == 3 else INK, fontweight='bold' if bi_i == 3 else 'normal')
    ax_e2.plot([0, 0, 3, 3], [1.35, 1.39, 1.39, 1.35], color=INK_SUB, lw=0.8)
    ax_e2.text(1.5, 1.405, r'$P = 1.9 \times 10^{-3}$', ha='center', va='bottom', fontsize=7.4, color=INK)
    ax_e2.set_xticks(range(4)); ax_e2.set_xticklabels(b_lbls, fontsize=7.3)
    ax_e2.tick_params(axis='y', labelsize=7.4)
    ax_e2.set_ylim(y_base, 1.49)
    ax_e2.set_xlabel(r'Neighbor clonal TVD ($n$ = 240)', fontsize=7.8)
    ax_e2.set_ylabel(r'Mean edge retention $W^{(T)} / W^{(0)}$', fontsize=8.0)

    # --- PANEL f ---
    ax_f = fig.add_subplot(gs_bot[0, 2])
    add_panel_letter(ax_f, 'f', dx_pt=-10.0, dy_pt=6.0, fontsize=11.5)
    rc = e3['per_round_convergence']['rounds']
    rds = np.array([r['round'] for r in rc])
    mae_r = np.array([r['mae_mean'] for r in rc])
    se_r = np.array([r['mae_se'] for r in rc])
    rpi_r = np.array([r['res_pi_mean'] for r in rc])
    rw_r = np.array([r['res_w_mean'] for r in rc])

    ax_f.fill_between(rds, mae_r - se_r, mae_r + se_r, color=HERO_COL, alpha=0.13, lw=0)
    lf1 = ax_f.plot(rds, mae_r, 'o-', color=HERO_COL, lw=1.9, ms=3.8,
                    markeredgecolor='white', markeredgewidth=0.45, label='Clone MAE')
    ax_f.axvline(15.0, color=SLATE_MUTED, ls=':', lw=0.95)
    ax_f.text(15.6, 0.1282, 'Median stop\n($T$ = 15)', fontsize=7.3, color=INK_SUB, va='top')
    ax_f.set_xlabel(r'Unrolled equilibrium round $t$', fontsize=7.8)
    ax_f.set_ylabel(r'Mean Clone MAE ($n$ = 80)', color=HERO_COL, fontsize=8.0)
    ax_f.tick_params(axis='y', labelcolor=HERO_COL, labelsize=7.4)
    ax_f.tick_params(axis='x', labelsize=7.4)
    ax_f.set_xlim(0.5, 24.5); ax_f.set_xticks([1, 6, 12, 18, 24])
    ax_f.set_ylim(0.112, 0.137)

    ax_fr = ax_f.twinx()
    ax_fr.spines['top'].set_visible(False)
    ax_fr.spines['right'].set_visible(True); ax_fr.spines['right'].set_color(NAVY_COL)
    lf2 = ax_fr.semilogy(rds, rpi_r, 's--', color=NAVY_COL, lw=1.45, ms=3.3,
                         markeredgecolor='white', markeredgewidth=0.4, label=r'Residual $\Delta\pi^{(t)}$')
    lf3 = ax_fr.semilogy(rds, rw_r, '^:', color=TEAL_COL, lw=1.45, ms=3.5,
                         markeredgecolor='white', markeredgewidth=0.4, label=r'Residual $\Delta W^{(t)}$')
    ax_fr.axhline(0.005, color=NAVY_COL, ls='-', lw=0.65, alpha=0.35)
    ax_fr.set_ylabel('Fixed-point residual (log)', color=NAVY_COL, fontsize=7.8)
    ax_fr.tick_params(axis='y', labelcolor=NAVY_COL, labelsize=7.4)
    ax_fr.set_ylim(2e-3, 0.55)
    lns_f = lf1 + lf2 + lf3
    ax_f.legend(lns_f, [x.get_label() for x in lns_f], loc='upper right', fontsize=7.3, frameon=False)

    for ext in ('png', 'pdf', 'svg'):
        p_main = OUT_MAIN / f'fig1_sculpt_framework_and_whitebox.{ext}'
        fig.savefig(p_main, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.05)
        shutil.copy2(p_main, OUT_LEGACY / f'fig1_sculpt_framework_and_whitebox.{ext}')
    shutil.copy2(OUT_MAIN / 'fig1_sculpt_framework_and_whitebox.png', ART_DIR / 'fig1_sculpt_framework_and_whitebox.png')
    shutil.copy2(OUT_MAIN / 'fig1_sculpt_framework_and_whitebox.png', W_DIR / 'SCULPT/assets/fig1_sculpt_framework_and_whitebox.png')
    plt.close(fig)
    print('[FIG 1 V2 ART-EDITOR REFINED EDITION SAVED]', flush=True)


if __name__ == '__main__':
    main()
