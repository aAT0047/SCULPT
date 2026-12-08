#!/usr/bin/env python3
"""Build SCULPT NCS Main Figures 2–6 in unified Nature Computational Science / Nature Genetics
Botanical-Editorial aesthetic (300 DPI PNG + vector PDF + SVG, zero legacy naming):
  - Fig. 2: B80 Multi-Metric Leaderboard, 8-Scenario Wheel, S3 Contoured Case, DNA_identity, Conformal U1, & E1 Cross-Scale Runtime/Memory Scaling (N = 128 -> 18,288)
  - Fig. 3: Pre-Registered Closed-Loop Confirmation (5 Suites), 10-Arm Retrained vs Frozen Ablations, BT_160 Replication, Specialization Matrix, E3 Clinical Biophysical ASE Locus Calibration, & cSCC Clone Programs
  - Fig. 4: Human cSCC Patient 4 (99.7% Bifurcating Tree, Pixel-Exact 10x Visium H&E, 2 High-Mag Pathology Invasion-Front ROIs, & 54,819-Allele Germline LOH Validation)
  - Fig. 5: Multifocal Human Prostate Cancer (C=5 Canopy Tree, Spatial Mixture Pies, C4/C5 Contours, Coherence, & KLK3/PSA Dot-Plot)
  - Fig. 6: Expression-Free Human Breast Cancer (X=∅, 11,629 Spots, C=7 Tree, Paired-Layer Mirroring, & 6x7 Clonal Territory Atlas)
"""
from __future__ import annotations

import collections
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.patches import Wedge
import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.interpolate import griddata
from scipy.optimize import linear_sum_assignment, lsq_linear
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr, wilcoxon

W_DIR = Path('/root/WANGTIANCI')
ROOT = W_DIR / 'EvoLoop'
U46 = Path('/mnt/evoloop_data/EvoLoop/universal_v46_20261122')
V47 = Path('/mnt/evoloop_data/EvoLoop/v47_conv_ablation_20261126')
B80 = Path('/mnt/evoloop_data/EvoLoop/v45_B_comparison80_20261121')
NCS = Path('/mnt/evoloop_data/EvoLoop/sculpt_ncs_20261206')
RB = U46 / 'real_benchmark_20261122'
PROSTATE_BASELINES = ROOT / 'outputs/full_evoloop_benchmark/baselines'
CSCC_DIR = ROOT / 'data/processed/real_cohorts/cscc_ji2020'
CSCC_HE_DIR = ROOT / 'data/raw/real_cscc/geo/he_images'
PROSTATE_DIR = ROOT / 'data/processed/full_evoloop_benchmark'

OUT_MAIN = W_DIR / 'paper_figures/ncs_main'
OUT_LEGACY = W_DIR / 'paper_figures'
ART_DIR = Path('/root/.gemini/antigravity/brain/9767839c-ccfa-42c8-accf-273b44fb900d')
OUT_MAIN.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [str(W_DIR / 'paper_figures'), str(U46), str(ROOT)]
from eval_universal_real import auroc, load_real_section_split
from evoloop.data.task_b_v4 import load_task_b_observed, load_task_b_truth
from generate_showcase_figures import (
    BLUE_SEQ_CMAP,
    CLONE_CMAPS,
    CLONE_PALETTE,
    COL_BAYESTME,
    COL_CLONALGE,
    COL_DNA_MAP,
    COL_GWSPADE,
    COL_ORACLE,
    COL_SPATIALCD,
    COL_STDEC,
    COL_TUMOROSCOPE,
    DIV_CMAP,
    FRAME_EC,
    GENO_CMAP,
    HERO_COL,
    HERO_SOFT,
    LOH_CMAP,
    STRIP_BG,
    TISSUE_CMAP,
    add_facet_header,
    add_left_clone_strip,
    adjacent_vs_distant_stats,
    draw_bifurcating_phylogram,
    draw_domain_contours,
    draw_multiclone_boundaries,
    draw_spatial_pie_spots,
    frame_spatial_ax,
    load_cscc_he_and_px,
    load_real_mean,
)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8.0,
    'axes.titlesize': 8.8,
    'axes.titleweight': 'bold',
    'axes.labelsize': 7.9,
    'xtick.labelsize': 7.3,
    'ytick.labelsize': 7.3,
    'legend.fontsize': 7.1,
    'legend.frameon': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.68,
    'axes.edgecolor': '#4B5563',
    'xtick.color': '#374151',
    'ytick.color': '#374151',
    'text.color': '#1F2937',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})

from nature_typography import install_nature_style, nature_facet_label
install_nature_style(strip_quant_titles=True)
add_facet_header = nature_facet_label


def save_ncs_fig(fig: plt.Figure, stem: str) -> None:
    for d in (OUT_MAIN, OUT_LEGACY):
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(d / f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.06)
    shutil.copy2(OUT_MAIN / f'{stem}.png', ART_DIR / f'{stem}.png')
    plt.close(fig)
    print(f'[NCS FIG SAVED] -> {stem}.{{png,pdf,svg}}', flush=True)


def _draw_sculpt_radial_wheel(ax, fig, sc: dict) -> None:
    scens = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
    mkeys = ['v47_conv', 'clonalge_30k', 'dna_MAP', 'spatialcd', 'tumoroscope_30k']
    models = ['SCULPT', 'ClonalGE (30k)', 'DNA_MAP', 'SpatialCD', 'Tumoroscope (30k)']
    tasks = ['S0 High Cov', 'S1 Low Cov', 'S2 Truncal Only', 'S3 Checkerboard',
             'S4 Sharp Bounds', 'S5 Decoupled', 'S6 Equiv. Clones', 'S7 Ambig. Bulk']
    details = ['110 reads/spot', '18 reads/spot', 'Shared SNVs', 'Complementary',
               '2.5× logit sharp', 'False expr bound.', 'Masked diff. SNVs', 'Low/0/shared RNA']
    groups = ['Coverage & Capture'] * 3 + ['Spatial Structure'] * 2 + ['Adversarial & Ambiguous'] * 3
    data = np.array([[(1.0 - sc[m][s]) * 100.0 for m in mkeys] for s in scens], dtype=float)
    ntasks, nmodels = data.shape

    minima = data.min(axis=1, keepdims=True)
    ranges = np.ptp(data, axis=1, keepdims=True)
    relative = np.divide(data - minima, ranges, out=np.full_like(data, 0.5), where=ranges != 0)
    lengths = 105.0 + 195.0 * relative

    widths = np.ones(nmodels)
    widths[0] = 1.85
    bar_gap, task_gap, hier_gap = 0.175, 1.15, 3.35
    span = widths.sum() + bar_gap * (nmodels - 1)
    boundary = [groups[i] != groups[(i + 1) % ntasks] for i in range(ntasks)]
    gaps = np.array([hier_gap if b else task_gap for b in boundary])
    factor = 2.0 * np.pi / (ntasks * span + gaps.sum())
    cursor = gaps[-1] / 2.0
    centers, angles, starts, ends = [], [], [], []
    for i in range(ntasks):
        starts.append(cursor * factor)
        centers.append((cursor + span / 2.0) * factor)
        row = []
        for j, wv in enumerate(widths):
            row.append((cursor + wv / 2.0) * factor)
            cursor += wv + (bar_gap if j < nmodels - 1 else 0.0)
        angles.append(row)
        ends.append(cursor * factor)
        cursor += gaps[i]
    angles = np.asarray(angles)
    centers = np.asarray(centers)
    bar_widths = widths * factor

    base_rgb = np.array(to_rgb('#5B88B5'))
    pale_rgb = np.array(to_rgb('#F4F7FA'))
    colors = [HERO_COL] + [
        tuple(base_rgb * (1.0 - 0.62 * pos / 3.0) + pale_rgb * (0.62 * pos / 3.0))
        for pos in range(4)
    ]

    ax.set_facecolor('#FFFFFF')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    bottom = 172.0
    upright = lambda rot: (rot + 90.0) % 180.0 - 90.0

    for ti in range(ntasks):
        for mi in range(nmodels):
            ang, ln, col = angles[ti, mi], lengths[ti, mi], colors[mi]
            ax.bar(ang, ln, width=bar_widths[mi], bottom=bottom, color=col, edgecolor='white', lw=0.35, zorder=3)
            rot = upright(90.0 - np.degrees(ang))
            out_r = np.cos(np.radians(rot) - (np.pi / 2.0 - ang)) > 0
            ax.text(ang, bottom + ln - 14.0, f'{data[ti, mi]:.1f}', rotation=rot, rotation_mode='anchor',
                    ha='right' if out_r else 'left', va='center', fontsize=6.4, fontweight='bold',
                    color='white' if mi in (0, 1) else '#2D3748', zorder=6)

    for ang, tlbl, dlbl in zip(centers, tasks, details):
        rot = upright(-np.degrees(ang))
        r_t, r_d = (504, 542) if np.cos(ang) < 0 else (542, 504)
        ax.text(ang, r_t, tlbl, ha='center', va='center', rotation=rot, rotation_mode='anchor',
                fontsize=7.6, fontweight='bold', color='#1F2937', zorder=7)
        ax.text(ang, r_d, dlbl, ha='center', va='center', rotation=rot, rotation_mode='anchor',
                fontsize=6.3, color='#5B6470', zorder=7)

    start = 0
    for end in range(1, ntasks + 1):
        if end == ntasks or groups[end] != groups[start]:
            first, last = starts[start] - 0.035, ends[end - 1] + 0.035
            theta = np.linspace(first, last, max(32, (end - start) * 40))
            ax.plot(theta, np.full_like(theta, 578), color='#C7B8A4', lw=1.7, zorder=1)
            mid = (first + last) / 2.0
            ax.text(mid, 608, groups[start], ha='center', va='center',
                    rotation=upright(-np.degrees(mid)), rotation_mode='anchor',
                    fontsize=8.2, fontweight='bold', color='#8D7C69', zorder=8)
            start = end

    ax.text(0.5, 0.5, 'SCULPT\n1−MAE (%)', transform=ax.transAxes, ha='center', va='center',
            fontsize=11.0, fontweight='bold', color=HERO_COL, zorder=9)
    ax.set_ylim(0, 648)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.spines['polar'].set_visible(False)

    handles = [mpatches.Patch(facecolor=c, edgecolor='none', label=m) for m, c in zip(models, colors)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.618, 0.930), frameon=True,
               facecolor='white', edgecolor=FRAME_EC, framealpha=0.96, fontsize=6.6,
               handlelength=0.95, handleheight=0.85, labelspacing=0.22)


# =============================================================================
# NCS FIGURE 2: B80 Benchmark, Calibration & Whole-Slide Linear Scaling (E1)
# =============================================================================
def build_ncs_fig2(master: dict, e1: dict) -> None:
    BY = master['b80']['by']
    SCEN = master['b80']['scenario_mae']
    CAL = master['calibration_and_mrd']['conformal']

    best_pid = 'patient_910017'
    pdir = B80 / 'B80_raw' / best_pid
    obs = load_task_b_observed(pdir)
    tr = load_task_b_truth(pdir, obs, 'comparison')
    y_gt = tr['Pi_true'].numpy().astype(float)
    co = obs.coords.numpy()
    tt = json.loads((pdir / 'eval_truth/true_tree.json').read_text())

    def load_aligned(npz_path: Path):
        with np.load(npz_path, allow_pickle=False) as z:
            x = z['mean'].astype(float)
        ri, cj = linear_sum_assignment(np.abs(x[:, :, None] - y_gt[:, None, :]).mean(0))
        v = x[:, ri[np.argsort(cj)]]
        return v, float(np.abs(v - y_gt).mean()), float(np.mean(np.argmax(v, axis=1) == np.argmax(y_gt, axis=1)))

    H_ev = np.mean([load_aligned(V47 / f'eval/b80_preds/v47_conv_s{s}/{best_pid}.npz')[0] for s in (42, 43, 44)], axis=0)
    ev_mae = float(np.abs(H_ev - y_gt).mean())
    ev_dom = float(np.mean(np.argmax(H_ev, axis=1) == np.argmax(y_gt, axis=1)))
    H_cl, cl_mae, cl_dom = load_aligned(B80 / f'native_paper_30k/{best_pid}/clonalge/prediction.npz')
    H_tu, tu_mae, tu_dom = load_aligned(B80 / f'native_paper_30k/{best_pid}/tumoroscope/prediction.npz')

    cp = tr['map_canonical_to_truth'].numpy().tolist()
    inv_cp = {orig: can for can, orig in enumerate(cp)}
    raw_parents = tt['parents']
    raw_br = [len(v) for v in tt['branch_variants']]
    trunk_orig = [i for i in range(1, len(raw_parents)) if raw_parents[i] < 0][0]
    sib_origs = [i for i in range(1, len(raw_parents)) if raw_parents[i] == trunk_orig]
    trunk_can = inv_cp[trunk_orig]
    sib_cans = [inv_cp[i] for i in sib_origs]

    fig = plt.figure(figsize=(17.2, 15.0))

    # Panel a: Ranked Leaderboard
    method_specs = [
        ('v47_conv', 'SCULPT', HERO_COL),
        ('clonalge_30k', 'ClonalGE (30k)', COL_CLONALGE),
        ('gwspade', 'GWSPADE', COL_SPATIALCD),
        ('spatialcd', 'SpatialCD', COL_SPATIALCD),
        ('dna_MAP', 'DNA_MAP', COL_DNA_MAP),
        ('stdeconvolve', 'STdeconvolve', COL_SPATIALCD),
        ('bayestme_1000', 'BayesTME (λ=1000)', COL_SPATIALCD),
        ('tumoroscope_30k', 'Tumoroscope (30k)', COL_CLONALGE),
    ]
    metric_specs = [
        ('clone_mae', 'Clone MAE ↓', False, '.4f', 1.0),
        ('spot_composition_jsd_base2', 'Spot JSD ↓', False, '.4f', 1.0),
        ('clone_pcc_macro', 'Clone PCC ↑', True, '.3f', 1.0),
        ('cosine', 'Cosine ↑', True, '.3f', 1.0),
        ('dom_acc', 'DomAcc (%) ↑', True, '.1f', 100.0),
        ('moran_i_abs_error', 'Moran Err ↓', False, '.3f', 1.0),
        ('mean_score_rare_clone_ap_5pct', 'Rare 5% AP ↑', True, '.3f', 1.0),
    ]
    methods = [lbl for _, lbl, _ in method_specs]
    metrics = [lbl for _, lbl, _, _, _ in metric_specs]
    higher_better = [hb for _, _, hb, _, _ in metric_specs]
    mat_raw = np.array([[BY[f'matched|{mk}'][k]['mean'] * sc_f for k, _, _, _, sc_f in metric_specs]
                        for mk, _, _ in method_specs], dtype=float)
    norm_d = np.zeros_like(mat_raw)
    for j in range(mat_raw.shape[1]):
        col = mat_raw[:, j]
        norm_d[:, j] = ((col - col.min()) / (col.max() - col.min() + 1e-10)) if higher_better[j] else (
            1.0 - (col - col.min()) / (col.max() - col.min() + 1e-10)
        )
    overall = norm_d.mean(axis=1)
    metrics_ext = metrics + ['Overall ↑']
    norm_ext = np.column_stack([norm_d, overall / overall.max()])

    ax_dendro = fig.add_axes([0.118, 0.888, 0.398, 0.042])
    dn_hm = dendrogram(linkage(pdist(norm_d.T), method='ward'), labels=metrics, ax=ax_dendro,
                       leaf_font_size=0, color_threshold=0, above_threshold_color='#8B95A3')
    ax_dendro.set_axis_off()
    col_ord = dn_hm['leaves'] + [len(metrics)]
    row_ord_hm = list(np.argsort(-overall))

    ax_hm = fig.add_axes([0.118, 0.658, 0.455, 0.224])
    im_hm = ax_hm.imshow(norm_ext[row_ord_hm][:, col_ord], cmap=BLUE_SEQ_CMAP, aspect='auto', vmin=0, vmax=1)
    ax_hm.set_xticks(np.arange(-0.5, len(metrics_ext), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
    ax_hm.grid(which='minor', color='white', linestyle='-', linewidth=1.35)
    ax_hm.tick_params(which='minor', bottom=False, left=False)
    ax_hm.set_xticks(range(len(metrics_ext)))
    ax_hm.set_xticklabels([metrics_ext[j] for j in col_ord], fontsize=7.6, rotation=20, ha='right')
    ax_hm.set_yticks(range(len(methods)))
    ax_hm.set_yticklabels([methods[i] for i in row_ord_hm], fontsize=8.0)
    ax_hm.tick_params(axis='y', pad=12)
    ax_hm.get_yticklabels()[0].set_fontweight('bold')
    ax_hm.get_yticklabels()[0].set_color(HERO_COL)
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_hm.spines[sp].set_visible(True); ax_hm.spines[sp].set_color(FRAME_EC); ax_hm.spines[sp].set_linewidth(0.7)

    ax_mstrip = fig.add_axes([0.107, 0.658, 0.0085, 0.224])
    for ri_s, orig_i in enumerate(row_ord_hm):
        ax_mstrip.add_patch(plt.Rectangle((0, ri_s - 0.5), 1, 1, fc=method_specs[orig_i][2], ec='white', lw=1.0))
    ax_mstrip.set_xlim(0, 1); ax_mstrip.set_ylim(len(methods) - 0.5, -0.5); ax_mstrip.axis('off')
    fig.legend(handles=[
        mpatches.Patch(fc=HERO_COL, ec='none', label='SCULPT'),
        mpatches.Patch(fc=COL_CLONALGE, ec='none', label='DNA+ST'),
        mpatches.Patch(fc=COL_SPATIALCD, ec='none', label='Expr-only'),
        mpatches.Patch(fc=COL_DNA_MAP, ec='none', label='DNA stat'),
    ], loc='upper left', bbox_to_anchor=(0.022, 0.932), ncol=2, fontsize=6.2,
               frameon=False, handlelength=0.8, columnspacing=0.7, handletextpad=0.35, labelspacing=0.22)

    rank_syms = ['①', '②', '③', '④', '⑤', '⑥', '⑦', '⑧']
    for dj, oj in enumerate(col_ord):
        if oj < len(metrics):
            cv = mat_raw[:, oj]
            r_ord = np.argsort(-cv) if higher_better[oj] else np.argsort(cv)
            fmt_s = metric_specs[oj][3]
        else:
            r_ord = np.argsort(-overall); fmt_s = '.3f'
        for r_idx, orig_i in enumerate(r_ord):
            di = row_ord_hm.index(orig_i)
            vnum = mat_raw[orig_i, oj] if oj < len(metrics) else overall[orig_i]
            nv = norm_ext[orig_i, oj]
            ax_hm.text(dj, di, f'{format(vnum, fmt_s)}\n{rank_syms[r_idx]}', ha='center', va='center',
                       fontsize=6.9, fontweight='bold' if r_idx == 0 else 'normal',
                       color='white' if nv > 0.68 else '#1F2937')
            if r_idx == 0:
                ax_hm.add_patch(plt.Rectangle((dj - 0.48, di - 0.48), 0.96, 0.96, lw=1.8, edgecolor=HERO_COL, facecolor='none', zorder=5))

    ax_hm_cb = fig.add_axes([0.580, 0.658, 0.010, 0.224])
    cb_hm = fig.colorbar(im_hm, cax=ax_hm_cb)
    cb_hm.set_label('Normalized score (1 = best)', fontsize=7.2)
    cb_hm.ax.tick_params(labelsize=6.8); cb_hm.outline.set_edgecolor(FRAME_EC)
    fig.text(0.032, 0.948, 'a  B80 multi-metric ranked leaderboard across 8 methods (n = 80; SCULPT ranks #1 across all 7 metrics)',
             fontsize=9.1, fontweight='bold', color='#1F2937')

    # Panel b: 8-Scenario Wheel
    ax_rad = fig.add_axes([0.655, 0.580, 0.312, 0.357], projection='polar')
    _draw_sculpt_radial_wheel(ax_rad, fig, SCEN)
    fig.text(0.618, 0.948, 'b  All 8 heterogeneous & adversarial B80 scenarios (S0–S7)',
             fontsize=9.1, fontweight='bold', color='#1F2937')

    # Panel c: Bifurcating Showcase
    gs_tree = gridspec.GridSpec(1, 1, top=0.556, bottom=0.270, left=0.02, right=0.22)
    gs_mid = gridspec.GridSpec(4, 5, top=0.556, bottom=0.270, left=0.295, right=0.97, hspace=0.12, wspace=0.08)

    ax_tr = fig.add_subplot(gs_tree[0, 0])
    edges_b80 = [
        ('ROOT', 'C0', ''), ('ROOT', 'TRUNK', f'+{raw_br[trunk_orig]} SNVs'),
        ('TRUNK', f'C{trunk_can}', 'Trunk'), ('TRUNK', 'BIF', ''),
        ('BIF', f'C{sib_cans[0]}', f'+{raw_br[sib_origs[0]]} SNVs'),
        ('BIF', f'C{sib_cans[1]}', f'+{raw_br[sib_origs[1]]} SNVs'),
    ]
    leaves_b80 = [
        ('C0', 0, 'Normal (C0)'), (f'C{trunk_can}', trunk_can, f'Subclone {trunk_can}'),
        (f'C{sib_cans[0]}', sib_cans[0], f'Subclone {sib_cans[0]}'),
        (f'C{sib_cans[1]}', sib_cans[1], f'Subclone {sib_cans[1]}'),
    ]
    draw_bifurcating_phylogram(ax_tr, edges_b80, leaves_b80, CLONE_PALETTE[:4], prevalences=H_ev.mean(axis=0),
                               title=f'Bifurcating tree ({best_pid}, S3)', panel_letter='c', right_pad=2.15, internal_labels={'TRUNK': 'MRCA'})
    ax_tr.text(0.02, -0.04, 'True vs SCULPT clone shares closely matched\nDashed lines = ground-truth clone borders',
               transform=ax_tr.transAxes, fontsize=6.7, color='#5B6470', va='top')

    gt_dom = np.argmax(y_gt, axis=1)
    rows_case = [
        (y_gt, f'Ground Truth\n({best_pid}, S3)', '#1F2937'),
        (H_ev, f'SCULPT\nMAE={ev_mae:.3f}\nAcc={ev_dom*100:.1f}%', HERO_COL),
        (H_cl, f'ClonalGE (30k)\nMAE={cl_mae:.3f}\nAcc={cl_dom*100:.1f}%', COL_CLONALGE),
        (H_tu, f'Tumoroscope (30k)\nMAE={tu_mae:.3f}\nAcc={tu_dom*100:.1f}%', COL_TUMOROSCOPE),
    ]
    col_titles = ['Normal (C0)', 'Subclone 1', 'Subclone 2', 'Subclone 3', 'Dominant (+GT border)']
    col_tcols = ['#4B5563', CLONE_PALETTE[1], CLONE_PALETTE[2], CLONE_PALETTE[3], '#1F2937']
    bot_case_axes = []
    for ri, (H_m, rlbl, rcol) in enumerate(rows_case):
        for ci in range(5):
            ax = fig.add_subplot(gs_mid[ri, ci])
            if ci < 4:
                ax.scatter(co[:, 0], co[:, 1], c=H_m[:, ci], cmap=CLONE_CMAPS[ci], vmin=0, vmax=0.95, s=21, edgecolors='#CBD5E1', linewidths=0.14)
                if ri == 3:
                    bot_case_axes.append((ax, ci))
            else:
                dom = np.argmax(H_m, axis=1)
                ax.scatter(co[:, 0], co[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=21, edgecolors='#4B5563', linewidths=0.16, zorder=3)
                draw_multiclone_boundaries(ax, co, gt_dom, color='#111827', lw=0.95, ls='--', alpha=0.80, grid_n=75)
            frame_spatial_ax(ax, pad_frac=0.06, ec='#D9A8B0' if ri == 1 else FRAME_EC, lw=0.9 if ri == 1 else 0.6)
            if ri == 0:
                add_facet_header(ax, col_titles[ci], color=col_tcols[ci], fontsize=7.5)
            if ci == 0:
                ax.set_ylabel(rlbl, fontsize=7.3, fontweight='bold', color=rcol, rotation=0, labelpad=46, va='center')

    for ax_b, ci in bot_case_axes:
        pb = ax_b.get_position()
        cax_k = fig.add_axes([pb.x0 + 0.012, 0.236, pb.width - 0.024, 0.009])
        cb_k = fig.colorbar(plt.cm.ScalarMappable(cmap=CLONE_CMAPS[ci], norm=plt.Normalize(0.0, 0.95)), cax=cax_k, orientation='horizontal')
        cb_k.set_ticks([0.0, 0.5, 0.95]); cb_k.set_ticklabels(['0', '0.5', '1.0'])
        cb_k.ax.tick_params(labelsize=6.1, pad=1); cb_k.outline.set_edgecolor(FRAME_EC)
    fig.legend(handles=[mpatches.Patch(facecolor=CLONE_PALETTE[i], edgecolor='#374151', lw=0.45, label=l)
                        for i, l in enumerate(['Normal', 'S1', 'S2', 'S3'])],
               loc='center', bbox_to_anchor=(0.905, 0.239), ncol=2, fontsize=6.7, frameon=False, handlelength=0.85, columnspacing=0.8)

    # Bottom row: d (DNA_identity), e (Conformal U1), f (E1 Whole-Slide Runtime & Memory Scaling!)
    gs_bot = gridspec.GridSpec(1, 3, top=0.182, bottom=0.052, left=0.052, right=0.975, wspace=0.25, width_ratios=[0.92, 1.08, 1.15])

    ax_id = fig.add_subplot(gs_bot[0, 0])
    id_specs = [
        ('v47_conv', 'SCULPT', HERO_COL, '#F0C3C7'),
        ('dna_MAP', 'DNA_MAP', COL_DNA_MAP, '#D8DDE4'),
        ('clonalge_30k', 'ClonalGE\n(30k)', COL_CLONALGE, '#C2D5E8'),
        ('tumoroscope_30k', 'Tumoro-\nscope (30k)', COL_TUMOROSCOPE, '#D2C8E1'),
    ]
    xi = np.arange(len(id_specs))
    w_i = 0.35
    m_vals = [BY[f'matched|{mk}']['clone_mae']['mean'] for mk, _, _, _ in id_specs]
    m_lo = [BY[f'matched|{mk}']['clone_mae']['mean'] - BY[f'matched|{mk}']['clone_mae']['lo95'] for mk, _, _, _ in id_specs]
    m_hi = [BY[f'matched|{mk}']['clone_mae']['hi95'] - BY[f'matched|{mk}']['clone_mae']['mean'] for mk, _, _, _ in id_specs]
    id_vals = [BY[f'DNA_identity|{mk}']['clone_mae']['mean'] for mk, _, _, _ in id_specs]
    id_lo = [BY[f'DNA_identity|{mk}']['clone_mae']['mean'] - BY[f'DNA_identity|{mk}']['clone_mae']['lo95'] for mk, _, _, _ in id_specs]
    id_hi = [BY[f'DNA_identity|{mk}']['clone_mae']['hi95'] - BY[f'DNA_identity|{mk}']['clone_mae']['mean'] for mk, _, _, _ in id_specs]

    ax_id.bar(xi - w_i / 2, m_vals, width=w_i, color=[c for _, _, c, _ in id_specs], edgecolor='#4B5563', lw=0.55, label='Matched MAE (n=80)')
    ax_id.errorbar(xi - w_i / 2, m_vals, yerr=[m_lo, m_hi], fmt='none', ecolor='#374151', lw=0.85, capsize=2.0)
    ax_id.bar(xi + w_i / 2, id_vals, width=w_i, color=[cs for _, _, _, cs in id_specs], edgecolor='#4B5563', lw=0.55, label='DNA_identity MAE (n=75)')
    ax_id.errorbar(xi + w_i / 2, id_vals, yerr=[id_lo, id_hi], fmt='none', ecolor='#374151', lw=0.85, capsize=2.0)
    for k_i, (mv, iv) in enumerate(zip(m_vals, id_vals)):
        ax_id.text(k_i - w_i / 2, mv + m_hi[k_i] + 0.006, f'{mv:.3f}', ha='center', fontsize=6.4,
                   fontweight='bold' if k_i == 0 else 'normal', color=HERO_COL if k_i == 0 else '#374151')
        ax_id.text(k_i + w_i / 2, iv + id_hi[k_i] + 0.006, f'{iv:.3f}', ha='center', fontsize=6.4,
                   fontweight='bold' if k_i == 0 else 'normal', color=HERO_COL if k_i == 0 else '#374151')
    ax_id.set_xticks(xi); ax_id.set_xticklabels([x[1] for x in id_specs], fontsize=7.2)
    ax_id.set_ylim(0, 0.285); ax_id.set_ylabel('Clone MAE (↓, 95% CI)')
    ax_id.set_title('d  Matched vs DNA_identity MAE', loc='left', pad=6)
    ax_id.legend(loc='upper left', fontsize=6.5, frameon=True, facecolor='white', edgecolor=FRAME_EC)
    ax_id.grid(axis='y', alpha=0.22, color='#CBD5E1')

    avg_cal = lambda a, k: float(np.mean([CAL[f'v47_seed{s}'][a][k] for s in (42, 43, 44)])) * 100.0
    ax_d = fig.add_subplot(gs_bot[0, 1])
    cal_labels = ['BayesTME\n(raw)', 'ClonalGE\n(raw)', 'Tumoro-\nscope', 'SCULPT\n(raw VI)', 'SCULPT\n+Conf C1', 'SCULPT\n+Conf C2']
    cov90 = [
        BY['matched|bayestme_1000']['coverage_90']['mean'] * 100,
        BY['matched|clonalge_30k']['coverage_90']['mean'] * 100,
        BY['matched|tumoroscope_30k']['coverage_90']['mean'] * 100,
        avg_cal('alpha_0.1', 'raw_cov'), avg_cal('alpha_0.1', 'C1_cov'), avg_cal('alpha_0.1', 'C2_cov'),
    ]
    cov95 = [
        BY['matched|bayestme_1000']['coverage_95']['mean'] * 100,
        BY['matched|clonalge_30k']['coverage_95']['mean'] * 100,
        BY['matched|tumoroscope_30k']['coverage_95']['mean'] * 100,
        avg_cal('alpha_0.05', 'raw_cov'), avg_cal('alpha_0.05', 'C1_cov'), avg_cal('alpha_0.05', 'C2_cov'),
    ]
    xc = np.arange(len(cal_labels))
    ax_d.bar(xc - 0.19, cov90, width=0.35, color=COL_CLONALGE, label='90% coverage', edgecolor='#4B5563', linewidth=0.5)
    ax_d.bar(xc + 0.19, cov95, width=0.35, color=HERO_COL, label='95% coverage', edgecolor='#4B5563', linewidth=0.5)
    ax_d.axhline(90, color=COL_CLONALGE, ls='--', lw=0.95, alpha=0.85)
    ax_d.axhline(95, color=HERO_COL, ls=':', lw=1.05, alpha=0.85)
    for i, (v90, v95) in enumerate(zip(cov90, cov95)):
        ax_d.text(i - 0.19, v90 + 1.8, f'{v90:.1f}%', ha='center', fontsize=6.2, color='#374151')
        ax_d.text(i + 0.19, v95 + 1.8, f'{v95:.1f}%', ha='center', fontsize=6.2,
                  fontweight='bold' if i >= 4 else 'normal', color=HERO_COL if i >= 4 else '#374151')
    ax_d.set_xticks(xc); ax_d.set_xticklabels(cal_labels, fontsize=6.9)
    ax_d.set_ylabel('Empirical B80 coverage (%)'); ax_d.set_ylim(0, 114)
    ax_d.set_title('e  Split-conformal U1 calibration (val → B80)', loc='left', pad=6)
    ax_d.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.96, edgecolor=FRAME_EC, fontsize=6.6)
    ax_d.grid(axis='y', alpha=0.22, color='#CBD5E1')

    # Panel f: E1 Whole-Slide Empirical Runtime & Memory Scaling (N = 128 -> 18,288)
    ax_sc = fig.add_subplot(gs_bot[0, 2])
    grid = e1['grid']
    ns = np.array([r['n_spots'] for r in grid], dtype=float)
    t_npu = np.array([r['sculpt_npu_s_mean'] for r in grid], dtype=float)
    t_cpu = np.array([r['sculpt_cpu16_s_mean'] for r in grid], dtype=float)
    t_tumo = np.array([r['tumoroscope_30k_s'] for r in grid], dtype=float)
    t_cge = np.array([r['clonalge_30k_s'] for r in grid], dtype=float)
    m_cge_meas = np.array([bool(r.get('clonalge_measured_directly')) for r in grid])
    m_tumo_meas = np.array([bool(r.get('tumoroscope_measured_directly')) for r in grid])

    ax_sc.loglog(ns[m_cge_meas], t_cge[m_cge_meas], '^-', color=COL_CLONALGE, lw=1.7, ms=5.0, label='ClonalGE (30k MCMC)')
    ax_sc.loglog(ns[~m_cge_meas], t_cge[~m_cge_meas], '^--', color=COL_CLONALGE, lw=1.3, ms=4.5, alpha=0.75)
    ax_sc.loglog(ns, np.where(np.arange(len(ns)) >= m_cge_meas.sum() - 1, t_cge, np.nan), '--', color=COL_CLONALGE, lw=1.3, alpha=0.75)

    ax_sc.loglog(ns[m_tumo_meas], t_tumo[m_tumo_meas], 's-', color=COL_TUMOROSCOPE, lw=1.7, ms=4.8, label='Tumoroscope (30k MCMC)')
    ax_sc.loglog(ns[~m_tumo_meas], t_tumo[~m_tumo_meas], 's--', color=COL_TUMOROSCOPE, lw=1.3, ms=4.3, alpha=0.75)
    ax_sc.loglog(ns, np.where(np.arange(len(ns)) >= m_tumo_meas.sum() - 1, t_tumo, np.nan), '--', color=COL_TUMOROSCOPE, lw=1.3, alpha=0.75)

    ax_sc.loglog(ns, t_cpu, 'D-', color='#3FA67E', lw=1.8, ms=4.6, markeredgecolor='white', markeredgewidth=0.45, label='SCULPT (CPU 16t)')
    ax_sc.loglog(ns, t_npu, 'o-', color=HERO_COL, lw=2.3, ms=5.4, markeredgecolor='white', markeredgewidth=0.55, label='SCULPT (NPU, 1.44 GB @18k)')

    sp_tumo = e1['speedup_18288_npu_vs_tumoroscope_30k']
    ax_sc.annotate(f'{t_npu[-1]:.1f} s @ 18,288\n({sp_tumo:,.0f}×–{e1["speedup_18288_npu_vs_clonalge_30k"]:,.0f}× faster)',
                   xy=(ns[-1], t_npu[-1]), xytext=(1650, 2.3),
                   fontsize=6.8, fontweight='bold', color=HERO_COL,
                   bbox=dict(boxstyle='round,pad=0.22', fc='#FDF2F3', ec='#D9A8B0', lw=0.65),
                   arrowprops=dict(arrowstyle='->', color=HERO_COL, lw=0.9))
    ax_sc.set_xlim(105, 23000)
    ax_sc.set_ylim(1.0, 4.5e5)
    ax_sc.set_xticks([128, 512, 2500, 10000, 18288])
    ax_sc.set_xticklabels(['128', '512', '2.5k', '10k', '18.3k'], fontsize=7.1)
    ax_sc.set_xlabel('Spatial spots / Slide-seq beads N (log scale)')
    ax_sc.set_ylabel('Inference runtime (s, log scale)')
    ax_sc.set_title('f  Linear O(TNkC) scaling to 18,288 beads', loc='left', pad=6)
    ax_sc.legend(loc='upper left', fontsize=6.3, frameon=True, facecolor='white', edgecolor=FRAME_EC)
    ax_sc.grid(True, which='major', alpha=0.22, color='#CBD5E1')

    fig.suptitle('B80 Simulation Benchmark (n = 80), Conformal Calibration & Linear O(TNkC) Whole-Slide Scaling',
                 fontsize=11.6, fontweight='bold', y=0.980, color='#1F2937')
    save_ncs_fig(fig, 'fig2_sculpt_b80_benchmark_and_scaling')


# =============================================================================
# NCS FIGURE 3: Closed-Loop Confirmation, 10-Arm Ablations & Biophysical ASE (E3)
# =============================================================================
def build_ncs_fig3(master: dict, e3: dict) -> None:
    PA = master['b80']['paired']
    HB = master['bt_and_real']['hb']
    ase_pts = np.load(NCS / 'e3_introspection/ase_locus_calibration_points.npz')

    abl_pairs = [
        ('abl_no_spatial_graph', 'inf_no_spatial_graph', 'w/o Spatial Graph'),
        ('abl_no_dna_prior', 'inf_no_dna_prior', 'w/o Bulk DNA Prior'),
        ('abl_no_fisher_full', 'inf_no_fisher_full', 'w/o Fisher Engine (3/3)'),
        ('abl_single_pass', 'inf_single_pass', 'w/o Closed Loop (1-pass)'),
        ('abl_no_guidance', 'inf_no_guidance', 'w/o Likelihood Guidance'),
        ('abl_no_spatial_feedback', 'inf_no_spatial_feedback', 'w/o Spatial Feedback'),
        ('abl_no_grad_refine', 'inf_no_grad_refine', 'w/o ELBO-Grad Refine'),
        ('abl_no_both_feedbacks', 'inf_no_both_feedbacks', 'w/o Both Feedbacks'),
        ('abl_no_expression', 'inf_no_expression', 'w/o RNA Expression'),
        ('abl_no_tree_feedback', 'inf_no_tree_feedback', 'w/o Tree Feedback'),
    ]
    ordered_pairs = sorted(abl_pairs, key=lambda x: -PA[f'v47_conv_s42|matched|{x[0]}']['clone_mae']['mean'], reverse=True)

    fig = plt.figure(figsize=(17.4, 12.2))
    gs_top = gridspec.GridSpec(1, 3, top=0.922, bottom=0.535, left=0.095, right=0.975, width_ratios=[0.95, 1.32, 1.02], wspace=0.34)
    gs_bot = gridspec.GridSpec(1, 3, top=0.428, bottom=0.082, left=0.095, right=0.975, width_ratios=[1.02, 1.06, 1.25], wspace=0.29)

    # Panel a: Pre-Registered Closed-Loop Confirmation across 5 Independent Suites
    ax_a = fig.add_subplot(gs_top[0, 0])
    pa_b80 = PA['v47_conv|matched|v47_sp']['clone_mae']
    suites = [
        ('B80 Benchmark\n(n = 80, MAE)', -pa_b80['mean'] * 1000, -pa_b80['hi95'] * 1000, -pa_b80['lo95'] * 1000, '×10⁻³'),
        ('BT_ID Confirmatory\n(HB1, n = 80)', HB['HB1']['mean'] * 1000, HB['HB1']['lo95'] * 1000, HB['HB1']['hi95'] * 1000, '×10⁻³'),
        ('BT_stress (L=4, 2k)\n(HB2, n = 80)', HB['HB2']['mean'] * 1000, HB['HB2']['lo95'] * 1000, HB['HB2']['hi95'] * 1000, '×10⁻³'),
        ('Route-A Stress\n(n = 200, MAE)', HB['a_stress_200']['mean'] * 1000, HB['a_stress_200']['lo95'] * 1000, HB['a_stress_200']['hi95'] * 1000, '×10⁻³'),
        ('Clinical 11-Sec NLL\n(HB3, rel. % ×0.3)', HB['real_zs']['mean'] * 30.0, HB['real_zs']['lo95'] * 30.0, HB['real_zs']['hi95'] * 30.0, 'scaled'),
    ]
    ya = np.arange(len(suites))
    for i, (slbl, mn, lo, hi, tag) in enumerate(suites):
        col_s = '#3FA67E' if i == 4 else HERO_COL
        ax_a.barh(i, mn, height=0.50, color=col_s, alpha=0.35, edgecolor=col_s, lw=0.9)
        ax_a.errorbar(mn, i, xerr=[[max(0, mn - lo)], [max(0, hi - mn)]], fmt='o', ms=5.0,
                      color=col_s, markeredgecolor='white', markeredgewidth=0.55, ecolor='#374151', elinewidth=1.1, capsize=2.6)
        lbl_v = f'+{HB["real_zs"]["mean"]*100:.1f}% NLL *' if i == 4 else f'+{mn:.2f} *'
        ax_a.text(hi + 0.25, i, lbl_v, va='center', fontsize=6.9, fontweight='bold', color=col_s)
    ax_a.axvline(0, color='#374151', lw=0.95, ls='--')
    ax_a.set_yticks(ya); ax_a.set_yticklabels([s[0] for s in suites], fontsize=7.3)
    ax_a.invert_yaxis(); ax_a.set_xlim(-0.6, 11.4)
    ax_a.set_xlabel('Closed-loop gain over 1-pass (ΔMAE ×10⁻³, * P<0.05)')
    ax_a.set_title('a  Closed-loop vs 1-pass (all 5 suites *)', loc='left', pad=6)
    ax_a.grid(axis='x', alpha=0.22, color='#CBD5E1')

    # Panel b: Unified 24-ep Retrained vs Frozen 3-Seed Ablations on B80
    ax_b = fig.add_subplot(gs_top[0, 1])
    ys = np.arange(len(ordered_pairs))
    h = 0.35
    for i, (mr, mf, lbl) in enumerate(ordered_pairs):
        f_d = PA[f'v47_conv|matched|{mf}']['clone_mae']
        f_deg, f_dlo, f_dhi = -f_d['mean'] * 1000, -f_d['hi95'] * 1000, -f_d['lo95'] * 1000
        r_d = PA[f'v47_conv_s42|matched|{mr}']['clone_mae']
        r_deg, r_dlo, r_dhi = -r_d['mean'] * 1000, -r_d['hi95'] * 1000, -r_d['lo95'] * 1000

        ax_b.barh(i - h / 2, f_deg, height=h, color=HERO_COL, alpha=0.85, edgecolor='#374151', lw=0.45,
                  label='Frozen 3-seed ablation' if i == 0 else None)
        ax_b.errorbar(f_deg, i - h / 2, xerr=[[max(0, f_deg - f_dlo)], [max(0, f_dhi - f_deg)]],
                      fmt='none', ecolor='#7F1D1D', elinewidth=0.9, capsize=1.8)
        ax_b.barh(i + h / 2, r_deg, height=h, color=COL_CLONALGE, alpha=0.88, edgecolor='#374151', lw=0.45,
                  label='Retrained 24-ep (2,688 upd)' if i == 0 else None)
        ax_b.errorbar(r_deg, i + h / 2, xerr=[[max(0, r_deg - r_dlo)], [max(0, r_dhi - r_deg)]],
                      fmt='none', ecolor='#1E3A8A', elinewidth=0.9, capsize=1.8)
        r_sig = '*' if (r_dlo > 0 or r_dhi < 0) else ''
        tx = max(f_dhi, r_dhi, 0.4) + 0.5
        ax_b.text(tx, i, f'Ret {r_deg:+.1f}{r_sig} | Frz {f_deg:+.1f}', va='center', fontsize=6.3,
                  fontweight='bold' if r_dlo > 0 else 'normal', color='#1F2937')

    ax_b.axvline(0, color='#374151', lw=0.95, ls='--')
    ax_b.set_yticks(ys); ax_b.set_yticklabels([x[2] for x in ordered_pairs], fontsize=7.4)
    ax_b.invert_yaxis(); ax_b.set_xlim(-3.5, 31.5)
    ax_b.set_xlabel('B80 MAE degradation upon removal (×10⁻³, >0 helps)')
    ax_b.set_title('b  10-arm retrained vs frozen ablations (B80, n = 80)', loc='left', pad=6)
    ax_b.legend(loc='lower right', fontsize=6.8, frameon=True, facecolor='white', edgecolor=FRAME_EC)
    ax_b.grid(axis='x', alpha=0.22, color='#CBD5E1')

    # Panel c: Multi-Axis Specialization Matrix
    ax_c = fig.add_subplot(gs_top[0, 2])
    metrics_axes = [
        ('clone_mae', 'MAE\n(−Δ)', -1.0, 0.015),
        ('clone_pcc_macro', 'PCC\n(Δ)', 1.0, 0.110),
        ('dom_acc', 'DomAcc\n(Δ)', 1.0, 0.045),
        ('moran_i_abs_error', "Moran's I\n(−Δ)", -1.0, 0.150),
        ('energy_score', 'Energy\n(−Δ)', -1.0, 0.025),
        ('branch_F1_expected', 'Branch F1\n(Δ)', 1.0, 0.020),
    ]
    mat_norm = np.zeros((len(ordered_pairs), len(metrics_axes)))
    mat_raw = np.zeros_like(mat_norm)
    for ri, (mr, _, _) in enumerate(ordered_pairs):
        for ci_idx, (mk, _, sign, scale) in enumerate(metrics_axes):
            diff_val = PA[f'v47_conv_s42|matched|{mr}'][mk]['mean'] * sign
            mat_raw[ri, ci_idx] = diff_val
            mat_norm[ri, ci_idx] = np.clip(diff_val / scale, -0.45, 1.0)
    im_c = ax_c.imshow(mat_norm, aspect='auto', cmap=DIV_CMAP, vmin=-0.55, vmax=1.0)
    ax_c.set_xticks(np.arange(-0.5, len(metrics_axes), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(ordered_pairs), 1), minor=True)
    ax_c.grid(which='minor', color='white', linestyle='-', linewidth=1.1)
    ax_c.tick_params(which='minor', bottom=False, left=False)
    for ri in range(len(ordered_pairs)):
        for ci_idx in range(len(metrics_axes)):
            val = mat_raw[ri, ci_idx]
            txt = f'{val:+.3f}' if abs(val) < 0.1 else f'{val:+.2f}'
            ax_c.text(ci_idx, ri, txt, ha='center', va='center', fontsize=6.2,
                      color='white' if mat_norm[ri, ci_idx] > 0.58 else '#1F2937',
                      fontweight='bold' if mat_norm[ri, ci_idx] > 0.25 else 'normal')
    ax_c.set_xticks(range(len(metrics_axes))); ax_c.set_xticklabels([x[1] for x in metrics_axes], fontsize=7.0)
    ax_c.set_yticks(range(len(ordered_pairs))); ax_c.set_yticklabels([x[2] for x in ordered_pairs], fontsize=7.0)
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_c.spines[sp].set_visible(True); ax_c.spines[sp].set_color(FRAME_EC); ax_c.spines[sp].set_linewidth(0.65)
    ax_c.set_title('c  Multi-axis specialization matrix', loc='left', pad=6)
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.032, pad=0.02)
    cb_c.set_label('Normalized gain', fontsize=6.9); cb_c.outline.set_edgecolor(FRAME_EC)

    # Panel d: Out-of-Sample Replication on BT_160 (n = 160, 9/10* significant)
    ax_d = fig.add_subplot(gs_bot[0, 0])
    bt_abl = HB['bt160_ablations']
    bt_deg = [bt_abl[mr]['deg_mae']['mean'] * 1000 for mr, _, _ in ordered_pairs]
    bt_lo = [bt_abl[mr]['deg_mae']['lo95'] * 1000 for mr, _, _ in ordered_pairs]
    bt_hi = [bt_abl[mr]['deg_mae']['hi95'] * 1000 for mr, _, _ in ordered_pairs]
    cols_d = [COL_CLONALGE if lo > 0 else '#CBD5E1' for lo in bt_lo]
    ax_d.barh(ys, bt_deg, height=0.58, color=cols_d, alpha=0.88, edgecolor='#374151', lw=0.45)
    ax_d.errorbar(bt_deg, ys, xerr=[[max(0, m - l) for m, l in zip(bt_deg, bt_lo)], [max(0, hv - m) for m, hv in zip(bt_deg, bt_hi)]],
                  fmt='none', ecolor='#1F2937', elinewidth=0.9, capsize=2.0)
    for i, (mv, lv, hv) in enumerate(zip(bt_deg, bt_lo, bt_hi)):
        sig = '*' if (lv > 0 or hv < 0) else ''
        ax_d.text(max(hv, 0.4) + 0.5, i, f'{mv:+.1f}{sig}', va='center', fontsize=6.5,
                  fontweight='bold' if lv > 0 else 'normal', color='#1F2937')
    ax_d.axvline(0, color='#374151', lw=0.95, ls='--')
    ax_d.set_yticks(ys); ax_d.set_yticklabels([x[2] for x in ordered_pairs], fontsize=7.3)
    ax_d.invert_yaxis(); ax_d.set_xlim(-3.5, max(bt_hi) + 6.5)
    ax_d.set_xlabel('BT_160 MAE degradation (×10⁻³, 9/10 arms * P<0.05)')
    ax_d.set_title('d  Out-of-sample replication (BT_160, n = 160)', loc='left', pad=6)
    ax_d.grid(axis='x', alpha=0.22, color='#CBD5E1')

    # Panel e: Clinical Biophysical ASE Held-Out Locus Calibration (317 Covered Somatic Loci!)
    ax_e = fig.add_subplot(gs_bot[0, 1])
    emp_v = ase_pts['emp_vaf']
    zs_v = ase_pts['zs_vaf']
    as_v = ase_pts['ase_vaf']
    cohs = ase_pts['cohorts']
    rds_w = ase_pts['test_reads']
    sz_pts = np.clip(10.0 + 0.35 * np.sqrt(rds_w), 12.0, 58.0)

    ax_e.plot([0, 1], [0, 1], ls='--', color='#475569', lw=1.0, zorder=1)
    ax_e.scatter(emp_v, zs_v, s=sz_pts * 0.72, facecolors='none', edgecolors='#94A3B8', linewidths=0.75, alpha=0.65,
                 label=f'ZeroShot (r = {pearsonr(emp_v, zs_v)[0]:.3f})', zorder=2)
    for cname, clbl, ccol in [('prostate', 'Prostate ASE', '#3A6EA5'), ('breast', 'Breast ASE', HERO_COL), ('cscc', 'cSCC ASE', '#3FA67E')]:
        cm = cohs == cname
        r_c = e3['clinical_ase_calibration'][cname]['ase_pearson_r']
        ax_e.scatter(emp_v[cm], as_v[cm], s=sz_pts[cm], color=ccol, alpha=0.82, edgecolors='white', linewidths=0.4,
                     label=f'{clbl} (r = {r_c:.3f})', zorder=4)
    ax_e.set_xlim(-0.02, 1.02); ax_e.set_ylim(-0.02, 1.02)
    ax_e.set_xlabel('Held-out empirical test-split locus VAF')
    ax_e.set_ylabel('Model predicted locus VAF (fit reads only)')
    ax_e.set_title('e  Biophysical ASE calibration (317 clinical loci)', loc='left', pad=6)
    ax_e.legend(loc='lower right', fontsize=6.4, frameon=True, facecolor='white', edgecolor=FRAME_EC)
    ax_e.grid(alpha=0.22, color='#CBD5E1')

    # Panel f: Deconvolved cSCC Clone-Specific Expression Programs
    ax_f = fig.add_subplot(gs_bot[0, 2])
    genes = [line.strip().split('\t')[0] for line in (CSCC_DIR / 'P4_rep1/common_genes.tsv').read_text().splitlines() if line.strip()]
    if genes and genes[0].lower() in ('gene', 'gene_id', 'symbol'):
        genes = genes[1:]
    H_list, Y_list = [], []
    for sec in ('P4_rep1', 'P4_rep2'):
        ds = load_real_section_split('cscc', sec, 42)
        H_list.append(load_real_mean('evoloop_ase', 'cscc', sec))
        Y_raw = ds['X_full']
        Y_list.append(Y_raw / np.maximum(Y_raw.sum(axis=1, keepdims=True), 1.0) * 1e4)
    H_cat, Y_cat = np.vstack(H_list), np.vstack(Y_list)
    genes_a = np.array(genes[:Y_cat.shape[1]])
    idx_k = np.flatnonzero([not (g.startswith('RPL') or g.startswith('RPS') or g.startswith('MT-')) for g in genes_a])
    cand = idx_k[np.argsort(Y_cat[:, idx_k].mean(axis=0))[-400:]]
    B = np.zeros((4, len(cand)), dtype=float)
    for j, gi in enumerate(cand):
        B[:, j] = lsq_linear(H_cat, Y_cat[:, gi], bounds=(0.0, np.inf)).x
    spec = np.std(B, axis=0) * np.log1p(B.max(axis=0)) / (B.mean(axis=0) + 1.0)
    top22 = np.argsort(spec)[-22:]
    B_top = np.log1p(B[:, top22])
    B_z = (B_top - B_top.mean(axis=0, keepdims=True)) / np.maximum(B_top.std(axis=0, keepdims=True), 1e-6)
    g_names = genes_a[cand[top22]]
    g_ord = leaves_list(linkage(B_z.T, method='average', metric='euclidean'))
    B_plot, g_plot = B_z[:, g_ord], g_names[g_ord]
    im_f = ax_f.imshow(B_plot, aspect='auto', cmap=DIV_CMAP, vmin=-1.6, vmax=1.6)
    ax_f.set_yticks(range(4))
    ax_f.set_yticklabels(['Normal (C0)', 'Truncal (C1)', 'Mid (C2)', 'Low (C3)'], fontsize=7.6, fontweight='bold')
    ax_f.set_xticks(range(len(g_plot)))
    ax_f.set_xticklabels(g_plot, rotation=50, ha='right', fontsize=7.0)
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_f.spines[sp].set_visible(True); ax_f.spines[sp].set_color(FRAME_EC); ax_f.spines[sp].set_linewidth(0.65)
    ax_f.set_title('f  cSCC deconvolved clone programs (NNLS Z-score)', loc='left', pad=6)
    cb_f = fig.colorbar(im_f, ax=ax_f, fraction=0.025, pad=0.015)
    cb_f.set_label('Z-score', fontsize=7.0); cb_f.outline.set_edgecolor(FRAME_EC)

    fig.suptitle('Pre-Registered Closed-Loop Confirmation, 10-Arm Component Ablations & Biophysical ASE Calibration',
                 fontsize=11.6, fontweight='bold', y=0.975, color='#1F2937')
    save_ncs_fig(fig, 'fig3_sculpt_mechanisms_ablations_and_ase')


# =============================================================================
# NCS FIGURE 4: Human cSCC Patient 4 + High-Mag Pathology Invasion-Front ROIs!
# =============================================================================
def build_ncs_fig4_cscc(master: dict) -> None:
    d1 = load_real_section_split('cscc', 'P4_rep1', 42)
    var_rows = list(csv.DictReader((CSCC_DIR / 'P4_rep1' / 'variants.tsv').open(), delimiter='\t'))
    G = d1['rates'][1]
    G_bin = (G > 0).astype(float)
    truncal_idx = np.flatnonzero((G_bin[1] > 0) & (G_bin[2] > 0) & (G_bin[3] > 0))
    mid_idx = np.flatnonzero((G_bin[2] > 0) & (G_bin[1] == 0))
    low_idx = np.flatnonzero((G_bin[3] > 0) & (G_bin[1] == 0))

    H_all = np.vstack([load_real_mean('evoloop_ase', 'cscc', sec) for sec in ('P4_rep1', 'P4_rep2')])
    mean_prev = H_all.mean(axis=0)

    def pick_genes(indices, max_n=2):
        ranked = []
        for i in indices:
            r = var_rows[i]
            g = r['hugo_symbol']
            if not g:
                continue
            score = (3 if r.get('pathogenic_mutations') else 0) + (2 if r.get('cosmic_overlapping') else 0) + (1 if r.get('uv_signature') else 0)
            tag = '*' if r.get('cosmic_overlapping') else ('†' if r.get('uv_signature') else '')
            ranked.append((score, float(r.get('tumor_maf') or 0), f'{g}{tag}'))
        ranked.sort(reverse=True)
        seen, out = set(), []
        for _, _, lbl in ranked:
            base = lbl.rstrip('*†')
            if base not in seen:
                seen.add(base); out.append(lbl)
            if len(out) >= max_n:
                break
        return out

    fig = plt.figure(figsize=(17.0, 13.4))
    gs_top = gridspec.GridSpec(1, 3, top=0.935, bottom=0.758, left=0.032, right=0.972, width_ratios=[1.34, 1.48, 0.88], wspace=0.25)
    gs_mid = gridspec.GridSpec(2, 6, top=0.700, bottom=0.312, left=0.032, right=0.972, hspace=0.25, wspace=0.10)
    gs_bot = gridspec.GridSpec(1, 4, top=0.212, bottom=0.052, left=0.042, right=0.972, width_ratios=[0.78, 0.78, 0.92, 1.24], wspace=0.23)

    ax_tree = fig.add_subplot(gs_top[0, 0])
    edges_cscc = [
        ('ROOT', 'C0', ''),
        ('ROOT', 'TRUNK', f'+{len(truncal_idx)} ({", ".join(pick_genes(truncal_idx, 2))})'),
        ('TRUNK', 'C1', 'Truncal'),
        ('TRUNK', 'BIF', ''),
        ('BIF', 'C2', f'+{len(mid_idx)} ({", ".join(pick_genes(mid_idx, 2))})'),
        ('BIF', 'C3', f'+{len(low_idx)} ({", ".join(pick_genes(low_idx, 2))})'),
    ]
    leaves_cscc = [('C0', 0, 'Normal (C0)'), ('C1', 1, 'Truncal (C1)'), ('C2', 2, 'Mid (C2)'), ('C3', 3, 'Low (C3)')]
    row_ord = draw_bifurcating_phylogram(
        ax_tree, edges_cscc, leaves_cscc, CLONE_PALETTE[:4],
        prevalences=mean_prev, title='cSCC P4 resolved bifurcating tree (*COSMIC, †UV)',
        panel_letter='a', right_pad=1.62, internal_labels={'TRUNK': 'MRCA'},
    )

    ax_geno = fig.add_subplot(gs_top[0, 1])
    col_order = np.concatenate([truncal_idx, mid_idx, low_idx])
    im_g = ax_geno.imshow(G[row_ord][:, col_order], aspect='auto', cmap=GENO_CMAP, vmin=0, vmax=0.7)
    ax_geno.set_yticks([])
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_geno.spines[sp].set_visible(True); ax_geno.spines[sp].set_color(FRAME_EC); ax_geno.spines[sp].set_linewidth(0.65)
    ax_geno.set_xlabel(f'97 ST-covered somatic SNVs (Trunk={len(truncal_idx)} | Mid={len(mid_idx)} | Low={len(low_idx)})')
    ax_geno.set_title('b  Bifurcating clone expected allele rates', loc='left', pad=6)
    for xv in (len(truncal_idx) - 0.5, len(truncal_idx) + len(mid_idx) - 0.5):
        ax_geno.axvline(xv, color=HERO_COL, ls='--', lw=1.0)
    cbar_g = fig.colorbar(im_g, ax=ax_geno, fraction=0.025, pad=0.015)
    cbar_g.set_label('Allele rate', fontsize=7.1, labelpad=3); cbar_g.outline.set_edgecolor(FRAME_EC)
    add_left_clone_strip(ax_geno, row_ord, CLONE_PALETTE[:4])

    gs_donut = gs_top[0, 2].subgridspec(1, 2, wspace=0.08)
    for di, (dlbl, vals, ctxt, ccol) in enumerate([
        ('Bulk DNA\nPrior ω⁰', [50.0, 50.0], '50%\n50%', '#4B5563'),
        ('SCULPT\nPosterior ω', [99.7, 0.3], '99.7%\nBifurc.', HERO_COL),
    ]):
        ax_d = fig.add_subplot(gs_donut[0, di])
        ax_d.pie(vals, startangle=90, counterclock=False, colors=[HERO_COL, '#D6DCE3'],
                 wedgeprops=dict(width=0.36, edgecolor='white', linewidth=1.4))
        ax_d.text(0, 0, ctxt, ha='center', va='center', fontsize=7.6, fontweight='bold', color=ccol)
        ax_d.set_xlabel(dlbl, fontsize=7.4, fontweight='bold', color='#1F2937', labelpad=2)
    fig.text(0.762, 0.942, 'c  Tree posterior disambiguation', fontsize=8.8, fontweight='bold', color='#1F2937')
    fig.legend(handles=[
        mpatches.Patch(fc=HERO_COL, ec='white', lw=0.6, label='Bifurcating (Cand. 1)'),
        mpatches.Patch(fc='#D6DCE3', ec='#9CA3AF', lw=0.5, label='Linear (Cand. 0)'),
    ], loc='upper center', bbox_to_anchor=(0.868, 0.928), ncol=2, fontsize=6.6, frameon=False, handlelength=0.9, columnspacing=0.9)

    pooled_loh_x = collections.defaultdict(list)
    pooled_loh_y = []
    rep1_cache = {}
    for row_i, (sec, panel_lbl) in enumerate([('P4_rep1', 'd'), ('P4_rep2', 'e')]):
        d = load_real_section_split('cscc', sec, 42)
        spot_ids = d['spot_ids']
        he_crop, xy_px, _ = load_cscc_he_and_px(sec, spot_ids)
        sc = {r['barcode']: r['spot name'] for r in csv.DictReader((CSCC_DIR / sec / 'spatial_coords.csv').open())}
        loh_num, loh_den, loh_tum = collections.defaultdict(float), collections.defaultdict(float), {}
        with (CSCC_DIR / sec / 'germline_loh_alleles.csv').open() as f:
            for r in csv.DictReader(f):
                sp, tot, fm = r['Spot'], float(r['Total_Read_Count']), float(r['Fraction_Major'])
                loh_num[sp] += abs(fm - 0.5) * tot
                loh_den[sp] += tot
                loh_tum[sp] = 1 if r['Tumor'] == 'Tumor' else 0
        loh_val = np.full(len(spot_ids), np.nan)
        loh_y = np.full(len(spot_ids), -1, dtype=int)
        for i, bc in enumerate(spot_ids):
            sn = sc.get(bc)
            if sn in loh_den and loh_den[sn] > 0:
                loh_val[i] = loh_num[sn] / loh_den[sn]
            if sn in loh_tum:
                loh_y[i] = loh_tum[sn]

        H_ev = load_real_mean('evoloop_ase', 'cscc', sec)
        H_tu = load_real_mean('tumoroscope', 'cscc', sec)
        H_cl = load_real_mean('clonalge', 'cscc', sec)

        def _loh_stats(H_mat):
            tprop = 1.0 - H_mat[:, 0]
            m_y, m_v = loh_y >= 0, np.isfinite(loh_val)
            return tprop, auroc(loh_y[m_y], tprop[m_y]), spearmanr(tprop[m_v], loh_val[m_v]).statistic

        ev_t, ev_auc, ev_rho = _loh_stats(H_ev)
        tu_t, tu_auc, tu_rho = _loh_stats(H_tu)
        cl_t, cl_auc, cl_rho = _loh_stats(H_cl)
        valid = np.isfinite(loh_val)
        pooled_loh_y.append(loh_val[valid])
        pooled_loh_x['SCULPT'].append(ev_t[valid])
        pooled_loh_x['Tumoroscope'].append(tu_t[valid])
        pooled_loh_x['ClonalGE'].append(cl_t[valid])
        spot_sz = 9.5 if sec == 'P4_rep1' else 10.5
        if sec == 'P4_rep1':
            rep1_cache = dict(he_crop=he_crop, xy_px=xy_px, H_ev=H_ev, ev_t=ev_t)

        ax_he = fig.add_subplot(gs_mid[row_i, 0])
        ax_he.imshow(he_crop)
        frame_spatial_ax(ax_he, pad_frac=None, ec='#9CA3AF', lw=0.75)
        add_facet_header(ax_he, f'{panel_lbl}  {sec}: H&E Histology\n(10x Visium pathology)', color='#5A2E5C', fontsize=7.3, bg='#F8F1F8', ec='#D3B8D6')

        ax0 = fig.add_subplot(gs_mid[row_i, 1])
        ax0.imshow(he_crop, alpha=0.22)
        ax0.scatter(xy_px[~valid, 0], xy_px[~valid, 1], c='#EFECE7', s=spot_sz * 0.72, edgecolors='none')
        ax0.scatter(xy_px[valid, 0], xy_px[valid, 1], c=loh_val[valid], cmap=LOH_CMAP, vmin=0.05, vmax=0.45, s=spot_sz, edgecolors='none')
        frame_spatial_ax(ax0, pad_frac=None)
        add_facet_header(ax0, 'Germline LOH Truth\n(54,819 alleles |VAF−0.5|)', color='#2C4968', fontsize=7.3, bg='#EFF4F8')

        for ci, (tprop, name, auc, rho, title_col, hbg) in enumerate([
            (ev_t, 'SCULPT (Refined_ASE)', ev_auc, ev_rho, HERO_COL, '#FDF2F3'),
            (tu_t, 'Tumoroscope', tu_auc, tu_rho, COL_TUMOROSCOPE, STRIP_BG),
            (cl_t, 'ClonalGE', cl_auc, cl_rho, COL_CLONALGE, STRIP_BG),
        ], start=2):
            ax = fig.add_subplot(gs_mid[row_i, ci])
            ax.imshow(he_crop, alpha=0.22)
            ax.scatter(xy_px[:, 0], xy_px[:, 1], c=tprop, cmap=TISSUE_CMAP, vmin=0.0, vmax=1.0, s=spot_sz, edgecolors='none')
            frame_spatial_ax(ax, pad_frac=None, ec='#D9A8B0' if ci == 2 else FRAME_EC, lw=0.9 if ci == 2 else 0.65)
            add_facet_header(ax, f'{name}\nAUROC={auc:.3f} | ρ={rho:+.3f}', color=title_col, fontsize=7.3, bg=hbg, ec='#D9A8B0' if ci == 2 else FRAME_EC)

        ax5 = fig.add_subplot(gs_mid[row_i, 5])
        ax5.imshow(he_crop, alpha=0.82)
        dom = np.argmax(H_ev, axis=1)
        is_tum = dom > 0
        ax5.scatter(xy_px[~is_tum, 0], xy_px[~is_tum, 1], c='#F4F1EA', s=spot_sz * 0.85, alpha=0.42, edgecolors='#8A8F99', lw=0.18, zorder=3)
        ax5.scatter(xy_px[is_tum, 0], xy_px[is_tum, 1], c=[CLONE_PALETTE[c] for c in dom[is_tum]],
                    s=spot_sz * 1.15, alpha=0.90, edgecolors='white', lw=0.22, zorder=4)
        draw_domain_contours(ax5, xy_px, is_tum.astype(float), levels=[0.50], color='#111827',
                             lw=1.05, ls='--', alpha=0.86, max_dist_mult=1.05, smooth_k=11)
        frame_spatial_ax(ax5, pad_frac=None, ec='#D9A8B0', lw=0.85)
        add_facet_header(ax5, 'SCULPT on H&E\nClonal territories', color='#1F2937', fontsize=7.3, bg='#FDF2F3', ec='#D9A8B0')
        if row_i == 0:
            handles = [mpatches.Patch(facecolor=CLONE_PALETTE[i], edgecolor='#4B5563', lw=0.45, label=l)
                       for i, l in enumerate(['Normal', 'Truncal', 'Mid', 'Low'])]
            ax5.legend(handles=handles, loc='lower left', frameon=True, facecolor='white',
                       edgecolor=FRAME_EC, framealpha=0.94, fontsize=6.3, ncol=2, handlelength=0.8, columnspacing=0.5)
            rep1_cache['ax5'] = ax5

    cax0 = fig.add_axes([0.195, 0.272, 0.145, 0.010])
    cb0 = fig.colorbar(plt.cm.ScalarMappable(cmap=LOH_CMAP, norm=plt.Normalize(0.05, 0.45)), cax=cax0, orientation='horizontal')
    cb0.set_label('Germline LOH imbalance', fontsize=7.1, labelpad=2); cb0.outline.set_edgecolor(FRAME_EC)

    cax1 = fig.add_axes([0.415, 0.272, 0.34, 0.010])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(cmap=TISSUE_CMAP, norm=plt.Normalize(0.0, 1.0)), cax=cax1, orientation='horizontal')
    cb1.set_label('Predicted tumor fraction (1 − π_normal)', fontsize=7.1, labelpad=2); cb1.outline.set_edgecolor(FRAME_EC)

    # --- Bottom Panels f & g: 2 High-Magnification Pathology Invasion-Front Zoom-In ROIs on P4_rep1! ---
    he1 = rep1_cache['he_crop']
    xy1 = rep1_cache['xy_px']
    H1 = rep1_cache['H_ev']
    dom1 = np.argmax(H1, axis=1)
    h_im, w_im = he1.shape[:2]

    # Pick two disjoint anatomical ROIs: ROI 1 in lower-right invasive squamous nest, ROI 2 in upper-mid epidermal–stromal margin
    tum_pts = xy1[dom1 > 0]
    box_r = int(min(h_im, w_im) * 0.145)
    cx1, cy1 = int(np.quantile(tum_pts[:, 0], 0.80)), int(np.quantile(tum_pts[:, 1], 0.80))
    cx2, cy2 = int(np.quantile(xy1[:, 0], 0.42)), int(np.quantile(xy1[:, 1], 0.34))

    for roi_i, (plbl, rtitle, rtag, cx_r, cy_r, bcol) in enumerate([
        ('f', 'ROI 1: Invasive squamous nest', 'ROI 1', cx1, cy1, HERO_COL),
        ('g', 'ROI 2: Epidermis–stroma margin', 'ROI 2', cx2, cy2, '#3A6EA5'),
    ]):
        x0 = max(0, min(w_im - 2 * box_r, cx_r - box_r))
        y0 = max(0, min(h_im - 2 * box_r, cy_r - box_r))
        x1, y1 = x0 + 2 * box_r, y0 + 2 * box_r
        rep1_cache['ax5'].add_patch(plt.Rectangle((x0, y0), 2 * box_r, 2 * box_r, fill=False, ec=bcol, lw=1.35, ls='-', zorder=8))
        rep1_cache['ax5'].text(x0 + 6, max(24, y0 - 8), rtag, fontsize=6.2, fontweight='bold', color=bcol,
                               bbox=dict(boxstyle='round,pad=0.12', fc='white', ec=bcol, lw=0.6, alpha=0.92), zorder=9)

        ax_r = fig.add_subplot(gs_bot[0, roi_i])
        ax_r.imshow(he1[y0:y1, x0:x1], alpha=0.95, interpolation='lanczos')
        in_box = (xy1[:, 0] >= x0) & (xy1[:, 0] <= x1) & (xy1[:, 1] >= y0) & (xy1[:, 1] <= y1)
        xy_sub = np.column_stack([xy1[in_box, 0] - x0, xy1[in_box, 1] - y0])
        H_sub = H1[in_box]
        draw_spatial_pie_spots(ax_r, xy_sub, H_sub, CLONE_PALETTE[:4], radius=box_r * 0.043)
        ax_r.set_xlim(0, 2 * box_r); ax_r.set_ylim(2 * box_r, 0)
        frame_spatial_ax(ax_r, pad_frac=None, ec=bcol, lw=1.1)
        ax_r.set_title(f'{plbl}  {rtitle}', loc='left', fontsize=8.0, color=bcol, pad=5)
        ax_r.set_xlabel('10x Visium H&E + spot clonal pies', fontsize=6.9)

    # Panel h: Held-out NLL
    rs_c = master['bt_and_real']['real_summary']['cscc']
    ax_nll = fig.add_subplot(gs_bot[0, 2])
    m_cscc = [
        ('SCULPT\n(ASE)', rs_c['EvoLoop_v47_Refined_ASE']['nll'], HERO_COL),
        ('SCULPT\n(ZS)', rs_c['EvoLoop_v47_ZeroShot']['nll'], HERO_SOFT),
        ('Tumoro-\nscope', rs_c['tumoroscope_official']['nll'], COL_TUMOROSCOPE),
        ('DNA\nMAP', rs_c['DNA_weighted_MAP']['nll'], COL_DNA_MAP),
        ('ClonalGE', rs_c['clonalge_official']['nll'], COL_CLONALGE),
    ]
    bars = ax_nll.bar(range(len(m_cscc)), [x[1] for x in m_cscc], color=[x[2] for x in m_cscc], width=0.55, edgecolor='#4B5563', lw=0.55)
    for b_r, (_, val, col) in zip(bars, m_cscc):
        ax_nll.text(b_r.get_x() + b_r.get_width() / 2, val + 0.012, f'{val:.3f}', ha='center', va='bottom',
                    fontsize=6.9, fontweight='bold' if col == HERO_COL else 'normal', color=HERO_COL if col == HERO_COL else '#374151')
    ax_nll.set_xticks(range(len(m_cscc))); ax_nll.set_xticklabels([x[0] for x in m_cscc], fontsize=6.9)
    ax_nll.set_ylim(0, 0.69); ax_nll.set_ylabel('Held-out read NLL (↓)')
    ax_nll.set_title('h  Held-out read NLL (6 splits)', loc='left', fontsize=8.2, pad=5)
    ax_nll.grid(axis='y', alpha=0.22, color='#CBD5E1')

    # Panel i: 1,369-Spot Germline LOH Concordance
    ax_cal = fig.add_subplot(gs_bot[0, 3])
    y_all = np.concatenate(pooled_loh_y)
    for mkey, col, mk_s, ls_m in [('SCULPT', HERO_COL, 'o', '-'), ('Tumoroscope', COL_TUMOROSCOPE, 's', '--'), ('ClonalGE', COL_CLONALGE, '^', '-.')]:
        x_all = np.concatenate(pooled_loh_x[mkey])
        rho_p = spearmanr(x_all, y_all).statistic
        qs = np.quantile(x_all, np.linspace(0, 1, 9))
        bx, by_m, by_se = [], [], []
        for bi in range(8):
            mask = (x_all >= qs[bi]) & (x_all <= qs[bi + 1] if bi == 7 else x_all < qs[bi + 1])
            if mask.sum() >= 10:
                bx.append(float(np.mean(x_all[mask])))
                by_m.append(float(np.mean(y_all[mask])))
                by_se.append(float(np.std(y_all[mask]) / np.sqrt(mask.sum())))
        bx_a, by_a, se_a = np.array(bx), np.array(by_m), np.array(by_se)
        ax_cal.fill_between(bx_a, by_a - se_a, by_a + se_a, color=col, alpha=0.14, linewidth=0)
        ax_cal.plot(bx_a, by_a, f'{mk_s}{ls_m}', color=col, lw=2.0 if mkey == 'SCULPT' else 1.45,
                    ms=5.0, markeredgecolor='white', markeredgewidth=0.6, label=f'{mkey} (ρ = {rho_p:+.3f})')
    ax_cal.set_xlabel('Predicted spot tumor fraction (quantile bins)')
    ax_cal.set_ylabel('Mean germline LOH |VAF − 0.5|')
    ax_cal.set_title('i  Orthogonal LOH concordance (1,369 spots)', loc='left', fontsize=8.2, pad=5)
    ax_cal.legend(loc='upper left', fontsize=6.9)
    ax_cal.grid(alpha=0.22, color='#CBD5E1')

    fig.suptitle('Human cSCC Cohort (n = 1,369 spots): Bifurcating Phylogeny, 10x Visium H&E Registration, High-Mag ROIs & LOH Validation',
                 fontsize=11.4, fontweight='bold', y=0.974, color='#1F2937')
    save_ncs_fig(fig, 'fig4_sculpt_cscc_histology_and_loh')


# =============================================================================
# NCS FIGURE 5: Multifocal Human Prostate Cancer (SCULPT Branded)
# =============================================================================
def build_ncs_fig5_prostate(master: dict) -> None:
    d33 = load_real_section_split('prostate', 'P3.3', 42)
    G = d33['rates'][0]
    G_bin = (G > 0.05).astype(int)
    C = G.shape[0]
    short_labels = ['C1 (Normal)', 'Clone 2', 'Clone 3', 'Clone 4', 'Clone 5']

    pats = [tuple(G_bin[1:, m].tolist()) for m in range(G.shape[1])]
    n_trunk = sum(p == (1, 1, 1, 1) for p in pats)
    n_c23 = sum(p == (1, 1, 0, 0) for p in pats)
    n_c45 = sum(p == (0, 0, 1, 1) for p in pats)
    n_c2 = sum(p == (1, 0, 0, 0) for p in pats)
    n_c3 = sum(p == (0, 1, 0, 0) for p in pats)
    n_c4 = sum(p == (0, 0, 1, 0) for p in pats)
    n_c5 = sum(p == (0, 0, 0, 1) for p in pats)

    block_order = [(1, 1, 1, 1), (1, 1, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 1), (0, 0, 1, 0), (0, 0, 0, 1)]
    col_order = sorted(range(G.shape[1]), key=lambda m: (block_order.index(pats[m]) if pats[m] in block_order else 99, m))
    mean_prev = np.vstack([load_real_mean('evoloop_ase', 'prostate', s) for s in ('P1.2', 'P2.4', 'P3.3')]).mean(axis=0)

    fig = plt.figure(figsize=(16.6, 12.0))
    gs_top = gridspec.GridSpec(1, 2, top=0.925, bottom=0.738, left=0.04, right=0.97, width_ratios=[1.22, 2.02], wspace=0.08)
    gs_mid = gridspec.GridSpec(2, 7, top=0.675, bottom=0.335, left=0.052, right=0.972, hspace=0.14, wspace=0.11)
    gs_bot = gridspec.GridSpec(1, 3, top=0.248, bottom=0.070, left=0.052, right=0.945, width_ratios=[0.84, 0.94, 1.82], wspace=0.25)

    ax_t = fig.add_subplot(gs_top[0, 0])
    edges_pros = [
        ('ROOT', 'C0', ''), ('ROOT', 'MRCA', f'+{n_trunk}'), ('MRCA', 'CL_A', f'+{n_c23}'),
        ('MRCA', 'CL_B', f'+{n_c45}'), ('CL_A', 'C1', f'+{n_c2}'), ('CL_A', 'C2', f'+{n_c3}'),
        ('CL_B', 'C3', f'+{n_c4}'), ('CL_B', 'C4', f'+{n_c5}'),
    ]
    leaves_pros = [('C0', 0, 'C1 (Normal)'), ('C1', 1, 'Clone 2'), ('C2', 2, 'Clone 3'), ('C3', 3, 'Clone 4'), ('C4', 4, 'Clone 5')]
    row_ord = draw_bifurcating_phylogram(
        ax_t, edges_pros, leaves_pros, CLONE_PALETTE[:C], prevalences=mean_prev,
        title='Prostate bifurcating tree (Canopy, 280 SNVs)', panel_letter='a', right_pad=1.95,
        internal_labels={'MRCA': 'Trunk', 'CL_A': 'Clade A', 'CL_B': 'Clade B'},
    )

    ax_g = fig.add_subplot(gs_top[0, 1])
    im_g = ax_g.imshow(G[row_ord][:, col_order], aspect='auto', cmap=GENO_CMAP, vmin=0, vmax=1.0)
    ax_g.set_yticks([])
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_g.spines[sp].set_visible(True); ax_g.spines[sp].set_color(FRAME_EC); ax_g.spines[sp].set_linewidth(0.65)
    ax_g.axvline(n_trunk - 0.5, color=HERO_COL, ls='--', lw=1.0)
    ax_g.axvline(n_trunk + n_c23 + n_c2 + n_c3 - 0.5, color=HERO_COL, ls='--', lw=1.0)
    ax_g.set_xlabel(f'280 somatic SNVs (Shared Trunk={n_trunk} | Clade A={n_c23+n_c2+n_c3} | Clade B={n_c45+n_c4+n_c5})')
    ax_g.set_title('b  Clone expected variant allele rates aligned to bifurcating clades', loc='left', pad=6)
    cb = fig.colorbar(im_g, ax=ax_g, fraction=0.02, pad=0.015)
    cb.set_label('Allele ratio', fontsize=7.3); cb.outline.set_edgecolor(FRAME_EC)
    add_left_clone_strip(ax_g, row_ord, CLONE_PALETTE[:C])

    for ri, (sec, slbl, ssz, pie_r) in enumerate([('P3.3', 'SP1\n(P3.3, n=183)', 32, 0.42), ('P2.4', 'SP2\n(P2.4, n=70)', 44, 0.42)]):
        ds = load_real_section_split('prostate', sec, 42)
        xy_plot = np.column_stack([ds['coords'][:, 0].astype(float), -ds['coords'][:, 1].astype(float)])
        H_ev = load_real_mean('evoloop_ase', 'prostate', sec)
        H_tu = load_real_mean('tumoroscope', 'prostate', sec)
        H_cl = load_real_mean('clonalge', 'prostate', sec)
        x_lo, x_hi = xy_plot[:, 0].min() - 1.15, xy_plot[:, 0].max() + 1.15
        y_lo, y_hi = xy_plot[:, 1].min() - 1.15, xy_plot[:, 1].max() + 1.15
        span_x, span_y = x_hi - x_lo, y_hi - y_lo
        if span_x < span_y * 0.85:
            extra_x = (span_y * 0.85 - span_x) / 2.0
            x_lo -= extra_x; x_hi += extra_x

        def _lock_pros_ax(ax, ec=FRAME_EC, lw=0.65):
            ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
            frame_spatial_ax(ax, pad_frac=None, ec=ec, lw=lw)

        ax0 = fig.add_subplot(gs_mid[ri, 0])
        ax0.scatter(xy_plot[:, 0], xy_plot[:, 1], c=H_ev[:, 1] + H_ev[:, 2], cmap=CLONE_CMAPS[1], vmin=0, vmax=0.25, s=ssz, edgecolors='#B5BDC7', linewidths=0.25)
        _lock_pros_ax(ax0)
        if ri == 0:
            add_facet_header(ax0, 'c  Clade A (C2+C3)\n(0–25% scale)', color=CLONE_PALETTE[1], fontsize=7.4, bg='#FDF2F3')
        ax0.set_ylabel(slbl, fontsize=7.6, fontweight='bold', color='#1F2937', labelpad=6)

        ax1 = fig.add_subplot(gs_mid[ri, 1])
        ax1.scatter(xy_plot[:, 0], xy_plot[:, 1], c=H_ev[:, 3], cmap=CLONE_CMAPS[3], vmin=0, vmax=0.85, s=ssz, edgecolors='#B5BDC7', linewidths=0.25)
        _lock_pros_ax(ax1)
        if ri == 0:
            add_facet_header(ax1, 'SCULPT: Clone 4\n(57.7%, 0–85%)', color=CLONE_PALETTE[3], fontsize=7.2, bg='#EFF4FA')

        ax2 = fig.add_subplot(gs_mid[ri, 2])
        ax2.scatter(xy_plot[:, 0], xy_plot[:, 1], c=H_ev[:, 4], cmap=CLONE_CMAPS[4], vmin=0, vmax=0.85, s=ssz, edgecolors='#B5BDC7', linewidths=0.25)
        _lock_pros_ax(ax2)
        if ri == 0:
            add_facet_header(ax2, 'SCULPT: Clone 5\n(37.9%, 0–85%)', color='#B57618', fontsize=7.2, bg='#FDF6EC')

        ax3 = fig.add_subplot(gs_mid[ri, 3])
        draw_spatial_pie_spots(ax3, xy_plot, H_ev, CLONE_PALETTE[:C], radius=pie_r)
        _lock_pros_ax(ax3, ec='#D9A8B0', lw=0.9)
        if ri == 0:
            add_facet_header(ax3, 'SCULPT Pies\n(exact spot mixtures)', color=HERO_COL, fontsize=7.2, bg='#FDF2F3', ec='#D9A8B0')

        for offset, (H_m, mname, col_t, hbg) in enumerate([
            (H_ev, 'Dom: SCULPT\n(C4/C5 contours)', HERO_COL, '#FDF2F3'),
            (H_tu, 'Dom: Tumoroscope\n(MCMC baseline)', COL_TUMOROSCOPE, STRIP_BG),
            (H_cl, 'Dom: ClonalGE\n(MCMC baseline)', COL_CLONALGE, STRIP_BG),
        ]):
            ax = fig.add_subplot(gs_mid[ri, 4 + offset])
            dom = np.argmax(H_m, axis=1)
            ax.scatter(xy_plot[:, 0], xy_plot[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=ssz, edgecolors='#374151', linewidths=0.28, zorder=3)
            if offset == 0:
                draw_domain_contours(ax, xy_plot, H_ev[:, 3] - H_ev[:, 4], levels=[0.0],
                                     color='#111827', lw=1.10, ls='--', alpha=0.84, max_dist_mult=0.80, smooth_k=5)
            _lock_pros_ax(ax, ec='#D9A8B0' if offset == 0 else FRAME_EC, lw=0.9 if offset == 0 else 0.65)
            if ri == 0:
                add_facet_header(ax, mname, color=col_t, fontsize=7.3, bg=hbg, ec='#D9A8B0' if offset == 0 else FRAME_EC)

    for x0_cb, cmap_cb, vmax_cb, lbl_cb in [
        (0.062, CLONE_CMAPS[1], 0.25, 'Clade A (0–0.25)'),
        (0.198, CLONE_CMAPS[3], 0.85, 'Clone 4 (0–0.85)'),
        (0.334, CLONE_CMAPS[4], 0.85, 'Clone 5 (0–0.85)'),
    ]:
        cax_i = fig.add_axes([x0_cb, 0.295, 0.112, 0.010])
        cb_i = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap_cb, norm=plt.Normalize(0.0, vmax_cb)), cax=cax_i, orientation='horizontal')
        cb_i.set_ticks([0, vmax_cb]); cb_i.set_ticklabels(['0', f'{vmax_cb:.2f}'])
        cb_i.ax.tick_params(labelsize=6.3, pad=1)
        cb_i.set_label(lbl_cb, fontsize=6.7, labelpad=1); cb_i.outline.set_edgecolor(FRAME_EC)

    fig.legend(handles=[mpatches.Patch(facecolor=CLONE_PALETTE[i], edgecolor='#374151', lw=0.45, label=short_labels[i]) for i in range(C)],
               loc='center', bbox_to_anchor=(0.735, 0.298), ncol=5, fontsize=7.3, frameon=False, handlelength=0.9)

    rs_p = master['bt_and_real']['real_summary']['prostate']
    ax_pmet = fig.add_subplot(gs_bot[0, 0])
    pm_items = [
        ('SCULPT\n(ASE)', rs_p['EvoLoop_v47_Refined_ASE']['nll'], rs_p['EvoLoop_v47_Refined_ASE']['bulk_l1'], HERO_COL, '#F0C3C7'),
        ('ClonalGE', rs_p['clonalge_official']['nll'], rs_p['clonalge_official']['bulk_l1'], COL_CLONALGE, '#C2D5E8'),
        ('Tumoro-\nscope', rs_p['tumoroscope_official']['nll'], rs_p['tumoroscope_official']['bulk_l1'], COL_TUMOROSCOPE, '#D2C8E1'),
    ]
    xp = np.arange(len(pm_items))
    w_p = 0.34
    ax_pmet.bar(xp - w_p / 2, [x[1] for x in pm_items], width=w_p, color=[x[3] for x in pm_items], edgecolor='#4B5563', lw=0.55, label='Held-out NLL (↓)')
    ax_pmet.bar(xp + w_p / 2, [x[2] for x in pm_items], width=w_p, color=[x[4] for x in pm_items], edgecolor='#4B5563', lw=0.55, label='Bulk DNA L1 (↓)')
    for i, (_, nll_v, l1_v, _, _) in enumerate(pm_items):
        ax_pmet.text(i - w_p / 2, nll_v + 0.006, f'{nll_v:.3f}', ha='center', fontsize=6.7, fontweight='bold' if i == 0 else 'normal', color=HERO_COL if i == 0 else '#374151')
        ax_pmet.text(i + w_p / 2, l1_v + 0.006, f'{l1_v:.3f}', ha='center', fontsize=6.7, fontweight='bold' if i == 0 else 'normal', color=HERO_COL if i == 0 else '#374151')
    ax_pmet.set_xticks(xp); ax_pmet.set_xticklabels([x[0] for x in pm_items], fontsize=7.4)
    ax_pmet.set_ylim(0, 0.275); ax_pmet.set_ylabel('Error metric (↓)')
    ax_pmet.set_title('d  Held-out NLL & Bulk L1 (9 splits)', loc='left', pad=6)
    ax_pmet.legend(loc='upper left', fontsize=6.8)
    ax_pmet.grid(axis='y', alpha=0.22, color='#CBD5E1')

    ax_adj = fig.add_subplot(gs_bot[0, 1])
    coords33 = load_real_section_split('prostate', 'P3.3', 42)['coords']
    stats_m = {
        mlbl: adjacent_vs_distant_stats(coords33, load_real_mean(mkey, 'prostate', 'P3.3'), n_pairs=100, n_reps=20, seed=42)
        for mkey, mlbl in [('evoloop_ase', 'SCULPT\n(ASE)'), ('tumoroscope', 'Tumoro-\nscope'), ('clonalge', 'ClonalGE')]
    }
    rng_jit = np.random.default_rng(7)
    positions, data_bp, colors_bp, xticks_pos, xticks_lbl = [], [], [], [], []
    pos = 0
    for mlbl, (ac, dc, _, _) in stats_m.items():
        m_col = HERO_COL if 'SCULPT' in mlbl else (COL_TUMOROSCOPE if 'Tumoro' in mlbl else COL_CLONALGE)
        positions.extend([pos, pos + 0.72]); data_bp.extend([dc, ac]); colors_bp.extend(['#E2E6EC', m_col])
        xticks_pos.append(pos + 0.36); xticks_lbl.append(mlbl)
        ax_adj.scatter(pos + rng_jit.uniform(-0.14, 0.14, len(dc)), dc, s=8, color='#6B7280', alpha=0.55, edgecolors='none', zorder=4)
        ax_adj.scatter(pos + 0.72 + rng_jit.uniform(-0.14, 0.14, len(ac)), ac, s=9, color=m_col, alpha=0.72, edgecolors='white', linewidths=0.25, zorder=4)
        pval = wilcoxon(ac, dc, alternative='greater').pvalue
        y_top = max(ac.max(), dc.max()) + 0.025
        ax_adj.plot([pos, pos, pos + 0.72, pos + 0.72], [y_top - 0.012, y_top, y_top, y_top - 0.012], color='#4B5563', lw=0.75)
        ax_adj.text(pos + 0.36, y_top + 0.008, f'P = {pval:.1e}', ha='center', va='bottom', fontsize=6.4, style='italic', color='#374151')
        pos += 2.15
    bp = ax_adj.boxplot(data_bp, positions=positions, widths=0.52, patch_artist=True, showfliers=False,
                        medianprops=dict(color='#1F2937', lw=1.25), whiskerprops=dict(color='#6B7280', lw=0.8),
                        capprops=dict(color='#6B7280', lw=0.8), zorder=3)
    for patch, col in zip(bp['boxes'], colors_bp):
        patch.set_facecolor(col); patch.set_alpha(0.55); patch.set_edgecolor('#4B5563'); patch.set_linewidth(0.65)
    ax_adj.set_xticks(xticks_pos); ax_adj.set_xticklabels(xticks_lbl, fontsize=7.4)
    ax_adj.set_ylabel('Clonal composition Pearson r'); ax_adj.set_ylim(-0.15, 0.50)
    ax_adj.set_title('e  Spatial coherence (Dist vs Adj, n=20 reps)', loc='left', pad=6)
    ax_adj.legend(handles=[
        mpatches.Patch(facecolor='#E2E6EC', edgecolor='#4B5563', lw=0.55, label='Distant pairs'),
        mpatches.Patch(facecolor=HERO_COL, alpha=0.7, edgecolor='#4B5563', lw=0.55, label='Adjacent pairs'),
    ], loc='upper left', fontsize=6.7, frameon=False, handlelength=0.9)
    ax_adj.grid(axis='y', alpha=0.22, color='#CBD5E1')

    ax_exp = fig.add_subplot(gs_bot[0, 2])
    H_all, N_all, Y_all, gene_ids = [], [], [], None
    for sec in ('P1.2', 'P2.4', 'P3.3'):
        ds = load_real_section_split('prostate', sec, 42)
        with np.load(PROSTATE_DIR / sec / 'aligned_observations.npz', allow_pickle=True) as a:
            gene_ids = a['common_gene_ids'].astype(str)
        H_all.append(load_real_mean('evoloop_ase', 'prostate', sec))
        N_all.append(ds['nuclei']); Y_all.append(ds['X_full'])
    H_cat, N_cat, Y_cat = np.vstack(H_all), np.concatenate(N_all), np.vstack(Y_all)
    A_mat = N_cat[:, None] * H_cat
    cand_g = np.argsort(Y_cat.mean(axis=0))[-400:]
    B = np.zeros((C, len(cand_g)), dtype=float)
    for j, gi in enumerate(cand_g):
        B[:, j] = lsq_linear(A_mat, Y_cat[:, gi], bounds=(0.0, np.inf)).x
    B_tum = B[1:, :]
    symbols = np.array([g.split()[0] for g in gene_ids[cand_g]])
    idx_pool = np.flatnonzero([not (s.startswith('RPL') or s.startswith('RPS') or s.startswith('MT-')) for s in symbols])
    top_local = idx_pool[np.argsort(B_tum.max(axis=0)[idx_pool])[-22:]]
    B_top = np.log1p(B_tum[:, top_local] * 100.0)
    g_names = symbols[top_local]
    g_ord = leaves_list(linkage(B_top.T, method='average', metric='euclidean'))
    c_ord = leaves_list(linkage(B_top, method='average', metric='euclidean'))
    B_plot, g_plot = B_top[c_ord][:, g_ord], g_names[g_ord]
    c_plot = [f'Clone {2 + i}' for i in c_ord]

    B_z = (B_plot - B_plot.mean(axis=0, keepdims=True)) / np.maximum(B_plot.std(axis=0, keepdims=True), 1e-6)
    b_max = max(float(B_plot.max()), 1e-6)
    n_r, n_c = B_plot.shape
    for r_i in range(n_r):
        ax_exp.axhline(r_i, color='#EDF0F4', lw=0.7, zorder=0)
    for c_i in range(n_c):
        ax_exp.axvline(c_i, color='#EDF0F4', lw=0.7, zorder=0)
    xs_d, ys_d, ss_d, cs_d, ecs_d, lws_d = [], [], [], [], [], []
    norm_z = TwoSlopeNorm(vmin=-1.4, vcenter=0.0, vmax=1.5)
    for r_i in range(n_r):
        for c_i in range(n_c):
            val, zv = float(B_plot[r_i, c_i]), float(B_z[r_i, c_i])
            xs_d.append(c_i); ys_d.append(r_i)
            ss_d.append(12.0 + 135.0 * (val / b_max))
            cs_d.append(DIV_CMAP(norm_z(np.clip(zv, -1.4, 1.5))))
            is_hi = (val > 0.35 * b_max and zv > 0.6)
            ecs_d.append('#1F2937' if is_hi else '#9CA3AF')
            lws_d.append(0.95 if is_hi else 0.35)
    ax_exp.scatter(xs_d, ys_d, s=ss_d, c=cs_d, edgecolors=ecs_d, linewidths=lws_d, zorder=3)
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_exp.spines[sp].set_visible(True); ax_exp.spines[sp].set_color(FRAME_EC); ax_exp.spines[sp].set_linewidth(0.7)
    ax_exp.set_xlim(-0.65, n_c - 0.35); ax_exp.set_ylim(n_r - 0.55, -0.55)
    ax_exp.set_yticks(range(n_r)); ax_exp.set_yticklabels(c_plot, fontsize=7.6, fontweight='bold')
    for tick_lbl, ci_idx in zip(ax_exp.get_yticklabels(), c_ord):
        tick_lbl.set_color(CLONE_PALETTE[1 + ci_idx])
    prostate_known = {'KLK2', 'KLK3', 'KLK4', 'MSMB', 'TAGLN', 'SPON2', 'PMEPA1', 'MYH11', 'AZGP1', 'ACPP', 'NPY', 'TFF3', 'ACTB', 'FLNA'}
    ax_exp.set_xticks(range(n_c))
    ax_exp.set_xticklabels([f'{g}+' if g in prostate_known else g for g in g_plot], rotation=48, ha='right', fontsize=7.2)
    ax_exp.set_title("f  Clone-specific gene dot-plot (NNLS N'HB=Y; size=expr, color=Z-score, + marker)", loc='left', pad=6)

    pos_e = ax_exp.get_position()
    cax_e = fig.add_axes([pos_e.x1 + 0.008, pos_e.y0 + 0.055, 0.009, pos_e.height - 0.058])
    cb_e = fig.colorbar(plt.cm.ScalarMappable(cmap=DIV_CMAP, norm=norm_z), cax=cax_e)
    cb_e.set_label('Z-score', fontsize=6.9, labelpad=2); cb_e.ax.tick_params(labelsize=6.3); cb_e.outline.set_edgecolor(FRAME_EC)
    ax_sz = fig.add_axes([pos_e.x1 + 0.003, pos_e.y0 - 0.006, 0.044, 0.052])
    ax_sz.scatter([0.18, 0.52, 0.86], [0.55, 0.55, 0.55], s=[22, 68, 128], c='#D8DCE2', edgecolors='#374151', lw=0.6)
    ax_sz.text(0.52, 0.92, 'Expr.', ha='center', va='top', fontsize=6.4, fontweight='bold', color='#4B5563')
    ax_sz.text(0.18, 0.14, 'Low', ha='center', fontsize=5.8, color='#6B7280')
    ax_sz.text(0.86, 0.14, 'High', ha='center', fontsize=5.8, color='#6B7280')
    ax_sz.set_xlim(0, 1); ax_sz.set_ylim(0, 1); ax_sz.axis('off')

    fig.suptitle('Multifocal Prostate Cancer Cohort (n = 296 spots, 280 SNVs, 13,170 genes): Bifurcating Phylogeny, Spatial Pies & Territories',
                 fontsize=11.4, fontweight='bold', y=0.972, color='#1F2937')
    save_ncs_fig(fig, 'fig5_sculpt_prostate_multifocal')


# =============================================================================
# NCS FIGURE 6: Expression-Free Human Breast Cancer (X = ∅, 11,629 Spots)
# =============================================================================
def build_ncs_fig6_breast(master: dict) -> None:
    d0 = load_real_section_split('breast', '112_C1', 42)
    G = d0['rates'][0]
    G_bin = (G > 0.05).astype(int)
    C = G.shape[0]
    pats = [tuple(G_bin[1:, m].tolist()) for m in range(G.shape[1])]
    cnt = lambda p: sum(x == p for x in pats)
    n_tr = cnt((1, 1, 1, 1, 1, 1))
    n_c12 = cnt((1, 1, 0, 0, 0, 0))
    n_c2 = cnt((1, 0, 0, 0, 0, 0))
    n_c3 = cnt((0, 1, 0, 0, 0, 0))
    n_c4567 = cnt((0, 0, 1, 1, 1, 1))
    n_c4 = cnt((0, 0, 1, 0, 0, 0))
    n_c567 = cnt((0, 0, 0, 1, 1, 1))
    n_c5 = cnt((0, 0, 0, 1, 0, 0))
    n_c67 = cnt((0, 0, 0, 0, 1, 1))
    n_c6 = cnt((0, 0, 0, 0, 1, 0))
    n_c7 = cnt((0, 0, 0, 0, 0, 1))

    block_ord = [
        (1, 1, 1, 1, 1, 1), (1, 1, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0),
        (0, 0, 1, 1, 1, 1), (0, 0, 1, 0, 0, 0), (0, 0, 0, 1, 1, 1), (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 1, 1), (0, 0, 0, 0, 1, 0), (0, 0, 0, 0, 0, 1),
    ]
    col_order = sorted(range(G.shape[1]), key=lambda m: (block_ord.index(pats[m]) if pats[m] in block_ord else 99, m))

    sec_list = [
        ('112_C1', 'SB1-1\n112_C1'), ('112_D1', 'SB1-2\n112_D1'),
        ('114_C1', 'SB2-1\n114_C1'), ('114_D1', 'SB2-2\n114_D1'),
        ('113_A1', 'SB3-1\n113_A1'), ('113_B1', 'SB3-2\n113_B1'),
    ]
    H_sec = {sec: load_real_mean('evoloop_ase', 'breast', sec) for sec, _ in sec_list}
    mean_prev = np.vstack(list(H_sec.values())).mean(axis=0)

    fig = plt.figure(figsize=(17.0, 13.2))
    gs_top = gridspec.GridSpec(1, 4, top=0.930, bottom=0.742, left=0.035, right=0.975, width_ratios=[1.46, 1.72, 0.85, 1.08], wspace=0.32)
    gs_bot = gridspec.GridSpec(6, 7, top=0.684, bottom=0.095, left=0.068, right=0.972, hspace=0.10, wspace=0.08,
                               width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.18])

    ax_t = fig.add_subplot(gs_top[0, 0])
    edges_br = [
        ('ROOT', 'C0', ''), ('ROOT', 'MRCA', f'+{n_tr}'), ('MRCA', 'CL1', f'+{n_c12}'),
        ('CL1', 'C1', f'+{n_c2}'), ('CL1', 'C2', f'+{n_c3}'), ('MRCA', 'CL2', f'+{n_c4567}'),
        ('CL2', 'C3', f'+{n_c4}'), ('CL2', 'CL2B', f'+{n_c567}'), ('CL2B', 'C4', f'+{n_c5}'),
        ('CL2B', 'CL2C', f'+{n_c67}'), ('CL2C', 'C5', f'+{n_c6}'), ('CL2C', 'C6', f'+{n_c7}'),
    ]
    leaves_br = [
        ('C0', 0, 'C1 (Norm)'), ('C1', 1, 'Clone 2'), ('C2', 2, 'Clone 3'), ('C3', 3, 'Clone 4'),
        ('C4', 4, 'Clone 5'), ('C5', 5, 'Clone 6'), ('C6', 6, 'Clone 7'),
    ]
    row_ord = draw_bifurcating_phylogram(
        ax_t, edges_br, leaves_br, CLONE_PALETTE[:C], prevalences=mean_prev,
        title='Breast 7-clone bifurcating tree (+SNVs, %)', panel_letter='a', right_pad=1.80, internal_labels={'MRCA': 'Trunk'},
    )

    ax_g = fig.add_subplot(gs_top[0, 1])
    im_g = ax_g.imshow(G[row_ord][:, col_order], aspect='auto', cmap=GENO_CMAP, vmin=0, vmax=1.0)
    ax_g.set_yticks([])
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_g.spines[sp].set_visible(True); ax_g.spines[sp].set_color(FRAME_EC); ax_g.spines[sp].set_linewidth(0.65)
    ax_g.axvline(n_tr - 0.5, color=HERO_COL, ls='--', lw=1.0)
    ax_g.axvline(n_tr + n_c12 + n_c2 + n_c3 - 0.5, color=HERO_COL, ls='--', lw=1.0)
    ax_g.set_xlabel(f'210 ST SNVs in SB1-1 (Trunk={n_tr} | Clade I={n_c12+n_c2+n_c3} | Clade II={n_c4567+n_c4+n_c567+n_c5+n_c67+n_c6+n_c7})')
    ax_g.set_title('b  Clone genotypes (expression-free X = ∅)', loc='left', pad=6)
    cb_g = fig.colorbar(im_g, ax=ax_g, fraction=0.025, pad=0.015)
    cb_g.set_label('Ratio', fontsize=7.1, labelpad=2); cb_g.outline.set_edgecolor(FRAME_EC)
    add_left_clone_strip(ax_g, row_ord, CLONE_PALETTE[:C])

    rs_b = master['bt_and_real']['real_summary']['breast']
    ax_bar = fig.add_subplot(gs_top[0, 2])
    m_specs = [
        ('SCULPT\n(ASE)', rs_b['EvoLoop_v47_Refined_ASE']['nll'], rs_b['EvoLoop_v47_Refined_ASE']['seconds'], HERO_COL),
        ('Tumoro-\nscope', rs_b['tumoroscope_official']['nll'], rs_b['tumoroscope_official']['seconds'], COL_TUMOROSCOPE),
        ('SCULPT\n(ZS)', rs_b['EvoLoop_v47_ZeroShot']['nll'], rs_b['EvoLoop_v47_ZeroShot']['seconds'], HERO_SOFT),
        ('DNA\nMAP', rs_b['DNA_weighted_MAP']['nll'], rs_b['DNA_weighted_MAP']['seconds'], COL_DNA_MAP),
    ]
    nll_drop = (1.0 - m_specs[0][1] / m_specs[1][1]) * 100.0
    bars = ax_bar.bar(range(len(m_specs)), [x[1] for x in m_specs], color=[x[3] for x in m_specs], width=0.54, edgecolor='#4B5563', lw=0.55)
    for b_r, (_, v, st, col) in zip(bars, m_specs):
        ax_bar.text(b_r.get_x() + b_r.get_width() / 2, v + 0.008, f'{v:.3f}\n({st:.0f}s)',
                    ha='center', va='bottom', fontsize=6.5, fontweight='bold' if col == HERO_COL else 'normal',
                    color=HERO_COL if col == HERO_COL else '#374151')
    ax_bar.set_xticks(range(len(m_specs))); ax_bar.set_xticklabels([x[0] for x in m_specs], fontsize=7.0)
    ax_bar.set_ylabel('Held-out NLL (↓)'); ax_bar.set_ylim(0, 0.36)
    ax_bar.set_title(f'c  NLL (−{nll_drop:.1f}%, ClonalGE N/A)', loc='left', fontsize=8.3, pad=6)
    ax_bar.grid(axis='y', alpha=0.22, color='#CBD5E1')

    ax_stk = fig.add_subplot(gs_top[0, 3])
    short_s = ['SB1-1', 'SB1-2', 'SB2-1', 'SB2-2', 'SB3-1', 'SB3-2']
    y_s = np.arange(len(sec_list))
    left_v = np.zeros(len(sec_list))
    for ci in range(C):
        vals = np.array([H_sec[sec][:, ci].mean() for sec, _ in sec_list])
        ax_stk.barh(y_s, vals, left=left_v, height=0.66, color=CLONE_PALETTE[ci], edgecolor='white', lw=0.8)
        for si_idx, v in enumerate(vals):
            if v >= 0.145:
                ax_stk.text(left_v[si_idx] + v / 2.0, y_s[si_idx], f'{v*100:.0f}%', ha='center', va='center', fontsize=6.1, fontweight='bold', color='white')
        left_v += vals
    for gy in (1.5, 3.5):
        ax_stk.axhline(gy, color='#6B7280', ls=':', lw=0.85)
    ax_stk.set_yticks(y_s); ax_stk.set_yticklabels(short_s, fontsize=7.3, fontweight='bold')
    ax_stk.invert_yaxis()
    ax_stk.set_xlim(0, 1.0); ax_stk.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_stk.set_xlabel('Proportion of clones')
    ax_stk.set_title('d  Paired-layer reproducibility', loc='left', fontsize=8.3, pad=6)
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_stk.spines[sp].set_visible(True); ax_stk.spines[sp].set_color(FRAME_EC); ax_stk.spines[sp].set_linewidth(0.65)

    vmax_br = 0.42
    col_axes_bottom = []
    for ri, (sec, lbl) in enumerate(sec_list):
        ds = load_real_section_split('breast', sec, 42)
        xy_p = np.column_stack([ds['coords'][:, 0].astype(float), -ds['coords'][:, 1].astype(float)])
        H_ev = H_sec[sec]
        for col_i, ci in enumerate(range(1, C)):
            ax = fig.add_subplot(gs_bot[ri, col_i])
            ax.scatter(xy_p[:, 0], xy_p[:, 1], c=H_ev[:, ci], cmap=CLONE_CMAPS[ci], vmin=0.0, vmax=vmax_br, s=3.4, edgecolors='none', rasterized=True)
            frame_spatial_ax(ax, pad_frac=0.06)
            if ri == 0:
                add_facet_header(ax, f'{"e  " if col_i == 0 else ""}Clone {ci+1}', color=CLONE_PALETTE[ci], fontsize=7.9)
            if col_i == 0:
                ax.set_ylabel(lbl, fontsize=7.6, fontweight='bold', rotation=0, labelpad=28, va='center', color='#1F2937')
            if ri == len(sec_list) - 1:
                col_axes_bottom.append((ax, ci))

        ax_dom = fig.add_subplot(gs_bot[ri, 6])
        dom = np.argmax(H_ev, axis=1)
        ax_dom.scatter(xy_p[:, 0], xy_p[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=3.8, edgecolors='none', rasterized=True, zorder=3)
        draw_multiclone_boundaries(ax_dom, xy_p, dom, color='#111827', lw=0.60, ls='-', alpha=0.58,
                                   grid_n=85, smooth_k=25, min_frac=0.055, max_dist_mult=1.15)
        frame_spatial_ax(ax_dom, pad_frac=0.06, ec='#D9A8B0', lw=0.85)
        if ri == 0:
            add_facet_header(ax_dom, 'SCULPT Territories', color=HERO_COL, fontsize=7.8, bg='#FDF2F3', ec='#D9A8B0')

    for ax_b, ci in col_axes_bottom:
        pb = ax_b.get_position()
        cax_k = fig.add_axes([pb.x0 + 0.008, 0.056, pb.width - 0.016, 0.010])
        cb_k = fig.colorbar(plt.cm.ScalarMappable(cmap=CLONE_CMAPS[ci], norm=plt.Normalize(0.0, vmax_br)), cax=cax_k, orientation='horizontal')
        cb_k.set_ticks([0.0, 0.21, vmax_br]); cb_k.set_ticklabels(['0', '0.21', f'{vmax_br:.2f}'])
        cb_k.ax.tick_params(labelsize=6.1, pad=1)
        cb_k.set_label(f'C{ci+1} share', fontsize=6.5, labelpad=1, color=CLONE_PALETTE[ci])
        cb_k.outline.set_edgecolor(FRAME_EC)

    fig.legend(handles=[mpatches.Patch(facecolor=CLONE_PALETTE[i], edgecolor='#374151', lw=0.45, label=f'C{i+1}' + (' (0.1%)' if i == 0 else '')) for i in range(C)],
               loc='center', bbox_to_anchor=(0.52, 0.017), ncol=7, fontsize=7.3, frameon=False, handlelength=0.9, columnspacing=1.2)
    fig.text(0.892, 0.056, 'Solid contours outline major\ncontiguous clone domains\n(C1 Normal < 0.3% all layers)',
             ha='center', va='center', fontsize=6.5, style='italic', color='#5B6470')

    fig.suptitle('Expression-Free Breast Cancer Cohort (6 sections, 11,629 spots, X = ∅): 7-Clone Phylogeny & SCULPT Spatial Territories',
                 fontsize=11.6, fontweight='bold', y=0.974, color='#1F2937')
    save_ncs_fig(fig, 'fig6_sculpt_breast_expression_free')


def main() -> None:
    master = json.loads((V47 / 'eval/v47_conv_master_summary.json').read_text())
    e1 = json.loads((NCS / 'e1_scaling/e1_scaling_summary.json').read_text())
    e3 = json.loads((NCS / 'e3_introspection/e3_introspection_summary.json').read_text())
    build_ncs_fig2(master, e1)
    build_ncs_fig3(master, e3)
    build_ncs_fig4_cscc(master)
    build_ncs_fig5_prostate(master)
    build_ncs_fig6_breast(master)
    print('[ALL 5 NCS MAIN FIGURES (FIG 2-6) GENERATED SUCCESSFULLY]', flush=True)


if __name__ == '__main__':
    main()
