#!/usr/bin/env python3
"""Build all 8 Nature Computational Science Extended Data Figures (Extended Data Figs. 1–8)
and all 10 Pure-Integer Nature Supplementary Figures (Supplementary Figs. 1–10) for SCULPT.

Strict compliance:
- Zero "S" prefix in Supplementary labels (Supplementary Fig. 1 .. 10)
- Zero legacy internal version/brand strings (SCULPT throughout)
- Unified botanical-editorial Nature palette & crisp vector/300-DPI rendering.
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
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

W_DIR = Path('/root/WANGTIANCI')
ROOT = W_DIR / 'EvoLoop'
V47 = Path('/mnt/evoloop_data/EvoLoop/v47_conv_ablation_20261126')
U46 = Path('/mnt/evoloop_data/EvoLoop/universal_v46_20261122')
B80 = Path('/mnt/evoloop_data/EvoLoop/v45_B_comparison80_20261121')
NCS = Path('/mnt/evoloop_data/EvoLoop/sculpt_ncs_20261206')
CSCC_DIR = ROOT / 'data/processed/real_cohorts/cscc_ji2020'

OUT_ED = W_DIR / 'paper_figures/ncs_extended'
OUT_SUPP = W_DIR / 'paper_figures/ncs_supplementary'
ART_DIR = Path('/root/.gemini/antigravity/brain/9767839c-ccfa-42c8-accf-273b44fb900d')
OUT_ED.mkdir(parents=True, exist_ok=True)
OUT_SUPP.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [str(W_DIR / 'paper_figures'), str(U46), str(ROOT)]
from eval_universal_real import auroc, load_real_section_split
from evoloop.data.task_b_v4 import load_task_b_observed, load_task_b_truth
from generate_showcase_figures import (
    CLONE_CMAPS,
    CLONE_PALETTE,
    COL_CLONALGE,
    COL_DNA_MAP,
    COL_SPATIALCD,
    COL_TUMOROSCOPE,
    FRAME_EC,
    HERO_COL,
    HERO_SOFT,
    LOH_CMAP,
    STRIP_BG,
    TISSUE_CMAP,
    add_facet_header,
    draw_domain_contours,
    draw_multiclone_boundaries,
    frame_spatial_ax,
    load_cscc_he_and_px,
    load_real_mean,
)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8.1,
    'axes.titlesize': 9.0,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.1,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.1,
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
})

from nature_typography import install_nature_style, nature_facet_label
install_nature_style(strip_quant_titles=True)
add_facet_header = nature_facet_label

ROSE = HERO_COL
BLUSH = HERO_SOFT
BLUE = COL_CLONALGE
PLUM = COL_TUMOROSCOPE
SAGE = COL_SPATIALCD
PEWTER = COL_DNA_MAP
OCHRE = '#DDA963'
INK = '#1F2937'
SLATE = '#5B6470'

HEAT_WARM_CMAP = LinearSegmentedColormap.from_list(
    'atlas_mae_warm', ['#F7F9FB', '#E7EEF4', '#F3DFC6', '#E8AE9B', '#CC6874', '#9A384A'], N=256
)


def save_ed(fig: plt.Figure, idx: int, slug: str) -> None:
    stem = f'extended_data_fig{idx}_{slug}'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_ED / f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.06)
    shutil.copy2(OUT_ED / f'{stem}.png', ART_DIR / f'{stem}.png')
    plt.close(fig)
    print(f'[ED FIG {idx}] Saved {stem}', flush=True)


def save_supp(fig: plt.Figure, idx: int, slug: str) -> None:
    stem = f'supp_fig{idx}_{slug}'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_SUPP / f'{stem}.{ext}', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.06)
    plt.close(fig)
    print(f'[SUPP FIG {idx}] Saved {stem}', flush=True)


# =============================================================================
# EXTENDED DATA FIGS. 1–8
# =============================================================================
def build_ed1_high_throughput(ncs: dict) -> None:
    """Extended Data Fig. 1: 18,288-bead Slide-seq Colon & 13,311-spot 5-Section Prostate Zero-Shot Generalization."""
    e2 = ncs['e2_templates']
    col_npz = np.load(NCS / 'e2_templates/colon_18288_mid_showcase.npz')
    p5_npz = np.load(NCS / 'e2_templates/prostate5_13311_showcase.npz')

    fig = plt.figure(figsize=(16.8, 11.4))
    gs_top = gridspec.GridSpec(1, 5, top=0.92, bottom=0.55, left=0.035, right=0.975, width_ratios=[1.0, 1.0, 1.0, 1.0, 1.25], wspace=0.14)
    gs_bot = gridspec.GridSpec(2, 6, top=0.45, bottom=0.06, left=0.045, right=0.975, width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.38], hspace=0.16, wspace=0.12)

    # Top row (a, b): 18,288-bead Slide-seq human colon cancer
    co_c = col_npz['coords']
    panels_c = [
        (col_npz['pi_true'], 'a  Ground Truth\n(18,288 beads, Nature 2022)', INK, False),
        (col_npz['sculpt'], f"SCULPT (45.7× scale-up)\nMAE={e2['slideseq_colon_18288']['mid']['methods']['SCULPT']['clone_mae']:.3f} | 14.2 s", ROSE, True),
        (col_npz['single_pass'], f"Single-Pass (1-round)\nMAE={e2['slideseq_colon_18288']['mid']['methods']['SCULPT_SinglePass']['clone_mae']:.3f}", BLUE, False),
        (col_npz['dna_weighted_map'], f"DNA_weighted_MAP\nMAE={e2['slideseq_colon_18288']['mid']['methods']['DNA_weighted_MAP']['clone_mae']:.3f}", PEWTER, False),
    ]
    for ci, (H_m, ttl, tcol, is_hero) in enumerate(panels_c):
        ax = fig.add_subplot(gs_top[0, ci])
        dom = np.argmax(H_m, axis=1)
        ax.scatter(co_c[:, 0], co_c[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=1.4, edgecolors='none', rasterized=True)
        frame_spatial_ax(ax, pad_frac=0.04, ec='#D9A8B0' if is_hero else FRAME_EC, lw=0.95 if is_hero else 0.65)
        add_facet_header(ax, ttl, color=tcol, fontsize=7.3, bg='#FDF2F3' if is_hero else STRIP_BG)
        if ci == 0:
            handles = [mpatches.Patch(fc=CLONE_PALETTE[i], ec='#374151', lw=0.4, label=l) for i, l in enumerate(['Normal', 'Colon C1', 'Colon C2', 'Colon C3'])]
            ax.legend(handles=handles, loc='lower left', fontsize=6.2, frameon=True, facecolor='white', edgecolor=FRAME_EC, ncol=2, handlelength=0.8)

    # Panel b: Slide-seq Colon MAE across Low / Mid / High capture depth regimes
    ax_cb = fig.add_subplot(gs_top[0, 4])
    regimes = ['low', 'mid', 'high']
    rlbls = ['Low\n(1.8 rd/bead)', 'Mid\n(5.4 rd/bead)', 'High\n(13.6 rd/bead)']
    m_list = [
        ('SCULPT', 'SCULPT (Loop)', ROSE),
        ('SCULPT_SinglePass', 'SCULPT (1-Pass)', BLUE),
        ('DNA_MAP', 'DNA_MAP', PEWTER),
        ('SCULPT_NoSpatialGraph', 'w/o Spatial Graph', OCHRE),
    ]
    xr = np.arange(3)
    bw = 0.19
    for mi, (mk, ml, mc) in enumerate(m_list):
        vals = [e2['slideseq_colon_18288'][rg]['methods'][mk]['clone_mae'] for rg in regimes]
        ax_cb.bar(xr + (mi - 1.5) * bw, vals, width=bw * 0.90, color=mc, edgecolor='#374151', lw=0.45, label=ml)
        if mi == 0:
            for ri_x, v in enumerate(vals):
                ax_cb.text(xr[ri_x] + (mi - 1.5) * bw, v + 0.004, f'{v:.3f}', ha='center', fontsize=6.4, fontweight='bold', color=ROSE)
    ax_cb.set_xticks(xr); ax_cb.set_xticklabels(rlbls, fontsize=7.2, fontweight='bold')
    ax_cb.set_ylim(0, 0.255); ax_cb.set_ylabel('18,288-bead Clone MAE (↓)')
    ax_cb.set_title('b  Colon Slide-seq scaling across read depths', loc='left', fontsize=8.4, pad=6)
    ax_cb.legend(loc='upper right', fontsize=6.4, frameon=True, facecolor='white', edgecolor=FRAME_EC)
    ax_cb.grid(axis='y', alpha=0.22, color='#CBD5E1')

    # Bottom 2x5 + right summary: 5-Section Human Prostate Visium (13,311 spots, C=6 clones)
    co_p = p5_npz['coords']
    sec_ids = p5_npz['section_ids']
    sec_names = [str(x) for x in p5_npz['section_names']]
    for s_i, s_name in enumerate(sec_names):
        m_s = sec_ids == s_i
        xy_s = np.column_stack([co_p[m_s, 0], -co_p[m_s, 1]])
        for r_i, (arr, rlbl, rcol) in enumerate([
            (p5_npz['pi_true'][m_s], 'Ground Truth', INK),
            (p5_npz['sculpt'][m_s], 'SCULPT (Zero-Shot)', ROSE),
        ]):
            ax = fig.add_subplot(gs_bot[r_i, s_i])
            dom = np.argmax(arr, axis=1)
            ax.scatter(xy_s[:, 0], xy_s[:, 1], c=[CLONE_PALETTE[c % len(CLONE_PALETTE)] for c in dom], s=3.2, edgecolors='none', rasterized=True)
            frame_spatial_ax(ax, pad_frac=0.05, ec='#D9A8B0' if r_i == 1 else FRAME_EC, lw=0.85 if r_i == 1 else 0.6)
            if r_i == 0:
                n_sp = int(m_s.sum())
                add_facet_header(ax, f'{"c  " if s_i == 0 else ""}{s_name} (n={n_sp})', color=INK, fontsize=7.4)
            if s_i == 0:
                ax.set_ylabel(rlbl, fontsize=7.4, fontweight='bold', color=rcol)

    ax_pb = fig.add_subplot(gs_bot[:, 5])
    ps_d = e2['visium_prostate_5sec_13311']['per_section']
    xp = np.arange(len(sec_names))
    w_p = 0.25
    v_sc = [ps_d[sn]['sculpt_mae'] for sn in sec_names]
    v_sp = [ps_d[sn]['single_pass_mae'] for sn in sec_names]
    v_dm = [ps_d[sn]['dna_weighted_map_mae'] for sn in sec_names]
    ax_pb.bar(xp - w_p, v_sc, width=w_p * 0.92, color=ROSE, edgecolor='#374151', lw=0.45, label='SCULPT (Loop)')
    ax_pb.bar(xp, v_sp, width=w_p * 0.92, color=BLUE, edgecolor='#374151', lw=0.45, label='SCULPT (1-Pass)')
    ax_pb.bar(xp + w_p, v_dm, width=w_p * 0.92, color=PEWTER, edgecolor='#374151', lw=0.45, label='DNA_weighted_MAP')
    for i, mv in enumerate(v_sc):
        ax_pb.text(i - w_p, mv + 0.004, f'{mv:.3f}', ha='center', fontsize=6.2, fontweight='bold', color=ROSE, rotation=90)
    ax_pb.set_xticks(xp); ax_pb.set_xticklabels(sec_names, fontweight='bold')
    ax_pb.set_ylim(0, 0.225); ax_pb.set_ylabel('Per-section Clone MAE (↓)')
    ax_pb.set_title('d  5-section Prostate (13,311 spots, C=6)', loc='left', fontsize=8.3, pad=6)
    ax_pb.legend(loc='upper right', fontsize=6.5, frameon=True, facecolor='white', edgecolor=FRAME_EC)
    ax_pb.grid(axis='y', alpha=0.22, color='#CBD5E1')

    fig.suptitle('Extended Data Fig. 1 | Zero-shot 33–46× scale-up generalization to 18,288 Slide-seq beads and 13,311 5-section Visium spots',
                 fontsize=10.8, fontweight='bold', y=0.975, color=INK)
    save_ed(fig, 6, 'high_throughput_18k_templates')


def build_ed2_convergence(master: dict, ncs: dict) -> None:
    """Extended Data Fig. 2: Adaptive convergence distribution, scenario stopping rounds & tree disambiguation trajectory."""
    e3 = ncs['e3_introspection']
    scen_map = {
        d.name: json.loads((d / 'manifest.json').read_text())['scenario']
        for d in sorted((B80 / 'B80_raw').iterdir()) if d.is_dir() and (d / 'manifest.json').is_file()
    }
    passes_conv, passes_cap = [], []
    by_scen = collections.defaultdict(list)
    for s in (42, 43, 44):
        for jf in sorted((V47 / 'eval/b80_preds' / f'v47_conv_s{s}').glob('*.json')):
            jd = json.loads(jf.read_text())
            p = int(jd['passes'])
            (passes_conv if jd['converged'] else passes_cap).append(p)
            if jf.stem in scen_map:
                by_scen[scen_map[jf.stem]].append(p)

    all_p = passes_conv + passes_cap
    med_p = float(np.median(all_p))
    conv_pct = len(passes_conv) / len(all_p) * 100.0

    fig = plt.figure(figsize=(13.2, 4.5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.12, 1.16], wspace=0.30, left=0.055, right=0.98, top=0.86, bottom=0.15)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.hist([passes_conv, passes_cap], bins=np.arange(1.5, 25.5, 1.0), stacked=True,
              color=[BLUE, OCHRE], edgecolor='white', lw=0.7, alpha=0.88,
              label=[f'Converged ({conv_pct:.1f}%)', f'Ceiling T=24 ({100-conv_pct:.1f}%)'])
    ax_a.axvline(med_p, color=ROSE, ls='-', lw=1.9, label=f'Median = {med_p:.0f} rounds')
    ax_a.axvline(6.0, color=SLATE, ls='--', lw=1.35, label='Fixed 6-round cap (0% conv.)')
    ax_a.set_xlim(1, 25.5); ax_a.set_xticks([2, 6, 10, 14, 18, 22, 24])
    ax_a.set_xlabel('Adaptive stopping round T'); ax_a.set_ylabel('B80 patient-seed runs (n = 240)')
    ax_a.set_title('a  Adaptive stopping distribution (B80)', loc='left', pad=6)
    ax_a.legend(loc='upper left', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.8)
    ax_a.grid(axis='y', alpha=0.22, color='#CBD5E1')

    ax_b = fig.add_subplot(gs[0, 1])
    scens = [f'S{i}' for i in range(8)]
    data_s = [by_scen[sc] for sc in scens]
    rng = np.random.default_rng(11)
    for i, vals in enumerate(data_s):
        ax_b.scatter(i + rng.uniform(-0.16, 0.16, len(vals)), vals, s=7, color=ROSE if i in (5, 6, 7) else BLUE, alpha=0.35, edgecolors='none')
    bp = ax_b.boxplot(data_s, positions=np.arange(8), widths=0.52, patch_artist=True, showfliers=False,
                      medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=SLATE, lw=0.9), capprops=dict(color=SLATE, lw=0.9))
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor('#F4D5D9' if i in (5, 6, 7) else '#DCE7F3'); patch.set_alpha(0.75)
        patch.set_edgecolor(ROSE if i in (5, 6, 7) else BLUE); patch.set_linewidth(0.85)
    ax_b.axhline(med_p, color=ROSE, ls=':', lw=1.1)
    ax_b.set_xticks(np.arange(8)); ax_b.set_xticklabels(scens, fontweight='bold')
    ax_b.set_ylim(5, 25.5); ax_b.set_xlabel('B80 simulation scenario'); ax_b.set_ylabel('Stopping round T')
    ax_b.set_title('b  Stopping rounds by scenario difficulty', loc='left', pad=6)
    ax_b.grid(axis='y', alpha=0.22, color='#CBD5E1')

    ax_c = fig.add_subplot(gs[0, 2])
    om_lin = np.array(e3['per_round_convergence']['cscc_P4_rep1_omega_trajectory'])
    om_bif = 1.0 - om_lin
    rds = np.arange(1, len(om_bif) + 1)
    ax_c.plot(rds, om_bif, 'o-', color=ROSE, lw=2.1, ms=4.5, markeredgecolor='white', markeredgewidth=0.5, label='Bifurcating tree ω₁⁽ᵗ⁾ (true)')
    ax_c.plot(rds, om_lin, 's--', color=PEWTER, lw=1.6, ms=4.0, markeredgecolor='white', markeredgewidth=0.5, label='Linear tree ω₀⁽ᵗ⁾ (competing)')
    ax_c.axhline(0.5, color='#64748B', ls=':', lw=0.9, label='Uninformative bulk prior (0.50)')
    ax_c.set_xlim(0.5, 16.5); ax_c.set_ylim(-0.04, 1.05)
    ax_c.set_xlabel('Unrolled closed-loop round t')
    ax_c.set_ylabel('Candidate tree posterior weight ω⁽ᵗ⁾')
    ax_c.set_title('c  cSCC P4_rep1 iterative tree disambiguation', loc='left', pad=6)
    ax_c.legend(loc='center right', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.7)
    ax_c.grid(alpha=0.22, color='#CBD5E1')

    fig.suptitle('Extended Data Fig. 2 | Adaptive equilibrium stopping dynamics and iterative phylogenetic disambiguation',
                 fontsize=10.6, fontweight='bold', y=0.97, color=INK)
    save_ed(fig, 1, 'adaptive_convergence_dynamics')


def build_ed3_scenarios_and_s5(master: dict) -> None:
    """Extended Data Fig. 3: B80 8-Scenario Heatmap & Expression-Decoupled S5 Showcase."""
    sc_tbl = master['b80']['scenario_mae']
    scens = [f'S{i}' for i in range(8)]
    methods = [
        ('v47_conv', 'SCULPT'),
        ('clonalge_30k', 'ClonalGE (30k)'),
        ('dna_MAP', 'DNA_MAP'),
        ('DNA_weighted_MAP', 'DNA_weighted_MAP'),
        ('gwspade', 'GWSPADE'),
        ('spatialcd', 'SpatialCD'),
        ('stdeconvolve', 'STdeconvolve'),
        ('bayestme_1000', 'BayesTME λ=1000'),
        ('tumoroscope_30k', 'Tumoroscope (30k)'),
        ('bayestme_100', 'BayesTME λ=100'),
    ]
    mat = np.array([[sc_tbl[m][sc] for sc in scens] for m, _ in methods])

    ps_rows = list(csv.DictReader((V47 / 'eval/b80_scores/patient_seed.csv').open()))
    acc = collections.defaultdict(list)
    scen_of = {}
    for r in ps_rows:
        scen_of[r['patient']] = r['scenario']
        if r['track'] == 'matched' and r.get('clone_mae') not in ('', None):
            acc[r['method'], r['patient']].append(float(r['clone_mae']))
    pm = {k: float(np.mean(v)) for k, v in acc.items()}
    s5_pids = [p for p, sc in scen_of.items() if sc == 'S5' and ('clonalge_30k', p) in pm and ('spatialcd', p) in pm]
    best_s5 = max(s5_pids, key=lambda p: min(pm['spatialcd', p], pm['clonalge_30k', p]) - pm['v47_conv', p])

    pdir = B80 / 'B80_raw' / best_s5
    obs = load_task_b_observed(pdir)
    tr = load_task_b_truth(pdir, obs, 'comparison')
    y_gt = tr['Pi_true'].numpy().astype(float)
    co = obs.coords.numpy()

    def load_aligned(npz_path: Path):
        with np.load(npz_path, allow_pickle=False) as z:
            x = z['mean'].astype(float)
        ri, cj = linear_sum_assignment(np.abs(x[:, :, None] - y_gt[:, None, :]).mean(0))
        v = x[:, ri[np.argsort(cj)]]
        return v, float(np.abs(v - y_gt).mean()), float(np.mean(np.argmax(v, axis=1) == np.argmax(y_gt, axis=1)))

    H_ev = np.mean([load_aligned(V47 / f'eval/b80_preds/v47_conv_s{s}/{best_s5}.npz')[0] for s in (42, 43, 44)], axis=0)
    ev_mae, ev_dom = float(np.abs(H_ev - y_gt).mean()), float(np.mean(np.argmax(H_ev, axis=1) == np.argmax(y_gt, axis=1)))
    H_sp, sp_mae, sp_dom = load_aligned(B80 / f'spatialcd/{best_s5}/prediction.npz')
    H_cl, cl_mae, cl_dom = load_aligned(B80 / f'native_paper_30k/{best_s5}/clonalge/prediction.npz')

    fig = plt.figure(figsize=(11.8, 9.4))
    gs_top = gridspec.GridSpec(1, 1, top=0.93, bottom=0.57, left=0.17, right=0.93)
    gs_bot = gridspec.GridSpec(4, 5, top=0.48, bottom=0.05, left=0.14, right=0.95, hspace=0.14, wspace=0.09)

    ax_hm = fig.add_subplot(gs_top[0, 0])
    im = ax_hm.imshow(mat, aspect='auto', cmap=HEAT_WARM_CMAP, vmin=0.09, vmax=0.31)
    ax_hm.set_xticks(np.arange(-0.5, len(scens), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
    ax_hm.grid(which='minor', color='white', linestyle='-', linewidth=1.2)
    ax_hm.tick_params(which='minor', bottom=False, left=False)
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_hm.spines[sp].set_visible(True); ax_hm.spines[sp].set_color(FRAME_EC); ax_hm.spines[sp].set_linewidth(0.7)
    ax_hm.set_xticks(np.arange(len(scens)))
    ax_hm.set_xticklabels([f'{s}\n(Decoupled)' if s == 'S5' else (f'{s}\n(Equiv.)' if s == 'S6' else s) for s in scens], fontsize=7.8, fontweight='bold')
    ax_hm.set_yticks(np.arange(len(methods))); ax_hm.set_yticklabels([m[1] for m in methods], fontsize=8.0)
    ax_hm.get_yticklabels()[0].set_fontweight('bold'); ax_hm.get_yticklabels()[0].set_color(ROSE)
    for i in range(len(methods)):
        for j in range(len(scens)):
            val = mat[i, j]
            ax_hm.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=7.3,
                       fontweight='bold' if i == 0 else 'normal', color='white' if val > 0.24 else INK)
            if i == 0:
                ax_hm.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, lw=1.4, edgecolor=ROSE, facecolor='none', zorder=5))
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.024, pad=0.015)
    cbar.set_label('Mean Clone MAE (↓)', fontsize=7.8); cbar.outline.set_edgecolor(FRAME_EC)
    ax_hm.set_title('a  B80 per-scenario Clone MAE across all 8 heterogeneous & adversarial regimes (S0–S7)', loc='left', pad=8)

    rows_case = [
        (y_gt, f'Ground Truth\n({best_s5}, S5)', INK),
        (H_ev, f'SCULPT\nMAE={ev_mae:.3f}\nAcc={ev_dom*100:.1f}%', ROSE),
        (H_cl, f'ClonalGE (30k)\nMAE={cl_mae:.3f}\nAcc={cl_dom*100:.1f}%', BLUE),
        (H_sp, f'SpatialCD (Expr)\nMAE={sp_mae:.3f}\nAcc={sp_dom*100:.1f}%', SAGE),
    ]
    col_titles = ['Normal (C0)', 'Subclone 1 (C1)', 'Subclone 2 (C2)', 'Subclone 3 (C3)', 'Dominant + GT Bnd']
    col_hdr_cols = ['#4E4A43', CLONE_PALETTE[1], CLONE_PALETTE[2], CLONE_PALETTE[3], INK]
    gt_dom = np.argmax(y_gt, axis=1)
    for ri, (H_m, rlbl, rcol) in enumerate(rows_case):
        for ci in range(5):
            ax = fig.add_subplot(gs_bot[ri, ci])
            if ci < 4:
                ax.scatter(co[:, 0], co[:, 1], c=H_m[:, ci], cmap=CLONE_CMAPS[ci], vmin=0, vmax=1.0, s=14, edgecolors='#D1D5DB', linewidths=0.10)
            else:
                dom = np.argmax(H_m, axis=1)
                ax.scatter(co[:, 0], co[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=14, edgecolors='#4B5563', linewidths=0.14)
                draw_multiclone_boundaries(ax, co, gt_dom, color='#111827', lw=0.90, ls='--', alpha=0.80)
            frame_spatial_ax(ax, pad_frac=0.07, ec='#D9A8B0' if ri == 1 else FRAME_EC, lw=0.85 if ri == 1 else 0.6)
            if ri == 0:
                add_facet_header(ax, ('b  ' if ci == 0 else '') + col_titles[ci], color=col_hdr_cols[ci], fontsize=7.4)
            if ci == 0:
                ax.set_ylabel(rlbl, fontsize=7.4, fontweight='bold', color=rcol, rotation=0, labelpad=48, va='center')

    fig.suptitle('Extended Data Fig. 3 | Per-scenario B80 performance and resilience to decoupled expression boundaries (S5)',
                 fontsize=10.5, fontweight='bold', y=0.985, color=INK)
    save_ed(fig, 3, 'b80_scenarios_and_decoupled_s5')


def build_ed4_additional_clinical(master: dict) -> None:
    """Extended Data Fig. 4: Additional clinical sections & 33-split cross-cancer held-out NLL."""
    fig = plt.figure(figsize=(12.6, 6.9))
    gs_top = gridspec.GridSpec(1, 6, top=0.89, bottom=0.50, left=0.025, right=0.975, wspace=0.10)
    gs_bot = gridspec.GridSpec(1, 3, top=0.43, bottom=0.10, left=0.045, right=0.970, width_ratios=[1.0, 1.0, 1.75], wspace=0.24)

    sec = 'P4_rep2'
    d = load_real_section_split('cscc', sec, 42)
    spot_ids = d['spot_ids']
    crop_he, xy_px, _ = load_cscc_he_and_px(sec, spot_ids)
    h_im, w_im = crop_he.shape[:2]
    sc_map = {r['barcode']: r['spot name'] for r in csv.DictReader((CSCC_DIR / sec / 'spatial_coords.csv').open())}
    loh_num, loh_den, loh_tum = collections.defaultdict(float), collections.defaultdict(float), {}
    with (CSCC_DIR / sec / 'germline_loh_alleles.csv').open() as f:
        for r in csv.DictReader(f):
            sp, tot, fm = r['Spot'], float(r['Total_Read_Count']), float(r['Fraction_Major'])
            loh_num[sp] += abs(fm - 0.5) * tot; loh_den[sp] += tot
            loh_tum[sp] = 1 if r['Tumor'] == 'Tumor' else 0
    loh_val = np.full(len(spot_ids), np.nan); loh_y = np.full(len(spot_ids), -1, dtype=int)
    for i, bc in enumerate(spot_ids):
        sn = sc_map.get(bc)
        if sn in loh_den and loh_den[sn] > 0:
            loh_val[i] = loh_num[sn] / loh_den[sn]
        if sn in loh_tum:
            loh_y[i] = loh_tum[sn]

    def _stats(H):
        tp = 1.0 - H[:, 0]
        my, mv = loh_y >= 0, np.isfinite(loh_val)
        return tp, auroc(loh_y[my], tp[my]), spearmanr(tp[mv], loh_val[mv]).statistic

    def _setup_he_ax(ax, bg_alpha=0.20, ec=FRAME_EC, lw=0.65):
        ax.imshow(crop_he, alpha=bg_alpha, interpolation='bilinear')
        ax.set_xlim(0, w_im); ax.set_ylim(h_im, 0)
        frame_spatial_ax(ax, pad_frac=None, ec=ec, lw=lw)

    ax_he = fig.add_subplot(gs_top[0, 0])
    _setup_he_ax(ax_he, bg_alpha=1.0, ec='#8B95A5', lw=0.75)
    add_facet_header(ax_he, 'a  cSCC P4_rep2\n10x Visium H&E', color=INK, fontsize=7.2, bg='#F5F3EF')

    ax0 = fig.add_subplot(gs_top[0, 1])
    _setup_he_ax(ax0, bg_alpha=0.22)
    valid = np.isfinite(loh_val)
    ax0.scatter(xy_px[~valid, 0], xy_px[~valid, 1], c='#E6E3DC', s=7, alpha=0.45, edgecolors='none')
    ax0.scatter(xy_px[valid, 0], xy_px[valid, 1], c=loh_val[valid], cmap=LOH_CMAP, vmin=0.05, vmax=0.45, s=11, edgecolors='none')
    add_facet_header(ax0, 'Germline LOH Truth\n(664 spots)', color='#2C4968', fontsize=7.2, bg='#EFF4F8')

    H_ase = load_real_mean('evoloop_ase', 'cscc', sec)
    for idx, (mkey, mlbl, mcol, is_hero) in enumerate([
        ('evoloop_ase', 'SCULPT Refined_ASE', ROSE, True),
        ('tumoroscope', 'Tumoroscope', PLUM, False),
        ('clonalge', 'ClonalGE', BLUE, False),
    ], start=2):
        H = H_ase if mkey == 'evoloop_ase' else load_real_mean(mkey, 'cscc', sec)
        tp, auc_v, rho_v = _stats(H)
        ax = fig.add_subplot(gs_top[0, idx])
        _setup_he_ax(ax, bg_alpha=0.18, ec='#D9A8B0' if is_hero else FRAME_EC, lw=0.90 if is_hero else 0.65)
        ax.scatter(xy_px[:, 0], xy_px[:, 1], c=tp, cmap=TISSUE_CMAP, vmin=0.0, vmax=1.0, s=11, edgecolors='none')
        add_facet_header(ax, f'{mlbl}\nAUROC={auc_v:.3f}, ρ={rho_v:.3f}',
                         color=ROSE if is_hero else mcol, fontsize=7.0, bg='#FDF2F3' if is_hero else STRIP_BG, ec='#D9A8B0' if is_hero else FRAME_EC)

    ax_ov = fig.add_subplot(gs_top[0, 5])
    _setup_he_ax(ax_ov, bg_alpha=0.82, ec='#D9A8B0', lw=0.90)
    dom_ev = np.argmax(H_ase, axis=1)
    m_norm = dom_ev == 0
    ax_ov.scatter(xy_px[m_norm, 0], xy_px[m_norm, 1], c=CLONE_PALETTE[0], s=10, alpha=0.35, edgecolors='#6B7280', linewidths=0.16, zorder=3)
    for ci in range(1, H_ase.shape[1]):
        m_c = dom_ev == ci
        if m_c.any():
            ax_ov.scatter(xy_px[m_c, 0], xy_px[m_c, 1], c=CLONE_PALETTE[ci], s=13, alpha=0.88, edgecolors='white', linewidths=0.22, zorder=4)
    draw_domain_contours(ax_ov, xy_px, (~m_norm).astype(float), levels=[0.50], color='#111827', lw=1.05, ls='--', alpha=0.86, max_dist_mult=1.05, smooth_k=11)
    add_facet_header(ax_ov, 'SCULPT Territories\non H&E (Tumor Front)', color=ROSE, fontsize=6.8, bg='#FDF2F3', ec='#D9A8B0')

    for idx, psec in enumerate(['P1.2', 'P2.4']):
        dp = load_real_section_split('prostate', psec, 42)
        Hp = load_real_mean('evoloop_ase', 'prostate', psec)
        xy_p = np.column_stack([dp['coords'][:, 0], -dp['coords'][:, 1]])
        dom = np.argmax(Hp, axis=1)
        axp = fig.add_subplot(gs_bot[0, idx])
        axp.scatter(xy_p[:, 0], xy_p[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=40, edgecolors='#374151', linewidths=0.28, zorder=3)
        if (dom == 3).sum() >= 6 and (dom == 4).sum() >= 6:
            draw_domain_contours(axp, xy_p, Hp[:, 3] - Hp[:, 4], levels=[0.0], color='#111827', lw=1.05, ls='--', alpha=0.82, max_dist_mult=0.80, smooth_k=5)
        frame_spatial_ax(axp, pad_frac=0.09)
        top_c = int(np.argmax(Hp.mean(0)))
        add_facet_header(axp, f'{"b  " if idx == 0 else ""}Prostate {psec} (C=5)\nDom: C{top_c+1} ({Hp[:,top_c].mean()*100:.0f}%)', fontsize=7.6)
        if idx == 1:
            handles = [mpatches.Patch(facecolor=CLONE_PALETTE[i], edgecolor='#374151', lw=0.45, label=f'C{i+1}') for i in range(Hp.shape[1])]
            axp.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.21), ncol=5, fontsize=6.8, frameon=True, facecolor='white', edgecolor=FRAME_EC, handlelength=0.85)

    rs = master['bt_and_real']['real_summary']
    axr = fig.add_subplot(gs_bot[0, 2])
    cohorts = [('cscc', 'cSCC P4\n(6 splits)'), ('prostate', 'Prostate\n(9 splits)'), ('breast', 'Breast X=∅\n(18 splits)')]
    bar_specs = [
        ('EvoLoop_v47_Refined_ASE', 'SCULPT Refined_ASE', ROSE),
        ('EvoLoop_v47_ZeroShot', 'SCULPT ZeroShot', BLUSH),
        ('tumoroscope_official', 'Tumoroscope', PLUM),
        ('clonalge_official', 'ClonalGE', BLUE),
        ('DNA_weighted_MAP', 'DNA_weighted_MAP', PEWTER),
    ]
    x = np.arange(len(cohorts)); bw = 0.15
    for mi, (mk, ml, mc) in enumerate(bar_specs):
        vals = [rs[ck][mk]['nll'] if mk in rs[ck] else np.nan for ck, _ in cohorts]
        for ci, val in enumerate(vals):
            xp = x[ci] + (mi - 2) * bw
            if np.isfinite(val):
                axr.bar(xp, val, width=bw * 0.90, color=mc, edgecolor='#4B5563', lw=0.45, label=ml if ci == 0 else None)
                if mi == 0:
                    axr.text(xp, val + 0.012, f'{val:.3f}', ha='center', va='bottom', fontsize=6.7, fontweight='bold', color=ROSE)
            else:
                axr.text(xp, 0.018, 'N/A', ha='center', va='bottom', fontsize=6.2, color='#6B7280', rotation=90)
    axr.set_xticks(x); axr.set_xticklabels([c[1] for c in cohorts], fontsize=7.9, fontweight='bold')
    axr.set_ylabel('Held-out somatic read NLL (↓)'); axr.set_ylim(0, 0.66)
    axr.set_title('c  Held-out NLL across 3 clinical cohorts (33 splits)', loc='left', pad=5)
    axr.legend(loc='upper right', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.7, ncol=2)
    axr.grid(axis='y', alpha=0.22, color='#CBD5E1')

    fig.suptitle('Extended Data Fig. 4 | Replicate cSCC histology registration, Prostate P1.2/P2.4 niches & 33-split clinical NLL',
                 fontsize=10.5, fontweight='bold', y=0.975, color=INK)
    save_ed(fig, 8, 'clinical_replicate_sections')


def build_ed5_ablation_and_stress(master: dict) -> None:
    """Extended Data Fig. 5: Retrained vs Frozen Ablation Concordance & Route-A Stress Subsets (n = 200)."""
    pa = master['b80']['paired']
    bt_abl = master['bt_and_real']['hb']['bt160_ablations']
    hb = master['bt_and_real']['hb']
    arms = [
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

    fig = plt.figure(figsize=(12.6, 4.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 1.05, 1.05], wspace=0.50, left=0.14, right=0.98, top=0.86, bottom=0.15)

    ax_a = fig.add_subplot(gs[0, 0])
    y = np.arange(len(arms))
    b80_d, froz_d = [], []
    for i in range(len(arms)):
        if i % 2 == 0:
            ax_a.axhspan(i - 0.48, i + 0.48, color='#F8F9FB', zorder=0)
    for i, (ra, fa, lbl) in enumerate(arms):
        pb = pa[f'v47_conv_s42|matched|{ra}']['clone_mae']
        dm_b, lo_b, hi_b = -pb['mean'] * 1000, -pb['hi95'] * 1000, -pb['lo95'] * 1000
        dt = bt_abl[ra]['deg_mae']
        dm_t, lo_t, hi_t = dt['mean'] * 1000, dt['lo95'] * 1000, dt['hi95'] * 1000
        dm_f = -pa[f'v47_conv|matched|{fa}']['clone_mae']['mean'] * 1000
        b80_d.append(dm_b); froz_d.append(dm_f)
        ax_a.errorbar(dm_b, i - 0.16, xerr=[[dm_b - lo_b], [hi_b - dm_b]], fmt='o', ms=4.8, color=BLUE, ecolor=BLUE, elinewidth=1.25, capsize=2.2, label='B80 (n=80)' if i == 0 else None)
        ax_a.errorbar(dm_t, i + 0.16, xerr=[[dm_t - lo_t], [hi_t - dm_t]], fmt='s', ms=4.5, color=ROSE, ecolor=ROSE, elinewidth=1.25, capsize=2.2, label='BT_160 (n=160, 9/10*)' if i == 0 else None)
    ax_a.axvline(0, color='#374151', lw=0.95, ls='--')
    ax_a.set_yticks(y); ax_a.set_yticklabels([a[2] for a in arms], fontsize=7.5); ax_a.invert_yaxis()
    ax_a.set_xlabel('MAE degradation upon removal (×10⁻³, >0 helps)')
    ax_a.set_title('a  Retrained ablations: B80 vs BT_160', loc='left', pad=6)
    ax_a.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.8)
    ax_a.grid(axis='x', alpha=0.22, color='#CBD5E1')

    ax_b = fig.add_subplot(gs[0, 1])
    b80_arr, froz_arr = np.array(b80_d), np.array(froz_d)
    r_p, r_s = pearsonr(b80_arr, froz_arr).statistic, spearmanr(b80_arr, froz_arr).statistic
    ax_b.scatter(froz_arr, b80_arr, s=52, color=PLUM, edgecolor='white', linewidths=0.7, zorder=4)
    ax_b.plot([-3.0, 24.5], [-3.0, 24.5], ls='--', color=PEWTER, lw=1.0)
    ax_b.axhline(0, color='#E2E6EC', lw=0.8); ax_b.axvline(0, color='#E2E6EC', lw=0.8)
    offsets = {0: (-48, -11), 1: (-52, -11), 2: (4, 3), 3: (4, -8), 4: (-42, -11), 6: (4, -6), 9: (4, 3)}
    for i, (_, _, lbl) in enumerate(arms):
        if i in offsets:
            ax_b.annotate(lbl.replace('w/o ', ''), (froz_arr[i], b80_arr[i]), xytext=offsets[i], textcoords='offset points', fontsize=6.3, color=INK)
    ax_b.text(0.05, 0.92, f'Pearson r = {r_p:.3f}\nSpearman ρ = {r_s:.3f}', transform=ax_b.transAxes, va='top', fontsize=7.3, fontweight='bold',
              bbox=dict(boxstyle='round,pad=0.25', fc='#F8F9FB', ec=FRAME_EC, lw=0.65))
    ax_b.set_xlim(-3.0, 24.5); ax_b.set_ylim(-3.0, 19.0)
    ax_b.set_xlabel('Frozen 3-seed ΔMAE (×10⁻³)'); ax_b.set_ylabel('Retrained 24-ep ΔMAE (×10⁻³)')
    ax_b.set_title('b  Retrained vs frozen consistency', loc='left', pad=6)
    ax_b.grid(alpha=0.22, color='#CBD5E1')

    ax_c = fig.add_subplot(gs[0, 2])
    a_items = [
        ('O_largeN (1–2k spots)', hb['a_O_largeN']),
        ('O_manyM (high SNVs)', hb['a_O_manyM']),
        ('T_lowDNA (weak prior)', hb['a_T_lowDNA']),
        ('T_L4 (4 trees)', hb['a_T_L4']),
        ('O_lowcov (<1 rd/spot)', hb['a_O_lowcov']),
        ('Pooled (n=200)', hb['a_stress_200']),
    ]
    yc = np.arange(len(a_items))
    for i, (lbl, rec) in enumerate(a_items):
        mn, lo, hi = rec['mean'] * 1000, rec['lo95'] * 1000, rec['hi95'] * 1000
        sig = lo > 0 or hi < 0
        col = ROSE if i == len(a_items) - 1 else (SAGE if sig else PEWTER)
        ax_c.errorbar(mn, i, xerr=[[mn - lo], [hi - mn]], fmt='D' if i == len(a_items) - 1 else 'o', ms=5.5, color=col, ecolor=col, elinewidth=1.4, capsize=3.0)
        ax_c.text(hi + 0.28, i, f'{mn:+.2f}{" *" if sig else ""}', va='center', fontsize=7.2, fontweight='bold' if sig else 'normal', color=col if sig else SLATE)
    ax_c.axvline(0, color='#374151', lw=0.95, ls='--'); ax_c.axhline(4.5, color='#D1D5DB', lw=0.8)
    ax_c.set_yticks(yc); ax_c.set_yticklabels([x[0] for x in a_items], fontsize=7.3); ax_c.invert_yaxis(); ax_c.set_xlim(-4.2, 10.8)
    ax_c.set_xlabel('Closed-loop ΔMAE vs 1-pass (×10⁻³)')
    ax_c.set_title('c  Out-of-distribution stress (n=200)', loc='left', pad=6)
    ax_c.grid(axis='x', alpha=0.22, color='#CBD5E1')

    fig.suptitle('Extended Data Fig. 5 | Retrained vs frozen component ablation concordance and out-of-distribution stress evaluation',
                 fontsize=10.5, fontweight='bold', y=0.97, color=INK)
    save_ed(fig, 7, 'ablation_consistency_and_stress')


def build_ed6_conformal_pareto(master: dict, ncs: dict) -> None:
    """Extended Data Fig. 6: Conformal U1 Coverage–Width Pareto Frontier & Seed Stability."""
    cal = master['calibration_and_mrd']['conformal']
    by = master['b80']['by']
    dec = ncs['e3_introspection']['fisher_reliability_calibration']['deciles']
    avg_c = lambda ak, fd: float(np.mean([cal[f'v47_seed{s}'][ak][fd] for s in (42, 43, 44)]))

    fig = plt.figure(figsize=(12.6, 4.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.05, 1.05], wspace=0.30, left=0.06, right=0.98, top=0.85, bottom=0.16)

    ax_a = fig.add_subplot(gs[0, 0])
    pts = [
        ('BayesTME λ=100', by['matched|bayestme_100']['coverage_90']['mean']*100, by['matched|bayestme_100']['width_90']['mean'],
         by['matched|bayestme_100']['coverage_95']['mean']*100, by['matched|bayestme_100']['width_95']['mean'], '#C5CBD3'),
        ('BayesTME λ=1000', by['matched|bayestme_1000']['coverage_90']['mean']*100, by['matched|bayestme_1000']['width_90']['mean'],
         by['matched|bayestme_1000']['coverage_95']['mean']*100, by['matched|bayestme_1000']['width_95']['mean'], PEWTER),
        ('ClonalGE (30k)', by['matched|clonalge_30k']['coverage_90']['mean']*100, by['matched|clonalge_30k']['width_90']['mean'],
         by['matched|clonalge_30k']['coverage_95']['mean']*100, by['matched|clonalge_30k']['width_95']['mean'], BLUE),
        ('Tumoroscope (30k)', by['matched|tumoroscope_30k']['coverage_90']['mean']*100, by['matched|tumoroscope_30k']['width_90']['mean'],
         by['matched|tumoroscope_30k']['coverage_95']['mean']*100, by['matched|tumoroscope_30k']['width_95']['mean'], PLUM),
        ('SCULPT Raw VI', avg_c('alpha_0.1', 'raw_cov')*100, avg_c('alpha_0.1', 'raw_w'),
         avg_c('alpha_0.05', 'raw_cov')*100, avg_c('alpha_0.05', 'raw_w'), BLUSH),
        ('SCULPT Conf C1', avg_c('alpha_0.1', 'C1_cov')*100, avg_c('alpha_0.1', 'C1_w'),
         avg_c('alpha_0.05', 'C1_cov')*100, avg_c('alpha_0.05', 'C1_w'), ROSE),
        ('SCULPT Conf C2', avg_c('alpha_0.1', 'C2_cov')*100, avg_c('alpha_0.1', 'C2_w'),
         avg_c('alpha_0.05', 'C2_cov')*100, avg_c('alpha_0.05', 'C2_w'), SAGE),
    ]
    for name, c90, w90, c95, w95, col in pts:
        ax_a.plot([c90, c95], [w90, w95], color=col, lw=1.5, alpha=0.8)
        ax_a.scatter([c90], [w90], marker='o', s=46, color=col, edgecolor='white', lw=0.6, zorder=4)
        ax_a.scatter([c95], [w95], marker='^', s=52, color=col, edgecolor='white', lw=0.6, zorder=4)
    ax_a.axvline(90, color=ROSE, ls='--', lw=0.95); ax_a.axvline(95, color=INK, ls=':', lw=0.95)
    for txt, xy, xyt in [('MCMC\n(4–26%)', (16, 0.14), (24, 0.08)), ('SCULPT\nRaw', (52, 0.34), (38, 0.44)),
                         ('Conf C1\n(88.8/94.0%)', (89, 0.415), (58, 0.35)), ('Conf C2\n(90.1/93.7%)', (91, 0.48), (58, 0.51))]:
        ax_a.annotate(txt, xy=xy, xytext=xyt, fontsize=6.7, fontweight='bold', color=INK, arrowprops=dict(arrowstyle='->', color='#6B7280', lw=0.7))
    ax_a.scatter([], [], marker='o', s=34, color=SLATE, label='90% nominal'); ax_a.scatter([], [], marker='^', s=38, color=SLATE, label='95% nominal')
    ax_a.set_xlim(0, 102); ax_a.set_ylim(0, 0.58); ax_a.set_xlabel('Empirical B80 coverage (%)'); ax_a.set_ylabel('Mean interval width')
    ax_a.set_title('a  Coverage–width Pareto frontier', loc='left', pad=6)
    ax_a.legend(loc='upper left', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.8)
    ax_a.grid(alpha=0.22, color='#CBD5E1')

    # Panel b: Seed-level Conformal stability (seed 42, 43, 44)
    ax_b = fig.add_subplot(gs[0, 1])
    seeds = [42, 43, 44]
    x_s = np.arange(3)
    c1_90 = [cal[f'v47_seed{s}']['alpha_0.1']['C1_cov'] * 100 for s in seeds]
    c1_95 = [cal[f'v47_seed{s}']['alpha_0.05']['C1_cov'] * 100 for s in seeds]
    c2_90 = [cal[f'v47_seed{s}']['alpha_0.1']['C2_cov'] * 100 for s in seeds]
    c2_95 = [cal[f'v47_seed{s}']['alpha_0.05']['C2_cov'] * 100 for s in seeds]
    bw = 0.19
    for off, vals, col, lbl in [(-1.5*bw, c1_90, BLUE, 'C1 @90%'), (-0.5*bw, c2_90, '#69B7C4', 'C2 @90%'),
                                (0.5*bw, c1_95, ROSE, 'C1 @95%'), (1.5*bw, c2_95, SAGE, 'C2 @95%')]:
        ax_b.bar(x_s + off, vals, width=bw * 0.90, color=col, edgecolor='#374151', lw=0.45, label=lbl)
    ax_b.axhline(90, color=BLUE, ls='--', lw=0.9); ax_b.axhline(95, color=ROSE, ls=':', lw=0.9)
    ax_b.set_xticks(x_s); ax_b.set_xticklabels([f'Seed {s}' for s in seeds], fontweight='bold')
    ax_b.set_ylim(78, 101); ax_b.set_ylabel('Empirical test coverage (%)')
    ax_b.set_title('b  Per-seed conformal reproducibility', loc='left', pad=6)
    ax_b.legend(loc='lower right', ncol=2, frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.5)
    ax_b.grid(axis='y', alpha=0.22, color='#CBD5E1')

    # Panel c: Spot read depth vs Fisher reliability & credible width across 10 deciles
    ax_c = fig.add_subplot(gs[0, 2])
    ord_r = np.argsort([r['reads_mean'] for r in dec])
    rds_m = [dec[i]['reads_mean'] for i in ord_r]
    w90_m = [dec[i]['w90_mean'] for i in ord_r]
    mae_m = [dec[i]['mae_mean'] for i in ord_r]
    ax_c.plot(rds_m, w90_m, 's-', color=BLUE, lw=1.9, ms=5.0, label='Posterior 90% width')
    ax_c.plot(rds_m, mae_m, 'o-', color=ROSE, lw=1.9, ms=5.0, label='Empirical spot MAE')
    ax_c.set_xscale('log')
    ax_c.set_xlabel('Mean somatic reads per spot (log scale)')
    ax_c.set_ylabel('Width / MAE across Fisher deciles')
    ax_c.set_title('c  Adaptive uncertainty scaling vs depth', loc='left', pad=6)
    ax_c.legend(loc='upper right', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.8)
    ax_c.grid(alpha=0.22, color='#CBD5E1')

    fig.suptitle('Extended Data Fig. 6 | Split-conformal U1 coverage–width frontier, seed reproducibility & depth-adaptive uncertainty',
                 fontsize=10.5, fontweight='bold', y=0.97, color=INK)
    save_ed(fig, 4, 'conformal_calibration_pareto')


def build_ed7_whitebox_tissues() -> None:
    """Extended Data Fig. 7: White-Box Spatial Introspection on Decoupled S5 (patient_910033) & Human cSCC P4_rep1."""
    wb33 = np.load(NCS / 'e3_introspection/whitebox_patient_910033.npz')
    wbc = np.load(NCS / 'e3_introspection/whitebox_cscc_P4_rep1.npz')

    fig = plt.figure(figsize=(15.0, 7.6))
    gs = gridspec.GridSpec(2, 4, hspace=0.28, wspace=0.30, left=0.045, right=0.975, top=0.89, bottom=0.06)

    rel_cmap = LinearSegmentedColormap.from_list('f_rel', ['#F1F5F9', '#BAE6FD', '#38BDF8', '#2563EB', '#1E3A8A'], N=256)
    edge_cmap = LinearSegmentedColormap.from_list('e_cut', ['#DC2626', '#FCA5A5', '#CBD5E1', '#5EEAD4', '#0F766E'], N=256)

    # Row 0: S5 Decoupled Case (patient_910033)
    co = wb33['coords']
    for ci, (arr, ttl, is_cont) in enumerate([
        (wb33['pi_true'], 'a  S5 Ground Truth\n(patient_910033)', False),
        (wb33['pi_round1'], f"Round 1 (t=1)\nMAE={np.abs(wb33['pi_round1']-wb33['pi_true']).mean():.3f}", False),
        (wb33['pi_converged'], f"Converged SCULPT\nMAE={np.abs(wb33['pi_converged']-wb33['pi_true']).mean():.3f}", False),
        (wb33['reliability'], 'Fisher Observability rₛ', True),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        if not is_cont:
            dom = np.argmax(arr, axis=1)
            ax.scatter(co[:, 0], co[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=18, edgecolors='#374151', linewidths=0.2)
        else:
            sc = ax.scatter(co[:, 0], co[:, 1], c=arr, cmap=rel_cmap, vmin=0.3, vmax=1.0, s=18, edgecolors='#374151', linewidths=0.2)
            cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.02); cb.ax.tick_params(labelsize=6.3)
        frame_spatial_ax(ax, pad_frac=0.06, ec='#D9A8B0' if ci == 2 else FRAME_EC)
        add_facet_header(ax, ttl, color=ROSE if ci == 2 else INK, fontsize=7.4)

    # Row 1: Human cSCC P4_rep1 White-Box Diagnostics
    cc = np.column_stack([wbc['coords'][:, 0], -wbc['coords'][:, 1]])
    dom_c = np.argmax(wbc['pi_converged'], axis=1)

    ax1 = fig.add_subplot(gs[1, 0])
    ax1.scatter(cc[:, 0], cc[:, 1], c=[CLONE_PALETTE[c] for c in dom_c], s=11, edgecolors='#374151', linewidths=0.16)
    frame_spatial_ax(ax1, pad_frac=0.05, ec='#D9A8B0')
    add_facet_header(ax1, 'b  cSCC P4_rep1\nSCULPT ZeroShot Domains', color=ROSE, fontsize=7.4)

    ax2 = fig.add_subplot(gs[1, 1])
    sc2 = ax2.scatter(cc[:, 0], cc[:, 1], c=wbc['reliability'], cmap=rel_cmap, vmin=0.0, vmax=1.0, s=11, edgecolors='none')
    frame_spatial_ax(ax2, pad_frac=0.05)
    add_facet_header(ax2, 'cSCC Spot Fisher rₛ\n(sparse SNV capture)', color='#1E3A8A', fontsize=7.4)
    cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.042, pad=0.02); cb2.ax.tick_params(labelsize=6.3)

    ax3 = fig.add_subplot(gs[1, 2])
    ed = wbc['edges']; ns = ed[0] != ed[1]
    du, su = ed[0, ns], ed[1, ns]
    med_d = float(np.median(cKDTree(cc).query(cc, k=2)[0][:, 1]))
    sh = np.linalg.norm(cc[du] - cc[su], axis=1) <= med_d * 1.45
    du_s, su_s = du[sh], su[sh]
    rat = wbc['wT'][ns][sh] / np.maximum(wbc['w0'][ns][sh], 1e-8)
    lc = LineCollection(np.stack([cc[du_s], cc[su_s]], axis=1), array=np.clip(rat, 0.5, 1.5), cmap=edge_cmap, linewidths=0.75, alpha=0.8)
    ax3.add_collection(lc)
    ax3.scatter(cc[:, 0], cc[:, 1], c=[CLONE_PALETTE[c] for c in dom_c], s=7, edgecolors='none', zorder=3)
    ax3.set_xlim(cc[:, 0].min() - med_d, cc[:, 0].max() + med_d)
    ax3.set_ylim(cc[:, 1].min() - med_d, cc[:, 1].max() + med_d)
    frame_spatial_ax(ax3, pad_frac=None)
    add_facet_header(ax3, 'cSCC Graph W⁽ᵀ⁾ / W⁽⁰⁾\n(edge modulation)', color='#0F766E', fontsize=7.4)
    cb3 = fig.colorbar(lc, ax=ax3, fraction=0.042, pad=0.02); cb3.ax.tick_params(labelsize=6.3)

    ax4 = fig.add_subplot(gs[1, 3])
    same_cl = dom_c[du] == dom_c[su]
    r_all = wbc['wT'][ns] / np.maximum(wbc['w0'][ns], 1e-8)
    bp = ax4.boxplot([r_all[same_cl], r_all[~same_cl]], positions=[0, 1], widths=0.48, patch_artist=True, showfliers=False,
                     medianprops=dict(color=INK, lw=1.4))
    bp['boxes'][0].set_facecolor('#99F6E4'); bp['boxes'][1].set_facecolor('#FECACA')
    ax4.set_xticks([0, 1]); ax4.set_xticklabels(['Same-clone\nedges', 'Cross-clone\nborder edges'], fontweight='bold')
    ax4.set_ylabel('Edge weight retention W⁽ᵀ⁾ / W⁽⁰⁾')
    ax4.set_title('c  cSCC border vs interior edges', loc='left', fontsize=8.2, pad=6)
    ax4.grid(axis='y', alpha=0.22, color='#CBD5E1')

    fig.suptitle('Extended Data Fig. 7 | White-box spatial introspection of Fisher reliability and graph edge modulation on S5 and human cSCC',
                 fontsize=10.5, fontweight='bold', y=0.975, color=INK)
    save_ed(fig, 2, 'whitebox_s5_and_cscc')


def build_ed8_scaling_memory(ncs: dict) -> None:
    """Extended Data Fig. 8: CPU/NPU Runtime Breakdown, Peak Memory Scaling & B80 Single-Core Wall-Clock Audit."""
    e1 = ncs['e1_scaling']
    grid = e1['grid']
    ns = np.array([r['n_spots'] for r in grid], dtype=float)

    fig = plt.figure(figsize=(13.2, 4.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.10, 1.05], wspace=0.30, left=0.06, right=0.98, top=0.85, bottom=0.16)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.loglog(ns, [r['sculpt_npu_s_mean'] for r in grid], 'o-', color=ROSE, lw=2.1, ms=5.0, label='SCULPT Loop (NPU)')
    ax_a.loglog(ns, [r['sculpt_cpu16_s_mean'] for r in grid], 's-', color=SAGE, lw=1.8, ms=4.6, label='SCULPT Loop (CPU 16t)')
    ax_a.loglog(ns, [r['dna_weighted_map_1t_s'] for r in grid], '^--', color=PEWTER, lw=1.5, ms=4.3, label='DNA_weighted_MAP (1t)')
    ax_a.loglog(ns, [r['sculpt_npu_sp_s_mean'] for r in grid], 'D:', color=BLUSH, lw=1.5, ms=4.2, label='SCULPT 1-Pass (NPU)')
    ax_a.set_xticks([128, 512, 2500, 10000, 18288]); ax_a.set_xticklabels(['128', '512', '2.5k', '10k', '18.3k'])
    ax_a.set_xlabel('Spatial spots / beads N'); ax_a.set_ylabel('Wall-clock runtime (s)')
    ax_a.set_title('a  SCULPT hardware runtime breakdown', loc='left', pad=6)
    ax_a.legend(loc='upper left', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.6)
    ax_a.grid(True, which='major', alpha=0.22, color='#CBD5E1')

    ax_b = fig.add_subplot(gs[0, 1])
    npu_mb = np.array([r['sculpt_npu_peak_mb'] for r in grid])
    cpu_mb = np.array([r['sculpt_cpu_footprint_mb'] for r in grid])
    ax_b.plot(ns / 1000.0, npu_mb, 'o-', color=ROSE, lw=2.1, ms=5.0, label='NPU peak allocated (MB)')
    ax_b.plot(ns / 1000.0, cpu_mb, 's--', color=BLUE, lw=1.8, ms=4.6, label='CPU active tensor footprint (MB)')
    slope_mb = (npu_mb[-1] - npu_mb[2]) / (ns[-1] - ns[2])
    ax_b.text(0.05, 0.88, f'Linear memory slope:\n{slope_mb*1000:.1f} MB per 1,000 spots\n(1.40 GB at N = 18,288)',
              transform=ax_b.transAxes, va='top', fontsize=7.1, fontweight='bold',
              bbox=dict(boxstyle='round,pad=0.25', fc='#FDF2F3', ec='#D9A8B0', lw=0.65))
    ax_b.set_xlabel('Spatial spots / beads (×10³)')
    ax_b.set_ylabel('Peak memory (MB)')
    ax_b.set_title('b  Strict O(NkC) linear memory scaling', loc='left', pad=6)
    ax_b.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.6)
    ax_b.grid(alpha=0.22, color='#CBD5E1')

    ax_c = fig.add_subplot(gs[0, 2])
    b80_w = e1['b80_audited_30k_wall_seconds']
    items = [
        ('SCULPT\n(1 CPU core)', b80_w['sculpt_cpu_1t']['median_s'], ROSE),
        ('Tumoroscope\n(30k, 1 core)', b80_w['tumoroscope']['median_s'], PLUM),
        ('ClonalGE\n(30k, 1 core)', b80_w['clonalge']['median_s'], BLUE),
    ]
    bars = ax_c.bar(range(3), [x[1] for x in items], width=0.52, color=[x[2] for x in items], edgecolor='#374151', lw=0.55)
    ax_c.set_yscale('log'); ax_c.set_ylim(5, 2.5e4)
    for i, (_, v, col) in enumerate(items):
        ax_c.text(i, v * 1.25, f'{v:.1f} s', ha='center', va='bottom', fontsize=7.2, fontweight='bold' if i == 0 else 'normal', color=col if i == 0 else INK)
    ax_c.set_xticks(range(3)); ax_c.set_xticklabels([x[0] for x in items], fontsize=7.3)
    ax_c.set_ylabel('Median B80 single-core time (s, log)')
    ax_c.set_title('c  Audited B80 single-core runtime (n=80)', loc='left', pad=6)
    ax_c.grid(axis='y', alpha=0.22, color='#CBD5E1')

    fig.suptitle('Extended Data Fig. 8 | Empirical CPU/NPU runtime scaling, linear memory footprint & audited B80 single-core latency',
                 fontsize=10.5, fontweight='bold', y=0.97, color=INK)
    save_ed(fig, 5, 'runtime_and_memory_scaling')


# =============================================================================
# PURE-INTEGER SUPPLEMENTARY FIGS. 1–10 (FOR SUPPLEMENTARY INFORMATION PDF)
# =============================================================================
def build_all_supp_figs(master: dict, ncs: dict) -> None:
    e3 = ncs['e3_introspection']
    e4 = ncs['e4_robustness']
    BY = master['b80']['by']
    MB = master['calibration_and_mrd']['mrd_b80']
    MR = master['calibration_and_mrd']['mrd_real']

    # --- Supplementary Fig. 1: k-NN neighborhood size sensitivity ---
    fig = plt.figure(figsize=(11.2, 4.0))
    gs = gridspec.GridSpec(1, 2, wspace=0.28, left=0.08, right=0.97, top=0.84, bottom=0.16)
    ks = ['8', '12', '16', '24', '32', '48']
    kx = [int(k) for k in ks]
    k_mae = [e4['knn_degree_sweep'][k]['mae']['mean'] for k in ks]
    k_lo = [e4['knn_degree_sweep'][k]['mae']['lo95'] for k in ks]
    k_hi = [e4['knn_degree_sweep'][k]['mae']['hi95'] for k in ks]
    k_ps = [e4['knn_degree_sweep'][k]['mean_passes'] for k in ks]
    k_sc = [e4['knn_degree_sweep'][k]['mean_sec'] for k in ks]

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.fill_between(kx, k_lo, k_hi, color=ROSE, alpha=0.15, lw=0)
    ax1.plot(kx, k_mae, 'o-', color=ROSE, lw=2.0, ms=5.5, label='B80 Clone MAE (95% CI)')
    ax1.axvline(24, color=SLATE, ls='--', lw=1.0, label='Default k = 24')
    ax1.set_xticks(kx); ax1.set_xlabel('Spatial k-NN neighborhood degree k'); ax1.set_ylabel('B80 Clone MAE (↓)')
    ax1.set_title('a  Accuracy vs spatial neighborhood degree k', loc='left', pad=6)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor=FRAME_EC); ax1.grid(alpha=0.22, color='#CBD5E1')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(kx, k_ps, 's-', color=BLUE, lw=1.9, ms=5.2, label='Mean executed passes')
    ax2_r = ax2.twinx(); ax2_r.spines['top'].set_visible(False); ax2_r.spines['right'].set_visible(True)
    ax2_r.plot(kx, k_sc, '^--', color=SAGE, lw=1.8, ms=5.0, label='CPU latency (s)')
    ax2.set_xticks(kx); ax2.set_xlabel('Spatial k-NN neighborhood degree k'); ax2.set_ylabel('Mean stopping round T', color=BLUE)
    ax2_r.set_ylabel('Single-thread runtime (s)', color=SAGE)
    ax2.set_title('b  Convergence passes & latency across k', loc='left', pad=6); ax2.grid(alpha=0.22, color='#CBD5E1')
    fig.suptitle('Supplementary Fig. 1 | Sensitivity of frozen SCULPT to spatial k-NN neighborhood degree k on B80 (n = 80)', fontsize=10.2, fontweight='bold', y=0.97)
    save_supp(fig, 3, 'knn_sensitivity')

    # --- Supplementary Fig. 2: Stopping tolerance Pareto ---
    fig = plt.figure(figsize=(11.2, 4.0))
    gs = gridspec.GridSpec(1, 2, wspace=0.28, left=0.08, right=0.97, top=0.84, bottom=0.16)
    tols = ['0.001', '0.002', '0.005', '0.010', '0.020', '0.050']
    tx = [float(t) for t in tols]
    t_mae = [e4['convergence_tolerance_sweep'][t]['mae']['mean'] for t in tols]
    t_ps = [e4['convergence_tolerance_sweep'][t]['mean_passes'] for t in tols]
    t_sc = [e4['convergence_tolerance_sweep'][t]['mean_sec'] for t in tols]

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.semilogx(tx, t_mae, 'o-', color=ROSE, lw=2.0, ms=5.5)
    ax1.axvline(0.005, color=SLATE, ls='--', lw=1.0, label='Default τ_π = 0.005')
    ax1.set_ylim(0.110, 0.125); ax1.set_xlabel('Composition stopping tolerance τ_π (log scale)'); ax1.set_ylabel('B80 Clone MAE (↓)')
    ax1.set_title('a  Clone MAE stability across 50× tolerance range', loc='left', pad=6)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor=FRAME_EC); ax1.grid(alpha=0.22, color='#CBD5E1')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t_sc, t_mae, 'D-', color=BLUE, lw=1.9, ms=5.5)
    for t_s, sc_v, mv in zip(tols, t_sc, t_mae):
        off_xy = (-34, -12) if t_s == '0.002' else ((-18, 6) if t_s == '0.001' else (3, 4))
        ax2.annotate(f'τ={t_s}', (sc_v, mv), xytext=off_xy, textcoords='offset points', fontsize=6.6)
    ax2.set_ylim(0.112, 0.122); ax2.set_xlabel('Mean single-core runtime per patient (s)'); ax2.set_ylabel('B80 Clone MAE (↓)')
    ax2.set_title('b  Runtime–accuracy Pareto across stopping tolerances', loc='left', pad=6); ax2.grid(alpha=0.22, color='#CBD5E1')
    fig.suptitle('Supplementary Fig. 2 | Equilibrium stopping tolerance sensitivity and speed–accuracy trade-off on B80', fontsize=10.2, fontweight='bold', y=0.97)
    save_supp(fig, 4, 'stopping_tolerance_pareto')

    # --- Supplementary Fig. 3: Adversarial candidate-tree prior skew recovery ---
    fig = plt.figure(figsize=(11.8, 4.1))
    gs = gridspec.GridSpec(1, 2, wspace=0.28, left=0.07, right=0.97, top=0.84, bottom=0.16)
    wks = ['0.05', '0.10', '0.20', '0.50', '0.80', '0.90']
    wx = [float(w) for w in wks]
    adv_b = e4['adversarial_tree_prior_b80']
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(wx, [adv_b[w]['sculpt_omega_true_mean'] for w in wks], 'o-', color=ROSE, lw=2.1, ms=5.4, label='SCULPT posterior ω(true)')
    ax1.plot(wx, [adv_b[w]['notreefb_omega_true_mean'] for w in wks], 's--', color=PEWTER, lw=1.7, ms=4.8, label='w/o Tree Feedback ω(true)')
    ax1.axhline(0.5, color=SLATE, ls=':', lw=0.9)
    ax1.set_xlabel('Adversarial prior weight assigned to true tree ω⁰(true)')
    ax1.set_ylabel('Converged posterior mass ω⁽ᵀ⁾(true)')
    ax1.set_title('a  B80 posterior recovery under 95%-wrong tree prior', loc='left', pad=6)
    ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=FRAME_EC); ax1.grid(alpha=0.22, color='#CBD5E1')

    ax2 = fig.add_subplot(gs[0, 1])
    cscc_adv = e4['adversarial_tree_prior_real_cscc']
    # Note: in cSCC_adv, key w0_bif was assigned to Cand 0 (Linear), so true Bifurcating prior is (1 - w0_bif) and posterior is (1 - val)!
    bif_priors = [round(1.0 - float(k), 2) for k in reversed(wks)]
    p4_1_post = [1.0 - cscc_adv['P4_rep1'][k] for k in reversed(wks)]
    p4_2_post = [1.0 - cscc_adv['P4_rep2'][k] for k in reversed(wks)]
    ax2.plot(bif_priors, p4_1_post, 'o-', color=ROSE, lw=2.1, ms=5.4, label='cSCC P4_rep1 ω(Bifurcating)')
    ax2.plot(bif_priors, p4_2_post, '^-', color=BLUE, lw=1.9, ms=5.0, label='cSCC P4_rep2 ω(Bifurcating)')
    ax2.plot(bif_priors, bif_priors, '--', color=PEWTER, lw=1.3, label='No-feedback baseline (y = x)')
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel('Upstream bulk prior on Bifurcating tree ω⁰(Bifurc.)')
    ax2.set_ylabel('SCULPT posterior ω⁽ᵀ⁾(Bifurc.)')
    ax2.set_title('b  Human cSCC recovery from 90%-wrong linear prior', loc='left', pad=6)
    ax2.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=FRAME_EC); ax2.grid(alpha=0.22, color='#CBD5E1')
    fig.suptitle('Supplementary Fig. 3 | Recovery of true clonal phylogeny under adversarial upstream bulk tree priors', fontsize=10.2, fontweight='bold', y=0.97)
    save_supp(fig, 5, 'adversarial_tree_prior_recovery')

    # --- Supplementary Fig. 4: Bulk frequency corruption & Beta-Binomial overdispersion mismatch ---
    fig = plt.figure(figsize=(11.8, 4.1))
    gs = gridspec.GridSpec(1, 2, wspace=0.28, left=0.07, right=0.97, top=0.84, bottom=0.16)
    fks = ['sigma_0.00', 'sigma_0.25', 'sigma_0.50', 'sigma_1.00', 'sigma_1.50', 'flat_uniform']
    flbls = ['σ=0\n(Clean)', 'σ=0.25', 'σ=0.50', 'σ=1.00', 'σ=1.50', 'Flat\n(1/C)']
    f_m = [e4['corrupted_bulk_frequency_prior'][k]['mean'] for k in fks]
    f_lo = [f_m[i] - e4['corrupted_bulk_frequency_prior'][k]['lo95'] for i, k in enumerate(fks)]
    f_hi = [e4['corrupted_bulk_frequency_prior'][k]['hi95'] - f_m[i] for i, k in enumerate(fks)]
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.bar(range(len(fks)), f_m, width=0.54, color=[ROSE if i == 0 else BLUE for i in range(len(fks))], edgecolor='#374151', lw=0.5, alpha=0.85)
    ax1.errorbar(range(len(fks)), f_m, yerr=[f_lo, f_hi], fmt='none', ecolor=INK, lw=1.0, capsize=2.5)
    ax1.axhline(BY['matched|clonalge_30k']['clone_mae']['mean'], color=PLUM, ls='--', lw=1.2, label='ClonalGE (clean prior = 0.148)')
    ax1.set_xticks(range(len(fks))); ax1.set_xticklabels(flbls, fontsize=7.2); ax1.set_ylim(0, 0.175)
    ax1.set_ylabel('B80 Clone MAE (↓, 95% CI)')
    ax1.set_title('a  Robustness to noisy / flat bulk frequency priors', loc='left', pad=6)
    ax1.legend(loc='upper left', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.8); ax1.grid(axis='y', alpha=0.22, color='#CBD5E1')

    ax2 = fig.add_subplot(gs[0, 1])
    kaps = ['10', '20', '40', '100', '500']
    kp_m = [e4['overdispersion_kappa_mismatch'][k]['mean'] for k in kaps]
    kp_lo = [kp_m[i] - e4['overdispersion_kappa_mismatch'][k]['lo95'] for i, k in enumerate(kaps)]
    kp_hi = [e4['overdispersion_kappa_mismatch'][k]['hi95'] - kp_m[i] for i, k in enumerate(kaps)]
    ax2.bar(range(len(kaps)), kp_m, width=0.52, color=[ROSE if k == '40' else SAGE for k in kaps], edgecolor='#374151', lw=0.5, alpha=0.85)
    ax2.errorbar(range(len(kaps)), kp_m, yerr=[kp_lo, kp_hi], fmt='none', ecolor=INK, lw=1.0, capsize=2.5)
    ax2.set_xticks(range(len(kaps))); ax2.set_xticklabels([f'κ={k}' + ('\n(match)' if k == '40' else '') for k in kaps], fontsize=7.3)
    ax2.set_ylim(0, 0.175); ax2.set_xlabel('True generative Beta-Binomial concentration κ_true (model fixed at κ=40)')
    ax2.set_ylabel('B80 Clone MAE (↓, 95% CI)')
    ax2.set_title('b  50× overdispersion misspecification stability', loc='left', pad=6); ax2.grid(axis='y', alpha=0.22, color='#CBD5E1')
    fig.suptitle('Supplementary Fig. 4 | Robustness to upstream bulk clonal frequency corruption and allele count overdispersion mismatch', fontsize=10.2, fontweight='bold', y=0.97)
    save_supp(fig, 6, 'prior_noise_and_overdispersion')

    # --- Supplementary Fig. 5: Architectural progression across formulation milestones ---
    fig = plt.figure(figsize=(10.6, 4.2))
    ax = fig.add_subplot(111)
    milestones = [
        ('v44_old', 'Static Graph +\nHomogeneous Train', PEWTER),
        ('v45_old_dual_fixed4', 'Dual Feedback +\nFixed 4-Round (Homog.)', '#93C5FD'),
        ('v45_hetero_dual', 'Fixed-Gene K=4 +\nHeterogeneous Train', BLUE),
        ('v46', 'Gene-Agnostic SVD +\nMulti-K (No ELBO-Grad)', SAGE),
        ('v47_fixed6', 'ELBO-Grad Loop +\nFixed 6-Round Cap', BLUSH),
        ('v47_conv', 'SCULPT (ELBO-Grad +\nAdaptive Equilibrium)', ROSE),
    ]
    ms_v = [BY[f'matched|{k}']['clone_mae']['mean'] for k, _, _ in milestones]
    ms_id = [BY[f'DNA_identity|{k}']['clone_mae']['mean'] for k, _, _ in milestones]
    xm = np.arange(len(milestones)); w = 0.35
    ax.bar(xm - w/2, ms_v, width=w, color=[c for _, _, c in milestones], edgecolor='#374151', lw=0.5, label='Matched Clone MAE (n=80)')
    ax.bar(xm + w/2, ms_id, width=w, color=[c for _, _, c in milestones], alpha=0.55, edgecolor='#374151', lw=0.5, hatch='//', label='DNA_identity MAE (n=75)')
    for i, (v1, v2) in enumerate(zip(ms_v, ms_id)):
        ax.text(i - w/2, v1 + 0.004, f'{v1:.3f}', ha='center', fontsize=6.7, fontweight='bold' if i == 5 else 'normal')
        ax.text(i + w/2, v2 + 0.004, f'{v2:.3f}', ha='center', fontsize=6.7, fontweight='bold' if i == 5 else 'normal')
    ax.set_xticks(xm); ax.set_xticklabels([l for _, l, _ in milestones], fontsize=7.2)
    ax.set_ylim(0, 0.235); ax.set_ylabel('B80 Clone MAE (↓)')
    ax.set_title('Progressive error reduction across SCULPT architectural design milestones on B80', loc='left', pad=8)
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor=FRAME_EC); ax.grid(axis='y', alpha=0.22, color='#CBD5E1')
    save_supp(fig, 2, 'architectural_progression')

    # --- Supplementary Fig. 6: Fine-grained B80 sub-estimand error & rare-clone AP ---
    fig = plt.figure(figsize=(11.8, 4.3))
    gs = gridspec.GridSpec(1, 2, wspace=0.26, left=0.07, right=0.97, top=0.84, bottom=0.18)
    m_comp = [('v47_conv', 'SCULPT', ROSE), ('clonalge_30k', 'ClonalGE', BLUE), ('dna_MAP', 'DNA_MAP', PEWTER), ('spatialcd', 'SpatialCD', SAGE), ('tumoroscope_30k', 'Tumoroscope', PLUM)]
    sub_m = [('normal_mae', 'Normal\nMAE'), ('tumor_conditional_mae', 'Tumor-Cond.\nMAE'), ('boundary_mae', 'Boundary\nMAE'), ('neighbor_contrast_mae', 'Neighbor\nContrast')]
    ax1 = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(sub_m)); bw = 0.15
    for mi, (mk, ml, mc) in enumerate(m_comp):
        ax1.bar(xs + (mi - 2)*bw, [BY[f'matched|{mk}'][sk]['mean'] for sk, _ in sub_m], width=bw*0.9, color=mc, edgecolor='#374151', lw=0.4, label=ml)
    ax1.set_xticks(xs); ax1.set_xticklabels([l for _, l in sub_m], fontweight='bold'); ax1.set_ylabel('Sub-estimand MAE (↓)')
    ax1.set_title('a  Fine-grained spatial & boundary error breakdown', loc='left', pad=6)
    ax1.legend(loc='upper left', ncol=2, frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.5); ax1.grid(axis='y', alpha=0.22, color='#CBD5E1')

    ax2 = fig.add_subplot(gs[0, 1])
    ap_m = [('mean_score_rare_clone_ap_1pct', 'Rare Clone AP (<1% share)'), ('mean_score_rare_clone_ap_5pct', 'Rare Clone AP (<5% share)')]
    xa = np.arange(2)
    for mi, (mk, ml, mc) in enumerate(m_comp):
        ax2.bar(xa + (mi - 2)*bw, [BY[f'matched|{mk}'][ak]['mean'] for ak, _ in ap_m], width=bw*0.9, color=mc, edgecolor='#374151', lw=0.4, label=ml)
    ax2.set_xticks(xa); ax2.set_xticklabels([l for _, l in ap_m], fontweight='bold'); ax2.set_ylabel('Average precision (↑)')
    ax2.set_title('b  Rare subclone detection precision on B80', loc='left', pad=6); ax2.grid(axis='y', alpha=0.22, color='#CBD5E1')
    fig.suptitle('Supplementary Fig. 6 | Fine-grained B80 sub-estimand error decomposition and rare subclone precision', fontsize=10.2, fontweight='bold', y=0.97)
    save_supp(fig, 1, 'b80_subestimands_and_rare_ap')

    # --- Supplementary Fig. 7: Per-cohort biophysical ASE held-out residual distributions ---
    ase_pts = np.load(NCS / 'e3_introspection/ase_locus_calibration_points.npz')
    fig = plt.figure(figsize=(11.8, 4.0))
    gs = gridspec.GridSpec(1, 3, wspace=0.28, left=0.07, right=0.98, top=0.83, bottom=0.17)
    for idx, (ck, clbl, ccol) in enumerate([('prostate', 'Prostate (83 loci)', '#3A6EA5'), ('breast', 'Breast X=∅ (228 loci)', ROSE), ('cscc', 'cSCC (covered loci)', SAGE)]):
        ax = fig.add_subplot(gs[0, idx])
        cm = ase_pts['cohorts'] == ck
        err_zs = np.abs(ase_pts['zs_vaf'][cm] - ase_pts['emp_vaf'][cm])
        err_as = np.abs(ase_pts['ase_vaf'][cm] - ase_pts['emp_vaf'][cm])
        bp = ax.boxplot([err_zs, err_as], positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.4))
        bp['boxes'][0].set_facecolor('#E2E8F0'); bp['boxes'][1].set_facecolor(ccol); bp['boxes'][1].set_alpha(0.65)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['ZeroShot\n(δ_m = 0)', 'Refined_ASE\n(fit-only δ_m)'], fontweight='bold')
        ax.set_ylabel('Held-out |VAF_pred − VAF_test|' if idx == 0 else '')
        st_c = e3['clinical_ase_calibration'][ck]
        ax.set_title(f'{chr(97+idx)}  {clbl}\nMAE: {st_c["zs_weighted_vaf_mae"]:.3f} → {st_c["ase_weighted_vaf_mae"]:.3f}', loc='left', fontsize=8.1, pad=6)
        ax.grid(axis='y', alpha=0.22, color='#CBD5E1')
    fig.suptitle('Supplementary Fig. 7 | Held-out locus VAF absolute error before and after observation-only biophysical ASE calibration', fontsize=10.1, fontweight='bold', y=0.97)
    save_supp(fig, 7, 'ase_cohort_vaf_residuals')

    # --- Supplementary Fig. 8: All 3 Human Prostate Sections Across 5 Methods ---
    fig = plt.figure(figsize=(13.2, 7.6))
    gs = gridspec.GridSpec(3, 5, hspace=0.18, wspace=0.10, left=0.06, right=0.97, top=0.90, bottom=0.06)
    p_meths = [('evoloop_ase', 'SCULPT (ASE)', ROSE), ('evoloop_zs', 'SCULPT (ZeroShot)', BLUSH),
               ('dna_map', 'DNA_weighted_MAP', PEWTER), ('tumoroscope', 'Tumoroscope', PLUM), ('clonalge', 'ClonalGE', BLUE)]
    for ri, sec in enumerate(('P1.2', 'P2.4', 'P3.3')):
        ds = load_real_section_split('prostate', sec, 42)
        xy = np.column_stack([ds['coords'][:, 0], -ds['coords'][:, 1]])
        for ci, (mk, ml, mc) in enumerate(p_meths):
            ax = fig.add_subplot(gs[ri, ci])
            Hm = load_real_mean(mk, 'prostate', sec)
            dom = np.argmax(Hm, axis=1)
            ax.scatter(xy[:, 0], xy[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=26, edgecolors='#374151', linewidths=0.22)
            frame_spatial_ax(ax, pad_frac=0.08, ec='#D9A8B0' if ci == 0 else FRAME_EC)
            if ri == 0:
                add_facet_header(ax, ml, color=mc, fontsize=7.4)
            if ci == 0:
                ax.set_ylabel(f'{sec}\n(n={len(xy)})', fontsize=7.6, fontweight='bold', rotation=0, labelpad=28, va='center')
    fig.suptitle('Supplementary Fig. 8 | Complete 3-section human Prostate clonal territory comparison across all methods', fontsize=10.4, fontweight='bold', y=0.97)
    save_supp(fig, 8, 'prostate_all_sections_comparison')

    # --- Supplementary Fig. 9: All 6 Expression-Free Breast Sections Across 4 Methods ---
    fig = plt.figure(figsize=(11.6, 12.8))
    gs = gridspec.GridSpec(6, 4, hspace=0.12, wspace=0.09, left=0.08, right=0.97, top=0.93, bottom=0.04)
    b_meths = [('evoloop_ase', 'SCULPT (ASE)', ROSE), ('evoloop_zs', 'SCULPT (ZeroShot)', BLUSH),
               ('tumoroscope', 'Tumoroscope', PLUM), ('dna_map', 'DNA_weighted_MAP', PEWTER)]
    b_secs = ['112_C1', '112_D1', '114_C1', '114_D1', '113_A1', '113_B1']
    for ri, sec in enumerate(b_secs):
        ds = load_real_section_split('breast', sec, 42)
        xy = np.column_stack([ds['coords'][:, 0], -ds['coords'][:, 1]])
        for ci, (mk, ml, mc) in enumerate(b_meths):
            ax = fig.add_subplot(gs[ri, ci])
            Hm = load_real_mean(mk, 'breast', sec)
            dom = np.argmax(Hm, axis=1)
            ax.scatter(xy[:, 0], xy[:, 1], c=[CLONE_PALETTE[c] for c in dom], s=3.2, edgecolors='none', rasterized=True)
            frame_spatial_ax(ax, pad_frac=0.05, ec='#D9A8B0' if ci == 0 else FRAME_EC)
            if ri == 0:
                add_facet_header(ax, ml, color=mc, fontsize=7.5)
            if ci == 0:
                ax.set_ylabel(f'{sec}\n(n={len(xy)})', fontsize=7.4, fontweight='bold', rotation=0, labelpad=30, va='center')
    fig.suptitle('Supplementary Fig. 9 | Complete 6-section expression-free human Breast (X = ∅) comparison (ClonalGE N/A)', fontsize=10.4, fontweight='bold', y=0.975)
    save_supp(fig, 9, 'breast_all_sections_comparison')

    # --- Supplementary Fig. 10: Lightweight Downstream Showcase — In-Silico ctDNA MRD Panel Design (Supplementary Note 4) ---
    fig = plt.figure(figsize=(12.2, 4.2))
    gs = gridspec.GridSpec(1, 3, wspace=0.28, left=0.06, right=0.98, top=0.84, bottom=0.16)
    budgets = ['budget_5', 'budget_10', 'budget_15']
    blbls = ['B = 5', 'B = 10', 'B = 15']
    m_list = [
        ('EvoLoop_v47', 'SCULPT', ROSE),
        ('DNA_weighted_MAP', 'DNA_weighted_MAP', PEWTER),
        ('ClonalGE_30k', 'ClonalGE (30k)', BLUE),
        ('Tumoroscope_30k', 'Tumoroscope (30k)', PLUM),
        ('Oracle', 'Oracle (True Tree)', SAGE),
    ]
    x = np.arange(3); bw = 0.155
    ax_a = fig.add_subplot(gs[0, 0])
    for mi, (mk, ml, mc) in enumerate(m_list):
        vals = [MB[bk][mk]['lineage_sep_rate'] * 100 for bk in budgets]
        ax_a.bar(x + (mi - 2)*bw, vals, width=bw*0.88, color=mc, edgecolor='#374151', lw=0.45, label=ml)
        if mi == 0:
            for ci, v in enumerate(vals):
                ax_a.text(x[ci] + (mi - 2)*bw, v + 1.5, f'{v:.1f}%', ha='center', fontsize=6.4, fontweight='bold', color=ROSE)
    ax_a.set_xticks(x); ax_a.set_xticklabels(blbls, fontweight='bold'); ax_a.set_ylim(0, 102)
    ax_a.set_ylabel('Subclone lineage separation (%)')
    ax_a.set_title('a  B80 subclone lineage separation', loc='left', pad=6)
    ax_a.legend(loc='upper left', ncol=2, frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.3); ax_a.grid(axis='y', alpha=0.22, color='#CBD5E1')

    ax_b = fig.add_subplot(gs[0, 1])
    for mk, ml, mc, ls_m in [('EvoLoop_v47', 'SCULPT (mean mono.)', ROSE, '-'), ('ClonalGE_30k', 'ClonalGE (mean mono.)', BLUE, '--'),
                             ('Tumoroscope_30k', 'Tumoroscope (mean mono.)', PLUM, '-.'), ('Oracle', 'Oracle (mean mono.)', SAGE, ':')]:
        ax_b.plot(x, [MB[bk][mk]['mono_relapse_sensitivity'] * 100 for bk in budgets], marker='o', ms=5.0, lw=1.8, color=mc, ls=ls_m, label=ml)
    ax_b.plot(x, [MB[bk]['EvoLoop_v47']['worst_clone_sensitivity'] * 100 for bk in budgets], marker='s', ms=4.5, lw=1.4, color='#993D4E', ls='--', label='SCULPT (worst clone)')
    ax_b.set_xticks(x); ax_b.set_xticklabels(blbls, fontweight='bold'); ax_b.set_ylim(38, 96)
    ax_b.set_ylabel('ctDNA relapse sensitivity (%, ≥99% spec.)')
    ax_b.set_title('b  In-silico monoclonal relapse sensitivity', loc='left', pad=6)
    ax_b.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.2); ax_b.grid(alpha=0.22, color='#CBD5E1')

    ax_c = fig.add_subplot(gs[0, 2])
    rcohs = [('prostate', 'Prostate\n(C=5)'), ('breast', 'Breast\n(C=7)'), ('cscc', 'cSCC\n(C=4)')]
    rx = np.arange(3)
    sc_sep = [MR[ck]['EvoLoop_v47_Refined_ASE']['lineage_sep_rate'] * 100 for ck, _ in rcohs]
    tu_sep = [MR[ck]['tumoroscope_official']['lineage_sep_rate'] * 100 for ck, _ in rcohs]
    dm_sep = [MR[ck]['DNA_weighted_MAP']['lineage_sep_rate'] * 100 for ck, _ in rcohs]
    ax_c.bar(rx - 0.24, sc_sep, width=0.23, color=ROSE, edgecolor='#374151', lw=0.5, label='SCULPT (ASE)')
    ax_c.bar(rx, tu_sep, width=0.23, color=PLUM, edgecolor='#374151', lw=0.5, label='Tumoroscope')
    ax_c.bar(rx + 0.24, dm_sep, width=0.23, color=PEWTER, edgecolor='#374151', lw=0.5, label='DNA_weighted_MAP')
    ax_c.set_xticks(rx); ax_c.set_xticklabels([l for _, l in rcohs], fontweight='bold'); ax_c.set_ylim(0, 112)
    ax_c.set_ylabel('Clinical lineage separation (%)')
    ax_c.set_title('c  Clinical cohort MRD lineage separation', loc='left', pad=6)
    ax_c.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=FRAME_EC, fontsize=6.3); ax_c.grid(axis='y', alpha=0.22, color='#CBD5E1')

    fig.suptitle('Supplementary Fig. 10 | Downstream illustrative showcase: spatial-phylogeny-informed ctDNA MRD panel selection (Supplementary Note 4)', fontsize=10.0, fontweight='bold', y=0.97)
    save_supp(fig, 10, 'downstream_mrd_illustrative_showcase')


def main() -> None:
    master = json.loads((V47 / 'eval/v47_conv_master_summary.json').read_text())
    ncs = json.loads((NCS / 'sculpt_ncs_experiments_summary.json').read_text())
    build_ed1_high_throughput(ncs)
    build_ed2_convergence(master, ncs)
    build_ed3_scenarios_and_s5(master)
    build_ed4_additional_clinical(master)
    build_ed5_ablation_and_stress(master)
    build_ed6_conformal_pareto(master, ncs)
    build_ed7_whitebox_tissues()
    build_ed8_scaling_memory(ncs)
    build_all_supp_figs(master, ncs)
    print('[ALL 8 EXTENDED DATA FIGS + 10 SUPPLEMENTARY FIGS COMPLETE]', flush=True)


if __name__ == '__main__':
    main()
