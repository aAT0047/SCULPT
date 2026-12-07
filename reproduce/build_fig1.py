#!/usr/bin/env python3
"""Build SCULPT NCS Main Figure 1 (High-Density Hybrid Architecture + White-Box Introspection):
- Top panels (a–c): Crisp Nature Computational Science pastel vector schematic of SCULPT
  (rendered via CairoSVG at ultra-high resolution with embedded Arimo/DejaVu typography;
  MRD card replaced with Linear O(TNkC) Scalability up to 18,288 Slide-seq beads).
- Bottom panels (d–f): Real E3 white-box mechanistic introspection from frozen SCULPT:
  (d) Analytical Fisher reliability r_s spatial map + 64,224-spot decile MAE/width calibration;
  (e) Adaptive spatial k-NN edge cutting W^(0) -> W^(T) across ground-truth clonal borders + B80 TVD bins;
  (f) 24-round monotone Clone MAE reduction & log-scale contraction of (r_pi, r_W, r_omega) + cSCC tree trajectory.
"""
from __future__ import annotations

import base64
import io
import json
import math
import shutil
import os
from pathlib import Path
from xml.sax.saxutils import escape

import cairosvg
import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.interpolate import griddata

W_DIR = Path(os.environ.get('SCULPT_WORKSPACE', '.'))
OUT_MAIN = W_DIR / 'paper_figures/ncs_main'
OUT_LEGACY = W_DIR / 'paper_figures'
ART_DIR = Path('/root/.gemini/antigravity/brain/9767839c-ccfa-42c8-accf-273b44fb900d')
FONT_DIR = W_DIR / '.agents/skills/vivid-illustration-skill/architecture/source-variants/framed-platform-svg/fonts'

V47_JSON = Path('${SCULPT_DATA_HUB:-./benchmark_data}/v47_conv_ablation_20261126/eval/v47_conv_master_summary.json')
NCS_DIR = Path('${SCULPT_DATA_HUB:-./benchmark_data}/sculpt_ncs_20261206')

OUT_MAIN.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8.2,
    'axes.titlesize': 9.1,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.1,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.2,
    'legend.frameon': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.72,
    'axes.edgecolor': '#475569',
    'xtick.color': '#334155',
    'ytick.color': '#334155',
    'text.color': '#1E293B',
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

HERO_COL = '#C85A6C'
BLUE_COL = '#4A76A4'
TEAL_COL = '#2E9478'
PURPLE_COL = '#7C3AED'
AMBER_COL = '#D97706'
FRAME_EC = '#CBD5E1'
CLONE_PALETTE = ['#E6E3DC', '#D9535E', '#3FA67E', '#3A6EA5']


class SvgBuilder:
    def __init__(self, width: int = 1480, height: int = 875):
        self.w = width
        self.h = height
        self.body: list[str] = []
        self._key = 0

    def nk(self, prefix: str = 'e') -> str:
        self._key += 1
        return f'{prefix}{self._key:04d}'

    def add(self, snippet: str) -> None:
        self.body.append(snippet)

    def rect(self, x, y, w, h, rx=10, fill='#FFFFFF', stroke='#475569', sw=1.4, dash='', opacity=1.0):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        op = f' opacity="{opacity}"' if opacity < 1.0 else ''
        self.add(
            f'<rect data-asset-key="{self.nk()}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" ry="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}{op}/>'
        )

    def circle(self, cx, cy, r, fill='#FFFFFF', stroke='#334155', sw=1.2, opacity=1.0):
        op = f' opacity="{opacity}"' if opacity < 1.0 else ''
        self.add(
            f'<circle data-asset-key="{self.nk()}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{op}/>'
        )

    def line(self, x1, y1, x2, y2, stroke='#334155', sw=1.6, dash='', marker_end=''):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        me = f' marker-end="url(#{marker_end})"' if marker_end else ''
        self.add(
            f'<line data-asset-key="{self.nk()}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{da}{me}/>'
        )

    def path(self, d, fill='none', stroke='#334155', sw=1.8, dash='', marker_end='', opacity=1.0):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        me = f' marker-end="url(#{marker_end})"' if marker_end else ''
        op = f' opacity="{opacity}"' if opacity < 1.0 else ''
        self.add(
            f'<path data-asset-key="{self.nk()}" d="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{da}{me}{op}/>'
        )

    def text(self, x, y, txt, size=13, weight='400', fill='#1E293B', anchor='middle', italic=False, raw=False, rotate=None):
        ff = "'Arimo', 'DejaVu Sans', sans-serif"
        fs = ' font-style="italic"' if italic else ''
        tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ''
        content = txt if raw else escape(txt)
        self.add(
            f'<text data-asset-key="{self.nk("t")}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="{ff}" font-size="{size}" font-weight="{weight}"{fs}{tr} fill="{fill}">{content}</text>'
        )

    def pill(self, x, y, w, h, txt, fill='#E9DDFB', stroke='#7E57C2', text_fill='#2E1065', size=14, weight='700', rx=None, raw=False):
        r = h / 2.0 if rx is None else rx
        self.rect(x, y, w, h, rx=r, fill=fill, stroke=stroke, sw=1.5)
        self.text(x + w / 2.0, y + h / 2.0 + size * 0.35, txt, size=size, weight=weight, fill=text_fill, raw=raw)

    def pill_sub(self, x, y, w, h, base, sub_txt, fill='#E9DDFB', stroke='#7E57C2', text_fill='#2E1065', size=13.5, sub_size=9.4, rx=10):
        self.rect(x, y, w, h, rx=rx, fill=fill, stroke=stroke, sw=1.5)
        cx = x + w / 2.0
        cy = y + h / 2.0 + size * 0.31
        bw = len(base) * size * 0.60
        sw = len(sub_txt) * sub_size * 0.56
        x0 = cx - (bw + sw) / 2.0
        self.text(x0, cy, base, size=size, weight='700', fill=text_fill, anchor='start', italic=True)
        self.text(x0 + bw + 0.6, cy + 3.2, sub_txt, size=sub_size, weight='700', fill=text_fill, anchor='start')

    def draw_encoder_stack(self, x, y, label_top, label_bot, n_bars=4, bar_fill='#FFFFFF', stroke='#1E293B'):
        self.text(x + 21, y - 16, label_top, size=12, weight='700', fill='#1E293B')
        if label_bot:
            self.text(x + 21, y - 3, label_bot, size=11.5, weight='600', fill='#334155')
        for i in range(n_bars):
            bx = x + i * 11
            self.rect(bx, y + 6, 7.5, 34, rx=2.5, fill=bar_fill, stroke=stroke, sw=1.5)

    def draw_tensor_stack(self, x, y, col_top, col_mid, col_bot, label_raw, sub_txt='', sup_txt=''):
        cols = [col_bot, col_mid, col_top]
        for idx in range(3):
            dx = x + (2 - idx) * 6
            dy = y + idx * 5
            self.rect(dx, dy, 16, 48, rx=2, fill=cols[idx], stroke='#475569', sw=1.1)
            for row in range(1, 5):
                self.line(dx, dy + row * 9.6, dx + 16, dy + row * 9.6, stroke='#64748B', sw=0.8)
        cx, ly = x + 15, y + 73
        if sub_txt or sup_txt:
            bw = len(label_raw) * 12.5 * 0.68
            ew = max(len(sub_txt), len(sup_txt)) * 8.2 * 0.58
            x0 = cx - (bw + ew) / 2.0
            self.text(x0, ly, label_raw, size=12.5, weight='700', fill='#1E293B', anchor='start', italic=True)
            if sub_txt:
                self.text(x0 + bw + 0.5, ly + 3.2, sub_txt, size=8.2, weight='700', fill='#1E293B', anchor='start', italic=True)
            if sup_txt:
                self.text(x0 + bw + 0.5, ly - 5.2, sup_txt, size=8.0, weight='700', fill='#1E293B', anchor='start')
        else:
            self.text(cx, ly, label_raw, size=12.5, weight='700', fill='#1E293B', italic=True)

    def draw_mini_spatial_graph(self, cx, cy, scale=1.0, highlight_cut=False):
        s = scale
        pts = [
            (cx - 22 * s, cy + 4 * s, '#DDD6FE', '#6B21A8'),
            (cx - 8 * s, cy - 12 * s, '#DDD6FE', '#6B21A8'),
            (cx - 6 * s, cy + 16 * s, '#DDD6FE', '#6B21A8'),
            (cx + 14 * s, cy - 8 * s, '#BBF7D0', '#15803D'),
            (cx + 20 * s, cy + 14 * s, '#BBF7D0', '#15803D'),
        ]
        for u, v in [(0, 1), (0, 2), (1, 2), (3, 4)]:
            self.line(pts[u][0], pts[u][1], pts[v][0], pts[v][1], stroke='#475569', sw=1.4)
        for u, v in [(1, 3), (2, 4)]:
            if highlight_cut:
                self.line(pts[u][0], pts[u][1], pts[v][0], pts[v][1], stroke='#DC2626', sw=1.2, dash='3,2.5')
            else:
                self.line(pts[u][0], pts[u][1], pts[v][0], pts[v][1], stroke='#64748B', sw=1.3)
        if highlight_cut:
            self.path(f'M {cx+3*s:.1f},{cy-17*s:.1f} Q {cx+1*s:.1f},{cy+3*s:.1f} {cx+7*s:.1f},{cy+22*s:.1f}',
                      stroke='#7C3AED', sw=1.5, dash='2.5,2')
        for px, py, fc, sc in pts:
            self.circle(px, py, 5.2 * s, fill=fc, stroke=sc, sw=1.1)

    def draw_spot_clone_map(self, cx, cy):
        self.path(
            f'M {cx-54:.1f},{cy+10:.1f} C {cx-58:.1f},{cy-16:.1f} {cx-32:.1f},{cy-34:.1f} {cx+6:.1f},{cy-32:.1f} '
            f'C {cx+42:.1f},{cy-30:.1f} {cx+60:.1f},{cy-12:.1f} {cx+54:.1f},{cy+12:.1f} '
            f'C {cx+48:.1f},{cy+32:.1f} {cx+12:.1f},{cy+36:.1f} {cx-24:.1f},{cy+32:.1f} '
            f'C {cx-44:.1f},{cy+28:.1f} {cx-52:.1f},{cy+22:.1f} {cx-54:.1f},{cy+10:.1f} Z',
            fill='#F8FAFC', stroke='#CBD5E1', sw=1.1
        )
        dx_step, dy_step = 8.4, 7.2
        for ri in range(-4, 5):
            for ci in range(-6, 7):
                sx = cx + ci * dx_step + (dx_step * 0.5 if ri % 2 else 0.0)
                sy = cy + ri * dy_step
                u = (sx - cx) / 52.0
                v = (sy - cy) / 30.0
                if (u * u + v * v - 0.18 * u * v) <= 0.92:
                    if u < -0.15 and v < 0.25:
                        col = '#A855F7'
                    elif v >= 0.22 - 0.35 * u and u < 0.38:
                        col = '#FB923C'
                    elif u >= -0.15 and v < 0.12 - 0.15 * u:
                        col = '#4ADE80'
                    else:
                        col = '#60A5FA'
                    self.circle(sx, sy, 3.2, fill=col, stroke='#FFFFFF', sw=0.45)

    def draw_mini_tree(self, cx, cy, scale=1.0, dashed_branch=False):
        c = ['#E9DDFB', '#C4B5FD', '#BBF7D0', '#BFDBFE', '#FDE68A', '#FBCFE8']
        s = scale
        nodes = {
            'r': (cx, cy), 'l': (cx - 18 * s, cy + 19 * s), 'ri': (cx + 18 * s, cy + 19 * s),
            'll': (cx - 28 * s, cy + 38 * s), 'lr': (cx - 9 * s, cy + 38 * s),
            'rl': (cx + 9 * s, cy + 38 * s), 'rr': (cx + 28 * s, cy + 38 * s),
        }
        for u, v, is_d in [('r', 'l', False), ('r', 'ri', False), ('l', 'll', False), ('l', 'lr', False), ('ri', 'rl', False), ('ri', 'rr', dashed_branch)]:
            self.line(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], stroke='#475569', sw=1.35 * max(0.8, s), dash='3,2.5' if is_d else '')
        col_map = {'r': c[0], 'l': c[1], 'ri': c[2], 'll': c[3], 'lr': c[4], 'rl': c[5], 'rr': '#E2E8F0'}
        for nid, (nx, ny) in nodes.items():
            self.circle(nx, ny, 5.4 * s, fill=col_map[nid], stroke='#334155', sw=1.2)

    def draw_he_tissue(self, x, y, w, h):
        self.rect(x, y, w, h, rx=10, fill='#FDF8FF', stroke='#D8B4FE', sw=1.2)
        cx, cy = x + w * 0.50, y + h * 0.52
        self.path(
            f'M {cx-54:.1f},{cy+18:.1f} C {cx-62:.1f},{cy-14:.1f} {cx-38:.1f},{cy-44:.1f} {cx-4:.1f},{cy-44:.1f} '
            f'C {cx+28:.1f},{cy-46:.1f} {cx+60:.1f},{cy-28:.1f} {cx+54:.1f},{cy+2:.1f} '
            f'C {cx+48:.1f},{cy+30:.1f} {cx+24:.1f},{cy+44:.1f} {cx-12:.1f},{cy+42:.1f} '
            f'C {cx-38:.1f},{cy+40:.1f} {cx-48:.1f},{cy+34:.1f} {cx-54:.1f},{cy+18:.1f} Z',
            fill='#E9C6F7', stroke='#9333EA', sw=1.3, opacity=0.92
        )
        self.path(
            f'M {cx-34:.1f},{cy+10:.1f} C {cx-38:.1f},{cy-12:.1f} {cx-18:.1f},{cy-28:.1f} {cx+6:.1f},{cy-26:.1f} '
            f'C {cx+30:.1f},{cy-24:.1f} {cx+38:.1f},{cy-6:.1f} {cx+32:.1f},{cy+14:.1f} '
            f'C {cx+24:.1f},{cy+28:.1f} {cx-12:.1f},{cy+30:.1f} {cx-34:.1f},{cy+10:.1f} Z',
            fill='#C084FC', stroke='#7E22CE', sw=1.1, opacity=0.85
        )
        for dx, dy, col, rad in [
            (-42, 4, '#F5D0FE', 2.4), (-28, -20, '#F5D0FE', 2.6), (18, -32, '#F5D0FE', 2.2),
            (38, -8, '#E9D5FF', 2.5), (26, 22, '#F5D0FE', 2.3), (-22, -6, '#581C87', 1.6),
            (-6, -16, '#581C87', 1.7), (10, -8, '#581C87', 1.6), (14, 6, '#581C87', 1.6),
        ]:
            self.circle(cx + dx, cy + dy, rad, fill=col, stroke='none', sw=0, opacity=0.85)

    def render_svg(self) -> str:
        font_css = []
        for fam, wt, st, fpath in [
            ('Arimo', '400', 'normal', FONT_DIR / 'Arimo-Regular.ttf'),
            ('Arimo', '700', 'normal', FONT_DIR / 'Arimo-Bold.ttf'),
            ('DejaVu Sans', '400', 'normal', FONT_DIR / 'DejaVuSans-Regular.ttf'),
            ('DejaVu Sans', '700', 'normal', FONT_DIR / 'DejaVuSans-Bold.ttf'),
        ]:
            if fpath.is_file():
                b64 = base64.b64encode(fpath.read_bytes()).decode('ascii')
                font_css.append(
                    f"@font-face {{ font-family: '{fam}'; font-weight: {wt}; font-style: {st}; "
                    f"src: url('data:font/ttf;base64,{b64}') format('truetype'); }}"
                )
        m_defs = [
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" '
            f'markerHeight="6.5" orient="auto-start-reverse"><path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{col}"/></marker>'
            for mid, col in [('arr-dark', '#334155'), ('arr-purple', '#7E3AF2'), ('arr-green', '#16A34A'),
                             ('arr-blue', '#2563EB'), ('arr-red', '#DC2626'), ('arr-amber', '#D97706')]
        ]
        grad_defs = """
        <linearGradient id="titleGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#DDD0FA"/><stop offset="50%" stop-color="#E8DDFF"/><stop offset="100%" stop-color="#D4C4FA"/>
        </linearGradient>
        <linearGradient id="alrGrad" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#FFF4DD"/><stop offset="100%" stop-color="#FCE7C2"/>
        </linearGradient>
        <linearGradient id="attnGrad" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#F3EAFF"/><stop offset="100%" stop-color="#E7D8FC"/>
        </linearGradient>
        <linearGradient id="fisherGrad" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#E4F2FF"/><stop offset="100%" stop-color="#CFE7FE"/>
        </linearGradient>
        <linearGradient id="bellGrad" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#C4B5FD" stop-opacity="0.72"/><stop offset="100%" stop-color="#DDD6FE" stop-opacity="0.15"/>
        </linearGradient>
        """
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
            f'<defs><style>{" ".join(font_css)}</style>{"".join(m_defs)}{grad_defs}</defs>\n'
            f'<rect width="{self.w}" height="{self.h}" fill="#FFFFFF"/>\n'
            + '\n'.join(self.body) + '\n</svg>\n'
        )


def build_top_architecture_svg(b80_mae: float, cal90: float, cal95: float, cscc_auroc: float, npu_18k_s: float, npu_18k_mb: float) -> str:
    s = SvgBuilder(1480, 868)

    # Top title banner
    s.pill(
        180, 12, 1120, 38,
        'SCULPT: Spatial Clonal Unmixing via Likelihood- and Phylogeny-Guided Territories',
        fill='url(#titleGrad)', stroke='#7C3AED', text_fill='#1E1B4B', size=16.8, weight='700', rx=16
    )

    # Panel sub-letter badges (a, b, c) matching Nature Computational Science multi-panel grammar
    s.text(20, 38, 'a', size=21, weight='700', fill='#0F172A', anchor='start')
    s.text(606, 88, 'b', size=21, weight='700', fill='#0F172A', anchor='start')
    s.text(20, 742, 'c', size=21, weight='700', fill='#0F172A', anchor='start')

    # Main dashed SCULPT outer container
    s.rect(206, 72, 1254, 622, rx=18, fill='#FCFCFE', stroke='#64748B', sw=1.4, dash='6,4')
    s.pill(714, 57, 172, 31, 'SCULPT', fill='#E6D7FB', stroke='#7C3AED', text_fill='#2E1065', size=16.5, weight='700', rx=14)

    # Far-left inputs
    s.rect(18, 108, 162, 246, rx=14, fill='#F8FAFC', stroke='#475569', sw=1.5)
    s.text(99, 134, 'Spatial Genomics', size=13.5, weight='700')
    s.text(99, 152, '(Visium / ST /', size=13.2, weight='700')
    s.text(99, 170, 'Slide-seq)', size=13.2, weight='700')
    s.text(99, 188, 'Tissue Section', size=13.2, weight='700')
    s.draw_he_tissue(30, 200, 138, 114)
    s.text(99, 332, 'Up to 18,288 spots', size=11.0, weight='600', fill='#475569')
    s.text(99, 346, 'Visium · ST · Slide-seq', size=10.2, weight='400', fill='#64748B')

    s.rect(18, 434, 162, 164, rx=14, fill='#F8FAFC', stroke='#475569', sw=1.5)
    s.text(99, 460, 'Bulk DNA', size=13.5, weight='700')
    s.text(99, 478, '(Genotypes Q)', size=13.0, weight='700')
    gx0, gy0, cw, ch = 35, 492, 21, 14
    g_pat = [[0, 0, 0, 0, 0, 0], [2, 2, 1, 0, 0, 0], [2, 2, 0, 2, 1, 0], [2, 2, 0, 0, 2, 2]]
    g_cols = ['#EFF6FF', '#93C5FD', '#2563EB']
    for r in range(4):
        for c in range(6):
            s.rect(gx0 + c * cw, gy0 + r * ch, cw - 1, ch - 1, rx=1.5, fill=g_cols[g_pat[r][c]], stroke='#60A5FA', sw=0.6)
    s.text(99, 567, 'Prior ω⁰, freq F⁰', size=11, weight='600', fill='#334155')
    s.text(99, 584, 'Variable C ∈ {3..7}', size=10.8, weight='600', fill='#1D4ED8')

    s.path('M 180,230 L 194,230 L 194,162 L 222,162', stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.path('M 194,230 L 194,306 L 222,306', stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.path('M 194,306 L 194,424 L 222,424', stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.path('M 180,516 L 194,516 L 194,548 L 222,548', stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.path('M 194,516 L 194,442 L 222,442', stroke='#334155', sw=1.6, marker_end='arr-dark')

    # 4 Modality Cards
    s.rect(225, 102, 214, 120, rx=12, fill='#FFFFFF', stroke='#64748B', sw=1.2, dash='4,3')
    s.text(332, 122, 'Spatial Coordinates', size=12.5, weight='700')
    s.text(332, 138, '(Sparse cKDTree W⁽⁰⁾, k=24)', size=10.6, weight='400', fill='#475569')
    s.line(245, 206, 245, 154, stroke='#334155', sw=1.2, marker_end='arr-dark')
    s.line(245, 206, 304, 206, stroke='#334155', sw=1.2, marker_end='arr-dark')
    s.text(237, 158, 'y', size=10.5, italic=True, fill='#334155')
    s.text(308, 210, 'x', size=10.5, italic=True, fill='#334155')
    for px, py in [(254, 194), (262, 178), (270, 188), (278, 166), (288, 174), (266, 164), (284, 192), (294, 184), (256, 170), (275, 197)]:
        s.circle(px, py, 2.3, fill='#7C3AED', stroke='none', sw=0)
    gn = [(338, 168), (364, 156), (392, 164), (412, 184), (384, 204), (350, 198), (370, 182)]
    for u, v in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (1, 6), (2, 6), (4, 6), (5, 6)]:
        s.line(gn[u][0], gn[u][1], gn[v][0], gn[v][1], stroke='#475569', sw=1.1)
    for gx, gy in gn:
        s.circle(gx, gy, 5.2, fill='#E9D5FF', stroke='#6B21A8', sw=1.2)

    s.rect(225, 240, 214, 120, rx=12, fill='#FFFFFF', stroke='#64748B', sw=1.2, dash='4,3')
    s.text(332, 260, 'Optional ST Expression X', size=12.5, weight='700')
    s.text(332, 276, '(Arbitrary P genes or X = ∅; 15% drop)', size=10.1, weight='400', fill='#B45309')
    ex0, ey0 = 256, 286
    exp_vals = [[2, 1, 3, 1, 0, 2, 1, 2], [1, 3, 2, 0, 2, 1, 3, 1], [3, 2, 1, 2, 3, 0, 1, 2], [0, 1, 2, 3, 1, 2, 2, 0]]
    exp_cols = ['#FFF7ED', '#FED7AA', '#FDBA74', '#FB923C']
    for r in range(4):
        for c in range(8):
            s.rect(ex0 + c * 18.5, ey0 + r * 13, 17.5, 12, rx=1, fill=exp_cols[exp_vals[r][c]], stroke='#FDBA74', sw=0.5)
    s.text(242, 312, 'Genes', size=9.8, weight='600', fill='#475569', rotate=-90)
    s.text(332, 352, 'Sign-canonical HVG SVD (D = 32)', size=9.9, weight='600', fill='#475569')

    s.rect(225, 376, 214, 92, rx=12, fill='#FFFFFF', stroke='#64748B', sw=1.2, dash='4,3')
    s.text(332, 395, 'Sparse ST Allele Counts (A, T)', size=12.2, weight='700')
    s.text(332, 410, '(~0.02–1.2 reads / SNV / spot)', size=10.3, weight='400', fill='#475569')
    for ri, (w1, w2) in enumerate([(82, 46), (56, 72), (96, 36)]):
        ry = 419 + ri * 14
        s.rect(244, ry, w1, 9, rx=3, fill='#DDD6FE', stroke='#7C3AED', sw=0.8)
        s.rect(244 + w1 + 5, ry, w2, 9, rx=3, fill='#C4B5FD', stroke='#7C3AED', sw=0.8)
        s.text(244 + w1 + w2 + 22, ry + 8, '…', size=12, weight='700', fill='#64748B')

    s.rect(225, 482, 214, 124, rx=12, fill='#FFFFFF', stroke='#64748B', sw=1.2, dash='4,3')
    s.text(332, 502, 'Candidate Clonal Trees', size=12.5, weight='700')
    s.text(332, 518, 'T = {T₁, T₂, …, Tₗ}  (prior ω⁰)', size=11.0, weight='400', fill='#475569')
    s.draw_mini_tree(280, 536, scale=1.02)
    s.draw_mini_tree(384, 536, scale=1.02, dashed_branch=True)

    # Encoders & Tensor Stacks
    s.line(439, 178, 465, 178, stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.draw_encoder_stack(468, 155, '4-Head', 'GAT', bar_fill='#F5F3FF', stroke='#5B21B6')
    s.line(511, 178, 528, 178, stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.draw_tensor_stack(532, 148, '#DDD6FE', '#E9D5FF', '#F3E8FF', 'H', sub_txt='S', sup_txt='(t)')

    s.line(439, 300, 465, 300, stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.draw_encoder_stack(468, 277, 'HVG SVD', 'Encoder', bar_fill='#FFFBEB', stroke='#B45309')
    s.line(511, 300, 528, 300, stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.draw_tensor_stack(532, 270, '#FED7AA', '#FDE68A', '#FEF3C7', 'H', sub_txt='E')

    s.path('M 439,424 L 453,424 L 453,480 L 465,480', stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.path('M 439,540 L 453,540 L 453,480', stroke='#334155', sw=1.5)
    s.draw_encoder_stack(468, 457, 'TreeSet', 'Encoder', bar_fill='#ECFDF5', stroke='#15803D')
    s.line(511, 480, 528, 480, stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.draw_tensor_stack(532, 450, '#BBF7D0', '#D1FAE5', '#ECFDF5', 'H', sub_txt='T', sup_txt='(t)')

    # Center Core: Fisher + Likelihood/ELBO-Grad + Variational ALR
    s.rect(616, 102, 186, 128, rx=14, fill='url(#fisherGrad)', stroke='#3B82F6', sw=1.6)
    s.text(709, 124, 'Fisher Identifiability', size=13.2, weight='700', fill='#0F172A')
    s.text(709, 141, 'Engine', size=13.2, weight='700', fill='#0F172A')
    s.rect(632, 150, 154, 44, rx=6, fill='#FFFFFF', stroke='#93C5FD', sw=0.9)
    for bi, bh in enumerate([16, 28, 12, 24, 32, 14]):
        s.rect(644 + bi * 22, 190 - bh, 13, bh, rx=2, fill='#A78BFA' if bi % 2 == 0 else '#7C3AED', stroke='none', sw=0)
    s.text(709, 209, 'Iₛ(π),  rₛ = tr/(1+tr)', size=11.0, weight='700', fill='#1E3A8A')
    s.text(709, 224, 'P(weak) & allele score b(s,c)', size=10.3, weight='400', fill='#1E40AF')

    s.rect(616, 256, 186, 156, rx=14, fill='url(#attnGrad)', stroke='#8B5CF6', sw=1.6)
    s.text(709, 278, 'Likelihood &amp; ELBO-Grad', size=12.6, weight='700', fill='#2E1065', raw=True)
    s.text(709, 294, 'Fisher-Gated Guidance', size=12.4, weight='700', fill='#2E1065')
    ax0, ay0 = 651, 304
    amat = [[2, 1, 0, 1], [1, 3, 1, 0], [0, 1, 2, 1], [1, 0, 1, 3]]
    acols = ['#F5F3FF', '#DDD6FE', '#A78BFA', '#7C3AED']
    for r in range(4):
        for c in range(4):
            s.rect(ax0 + c * 29, ay0 + r * 19, 28, 18, rx=1.5, fill=acols[amat[r][c]], stroke='#8B5CF6', sw=0.6)
    s.text(709, 399, 'CRN sign·log1p|∇μ ELBO|', size=10.6, weight='600', fill='#4C1D95')

    s.path('M 562,176 L 578,176 L 578,310 L 613,310', stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.path('M 562,300 L 574,300 L 574,334 L 613,334', stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.path('M 562,478 L 578,478 L 578,358 L 613,358', stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.line(709, 230, 709, 253, stroke='#3B82F6', sw=1.8, marker_end='arr-blue')

    s.line(802, 334, 819, 334, stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.text(846, 286, 'Spot', size=11.5, weight='700')
    s.text(846, 300, 'State', size=11.5, weight='700')
    s.text(846, 315, 'Z⁽ᵗ⁾', size=12.5, weight='700', italic=True)
    zx0, zy0 = 822, 323
    zcols = ['#F3E8FF', '#FED7AA', '#DBEAFE', '#E0E7FF', '#FEF3C7', '#D1FAE5', '#FCE7F3', '#DDD6FE', '#BAE6FD']
    for r in range(3):
        for c in range(3):
            s.rect(zx0 + c * 16, zy0 + r * 16, 15, 15, rx=1.5, fill=zcols[r * 3 + c], stroke='#475569', sw=0.8)
    s.line(870, 334, 888, 334, stroke='#334155', sw=1.6, marker_end='arr-dark')

    s.rect(892, 200, 200, 224, rx=15, fill='url(#alrGrad)', stroke='#D97706', sw=1.7)
    s.text(992, 224, 'Variational ALR', size=14.0, weight='700', fill='#451A03')
    s.text(992, 242, 'Clone Unmixing', size=14.0, weight='700', fill='#451A03')
    s.rect(904, 252, 176, 28, rx=7, fill='#FFFFFF', stroke='#F59E0B', sw=1.0)
    s.text(992, 270, 'qᵩ(Π | Z⁽ᵗ⁾, A, T, Q, ω⁽ᵗ⁾)', size=11.2, weight='600', fill='#78350F', italic=True)

    pcx, pcy, pr = 942, 324, 27
    for a0, a1, col in [(0, 125, '#DDD6FE'), (125, 225, '#BBF7D0'), (225, 305, '#FDE68A'), (305, 360, '#FBCFE8')]:
        r0, r1 = math.radians(a0 - 90), math.radians(a1 - 90)
        x0, y0 = pcx + pr * math.cos(r0), pcy + pr * math.sin(r0)
        x1, y1 = pcx + pr * math.cos(r1), pcy + pr * math.sin(r1)
        s.path(f'M {pcx},{pcy} L {x0:.1f},{y0:.1f} A {pr},{pr} 0 {1 if (a1-a0)>180 else 0},1 {x1:.1f},{y1:.1f} Z',
               fill=col, stroke='#475569', sw=1.0)

    s.rect(984, 294, 94, 58, rx=6, fill='#FFFFFF', stroke='#FDBA74', sw=0.9)
    s.line(990, 344, 1072, 344, stroke='#64748B', sw=1.0)
    s.line(992, 344, 992, 302, stroke='#64748B', sw=1.0)
    s.path('M 994,344 C 1012,342 1020,304 1034,304 C 1048,304 1054,342 1070,344 Z', fill='url(#bellGrad)', stroke='#7C3AED', sw=1.6)
    s.line(1034, 304, 1034, 344, stroke='#7C3AED', sw=1.1, dash='2.5,2')
    s.text(992, 376, 'Spot Clone Composition', size=12.0, weight='700', fill='#1E293B')
    s.text(992, 394, 'Π⁽ᵗ⁾ ∈ Δᶜ⁻¹  (N × C)', size=11.8, weight='700', fill='#78350F')
    s.text(992, 412, '(with ALR uncertainty σ⁽ᵗ⁾)', size=10.6, weight='400', fill='#78350F', italic=True)

    # Right 4 objectives
    s.path('M 1092,312 L 1112,312 L 1112,140 L 1134,140', stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.path('M 1112,240 L 1134,240', stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.path('M 1112,312 L 1112,340 L 1134,340', stroke='#334155', sw=1.6, marker_end='arr-dark')
    s.path('M 1112,340 L 1112,442 L 1134,442', stroke='#334155', sw=1.6, marker_end='arr-dark')

    s.rect(1138, 96, 304, 86, rx=13, fill='#F8F3FF', stroke='#8B5CF6', sw=1.2, dash='4,3')
    s.text(1152, 117, 'Genetic Likelihood (Beta-Bin)', size=12.3, weight='700', fill='#2E1065', anchor='start')
    s.text(1162, 144, 'm₁', size=11.5, weight='700', italic=True)
    s.pill(1178, 128, 34, 21, 'A', fill='#DDD6FE', stroke='#7C3AED', text_fill='#2E1065', size=11.5)
    s.text(1222, 144, '/', size=13, weight='700', fill='#475569')
    s.pill(1232, 128, 34, 21, 'G', fill='#FDE68A', stroke='#D97706', text_fill='#78350F', size=11.5)
    s.text(1162, 170, 'm₂', size=11.5, weight='700', italic=True)
    s.pill(1178, 154, 34, 21, 'C', fill='#BAE6FD', stroke='#0284C7', text_fill='#0C4A6E', size=11.5)
    s.text(1222, 170, '/', size=13, weight='700', fill='#475569')
    s.pill(1232, 154, 34, 21, 'T', fill='#FED7AA', stroke='#EA580C', text_fill='#7C2D12', size=11.5)
    s.pill_sub(1344, 126, 84, 34, 'L', 'gen', fill='#EDE9FE', stroke='#7C3AED', text_fill='#2E1065', size=14.0, sub_size=9.6, rx=10)

    s.rect(1138, 196, 304, 86, rx=13, fill='#F0FDF4', stroke='#16A34A', sw=1.2, dash='4,3')
    s.text(1152, 217, 'Monotone Deep Supervision', size=12.3, weight='700', fill='#14532D', anchor='start')
    s.rect(1154, 226, 174, 46, rx=6, fill='#FFFFFF', stroke='#86EFAC', sw=0.9)
    s.line(1164, 264, 1318, 264, stroke='#64748B', sw=1.0)
    s.line(1164, 264, 1164, 232, stroke='#64748B', sw=1.0)
    s.path('M 1170,238 L 1200,247 L 1234,254 L 1268,258 L 1310,261', stroke='#16A34A', sw=2.1)
    for mx, my in [(1170, 238), (1200, 247), (1234, 254), (1268, 258), (1310, 261)]:
        s.circle(mx, my, 2.9, fill='#16A34A', stroke='#FFFFFF', sw=0.8)
    s.text(1264, 240, 'MAE⁽ᵗ⁺¹⁾ ≤ MAE⁽ᵗ⁾', size=9.6, weight='700', fill='#15803D')
    s.pill_sub(1344, 226, 84, 34, 'L', 'mono', fill='#DCFCE7', stroke='#16A34A', text_fill='#14532D', size=13.5, sub_size=9.4, rx=10)

    s.rect(1138, 296, 304, 88, rx=13, fill='#EFF6FF', stroke='#2563EB', sw=1.2, dash='4,3')
    s.text(1152, 317, 'Adaptive Spatial Regularization', size=12.1, weight='700', fill='#1E3A8A', anchor='start')
    s.circle(1182, 352, 6, fill='#93C5FD', stroke='#1D4ED8', sw=1.1)
    s.circle(1158, 338, 5, fill='#FDE68A', stroke='#B45309', sw=1.0)
    s.circle(1160, 368, 5, fill='#93C5FD', stroke='#1D4ED8', sw=1.0)
    s.circle(1204, 336, 5, fill='#93C5FD', stroke='#1D4ED8', sw=1.0)
    s.circle(1206, 366, 5, fill='#FDE68A', stroke='#B45309', sw=1.0)
    s.line(1182, 352, 1164, 364, stroke='#2563EB', sw=1.6)
    s.line(1182, 352, 1200, 340, stroke='#2563EB', sw=1.6)
    s.path('M 1220,328 Q 1212,352 1226,374', stroke='#DC2626', sw=1.5, dash='3.5,2.5')
    s.line(1236, 338, 1256, 338, stroke='#2563EB', sw=1.8, marker_end='arr-blue')
    s.text(1262, 341, 'Pull (same)', size=10.2, weight='600', fill='#1D4ED8', anchor='start')
    s.line(1236, 362, 1256, 362, stroke='#DC2626', sw=1.6, dash='3,2', marker_end='arr-red')
    s.text(1262, 365, 'Cut border', size=10.2, weight='600', fill='#B91C1C', anchor='start')
    s.pill_sub(1344, 326, 84, 34, 'L', 'spatial', fill='#DBEAFE', stroke='#2563EB', text_fill='#1E3A8A', size=13.0, sub_size=9.0, rx=10)

    s.rect(1138, 398, 304, 92, rx=13, fill='#FFF7ED', stroke='#EA580C', sw=1.2, dash='4,3')
    s.text(1152, 419, 'Evolutionary Tree Objective', size=12.3, weight='700', fill='#7C2D12', anchor='start')
    s.draw_mini_tree(1184, 434, scale=0.78)
    s.line(1214, 456, 1244, 456, stroke='#334155', sw=1.8, marker_end='arr-dark')
    s.draw_mini_tree(1284, 434, scale=0.78, dashed_branch=True)
    s.text(1184, 484, 'Prior ω⁰', size=10.2, weight='600', fill='#475569')
    s.text(1284, 484, 'Posterior ω⁽ᵗ⁾', size=10.2, weight='700', fill='#15803D')
    s.pill_sub(1344, 428, 84, 34, 'L', 'tree', fill='#FFEDD5', stroke='#EA580C', text_fill='#7C2D12', size=13.5, sub_size=9.4, rx=10)

    # Bottom-Center Feedback Controller
    s.rect(608, 488, 656, 152, rx=16, fill='#F6F0FF', stroke='#7C3AED', sw=1.8)
    s.text(936, 510, 'Adaptive Closed-Loop Feedback Controller  (Unrolled Rounds t = 1, …, T ≤ 24)', size=13.4, weight='700', fill='#2E1065')

    s.rect(624, 520, 306, 108, rx=12, fill='#FFFFFF', stroke='#A78BFA', sw=1.3)
    s.circle(642, 539, 10.5, fill='#7C3AED', stroke='none', sw=0)
    s.text(642, 543, '1', size=11.5, weight='700', fill='#FFFFFF')
    s.text(784, 539, 'Fisher-Guided Spatial Update', size=12.0, weight='700', fill='#4C1D95')
    s.text(784, 553, '(Adaptive Spatial Feedback)', size=10.4, italic=True, fill='#6D28D9')
    s.draw_mini_spatial_graph(654, 583, scale=0.72, highlight_cut=False)
    s.line(676, 583, 694, 583, stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.draw_mini_spatial_graph(718, 583, scale=0.72, highlight_cut=True)
    s.text(654, 617, 'W⁽ᵗ⁾', size=10.8, weight='700', italic=True, fill='#4C1D95')
    s.text(718, 617, 'W⁽ᵗ⁺¹⁾', size=10.8, weight='700', italic=True, fill='#7C3AED')
    s.text(754, 574, '• Fisher boundary (−1.5·b)', size=10.2, anchor='start', fill='#1E293B')
    s.text(754, 591, '• Complementarity (+0.5)', size=10.2, anchor='start', fill='#1E293B')
    s.text(754, 608, '• Rotation-inv. expr cos', size=10.2, anchor='start', fill='#1E293B')

    s.rect(942, 520, 306, 108, rx=12, fill='#FFFFFF', stroke='#4ADE80', sw=1.3)
    s.circle(960, 539, 10.5, fill='#16A34A', stroke='none', sw=0)
    s.text(960, 543, '2', size=11.5, weight='700', fill='#FFFFFF')
    s.text(1100, 539, 'Evolutionary Posterior Update', size=12.0, weight='700', fill='#14532D')
    s.text(1100, 553, '(Adaptive Tree Feedback)', size=10.4, italic=True, fill='#15803D')
    s.draw_mini_tree(974, 566, scale=0.66)
    s.line(997, 584, 1015, 584, stroke='#334155', sw=1.5, marker_end='arr-dark')
    s.draw_mini_tree(1042, 566, scale=0.66, dashed_branch=True)
    s.text(974, 617, 'ω⁽ᵗ⁾', size=10.8, weight='700', italic=True, fill='#14532D')
    s.text(1042, 617, 'ω⁽ᵗ⁺¹⁾', size=10.8, weight='700', italic=True, fill='#16A34A')
    s.text(1078, 574, '• Fixed-CRN spatial ELBO', size=10.2, anchor='start', fill='#1E293B')
    s.text(1078, 591, '• Prior ω⁰ + softmax(E)', size=10.2, anchor='start', fill='#1E293B')
    s.text(1078, 608, '• Equiv-class sharing', size=10.2, anchor='start', fill='#1E293B')

    s.rect(624, 650, 624, 30, rx=14, fill='#F8FAFC', stroke='#64748B', sw=1.2)
    s.circle(644, 665, 9.0, fill='#EDE9FE', stroke='#7C3AED', sw=1.1)
    s.text(644, 669, '↻', size=12.5, weight='700', fill='#5B21B6')
    s.text(944, 669, 'Joint equilibrium stop:  Δπ < .005,  ΔW < .02,  Δω < .02   (median 15 rounds)', size=11.3, weight='700', fill='#1E293B')

    s.path('M 992,424 L 992,456 L 916,456 L 916,485', stroke='#7C3AED', sw=2.4, marker_end='arr-purple')
    s.pill(926, 443, 52, 24, 'Π⁽ᵗ⁾', fill='#EDE9FE', stroke='#7C3AED', text_fill='#4C1D95', size=12.5, rx=8)
    s.path('M 1310,490 L 1310,568 L 1267,568', stroke='#16A34A', sw=2.4, marker_end='arr-green')
    s.path('M 608,582 L 490,582 L 490,504', stroke='#16A34A', sw=2.4, marker_end='arr-green')
    s.pill(516, 568, 66, 24, 'ω⁽ᵗ⁺¹⁾', fill='#DCFCE7', stroke='#16A34A', text_fill='#14532D', size=12.2, rx=8)
    s.path('M 608,544 L 596,544 L 596,92 L 408,92 L 408,100', stroke='#7C3AED', sw=2.2, marker_end='arr-purple')
    s.pill(464, 80, 66, 23, 'W⁽ᵗ⁺¹⁾', fill='#EDE9FE', stroke='#7C3AED', text_fill='#4C1D95', size=12.0, rx=8)

    # Bottom 4 Validated Outputs (Card 4 = Whole-Slide Linear O(TNkC) Scalability!)
    s.line(833, 694, 833, 718, stroke='#7C3AED', sw=2.8, marker_end='arr-purple')
    s.rect(42, 722, 1404, 134, rx=16, fill='#FFFFFF', stroke='#64748B', sw=1.3, dash='6,4')

    # Card 1: Spatial Clone Map
    s.rect(56, 732, 326, 114, rx=12, fill='#F6EEFF', stroke='#C4B5FD', sw=1.3)
    s.text(219, 752, 'Spatial Clone Territories  Π', size=13.2, weight='700', fill='#2E1065')
    s.draw_spot_clone_map(130, 800)
    for li, (lcol, llbl) in enumerate([('#A855F7', 'Clone 1'), ('#4ADE80', 'Clone 2'), ('#FB923C', 'Clone 3'), ('#60A5FA', 'Normal')]):
        ly = 773 + li * 16
        s.circle(204, ly - 3, 4.3, fill=lcol, stroke='#334155', sw=0.75)
        s.text(213, ly, llbl, size=10.4, weight='600', anchor='start', fill='#1E293B')
    s.text(322, 784, f'B80 MAE {b80_mae:.4f}', size=10.5, weight='700', fill='#6D28D9')
    s.text(322, 800, '#1 all 10 metrics', size=10.1, weight='600', fill='#475569')
    s.text(322, 816, 'Zero-shot & ASE', size=9.9, weight='400', fill='#64748B')

    # Card 2: Boundaries & Conformal U1
    s.rect(396, 732, 334, 114, rx=12, fill='#EEFAF2', stroke='#86EFAC', sw=1.3)
    s.text(563, 752, 'Sharp Borders & Conformal U1', size=13.2, weight='700', fill='#14532D')
    bx0, by0 = 414, 766
    bgrid = [[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1], [2, 2, 2, 1, 1, 1], [2, 2, 2, 2, 1, 1]]
    bcols = ['#C4B5FD', '#FDBA74', '#86EFAC']
    for r in range(5):
        for c in range(6):
            s.rect(bx0 + c * 15, by0 + r * 13, 14, 12, rx=1, fill=bcols[bgrid[r][c]], stroke='#FFFFFF', sw=0.5)
    s.rect(516, 766, 202, 66, rx=8, fill='#FFFFFF', stroke='#86EFAC', sw=0.9)
    s.text(617, 782, 'Finite-sample coverage (B80)', size=10.2, weight='700', fill='#14532D')
    s.rect(526, 791, 96, 13, rx=3, fill='#60A5FA', stroke='#1D4ED8', sw=0.7)
    s.text(628, 801, f'{cal90:.1f}% (90%)', size=9.9, weight='700', anchor='start', fill='#1E3A8A')
    s.rect(526, 810, 102, 13, rx=3, fill='#4ADE80', stroke='#15803D', sw=0.7)
    s.text(634, 820, f'{cal95:.1f}% (95%)', size=9.9, weight='700', anchor='start', fill='#14532D')

    # Card 3: Tree Posterior & Phenotypes
    s.rect(744, 732, 336, 114, rx=12, fill='#EAF4FF', stroke='#93C5FD', sw=1.3)
    s.text(912, 752, 'Phylogeny & Clonal Programs', size=13.2, weight='700', fill='#1E3A8A')
    s.draw_mini_tree(804, 772, scale=1.15)
    s.rect(864, 764, 204, 70, rx=8, fill='#FFFFFF', stroke='#93C5FD', sw=0.9)
    s.text(874, 782, 'cSCC ω(Bifurc.) = 0.997', size=10.7, weight='700', anchor='start', fill='#1D4ED8')
    s.text(874, 800, f'54,819 LOH AUROC = {cscc_auroc:.3f}', size=10.5, weight='700', anchor='start', fill='#0F172A')
    s.text(874, 818, "NNLS clone expr: N'HB = Y", size=10.2, weight='400', anchor='start', fill='#475569')

    # Card 4: Linear O(TNkC) Scalability & Zero-Shot 18k Slide-seq Generalization!
    s.rect(1094, 732, 338, 114, rx=12, fill='#FFF4F6', stroke='#F4A8B8', sw=1.3)
    s.text(1263, 752, 'Linear O(TNkC) Whole-Slide Scale', size=13.1, weight='700', fill='#881337')
    # Mini log-log runtime chart on left of Card 4
    s.rect(1110, 764, 116, 70, rx=7, fill='#FFFFFF', stroke='#F9A8D4', sw=0.9)
    s.line(1122, 824, 1218, 824, stroke='#64748B', sw=1.0)
    s.line(1122, 824, 1122, 772, stroke='#64748B', sw=1.0)
    # MCMC steep dashed line vs SCULPT flat linear line
    s.path('M 1126,812 L 1152,798 L 1180,784 L 1212,772', stroke='#64748B', sw=1.5, dash='3,2.5')
    s.path('M 1126,820 L 1154,818 L 1184,814 L 1214,807', stroke='#C85A6C', sw=2.3)
    for sx_p, sy_p in [(1126, 820), (1154, 818), (1184, 814), (1214, 807)]:
        s.circle(sx_p, sy_p, 2.7, fill='#C85A6C', stroke='#FFFFFF', sw=0.7)
    s.text(1170, 780, '30k MCMC', size=8.6, weight='600', fill='#64748B')
    s.text(1182, 802, 'SCULPT', size=9.2, weight='700', fill='#9F1239')
    # KPI badges on right of Card 4
    s.rect(1236, 764, 184, 32, rx=7, fill='#FFFFFF', stroke='#F4A8B8', sw=0.9)
    s.text(1246, 778, f'18,288 beads in {npu_18k_s:.1f} s', size=10.4, weight='700', anchor='start', fill='#9F1239')
    s.text(1246, 791, f'Peak {npu_18k_mb/1024:.2f} GB (Slide-seq)', size=9.5, anchor='start', fill='#475569')
    s.rect(1236, 802, 184, 32, rx=7, fill='#FFFFFF', stroke='#93C5FD', sw=0.9)
    s.text(1246, 816, '45× zero-shot scale-up', size=10.3, weight='700', anchor='start', fill='#1E3A8A')
    s.text(1246, 829, 'Trained on N ≤ 400 only', size=9.5, anchor='start', fill='#475569')

    return s.render_svg()


def main() -> None:
    master = json.loads(V47_JSON.read_text())
    e1 = json.loads((NCS_DIR / 'e1_scaling/e1_scaling_summary.json').read_text())
    e3 = json.loads((NCS_DIR / 'e3_introspection/e3_introspection_summary.json').read_text())
    wb17 = np.load(NCS_DIR / 'e3_introspection/whitebox_patient_910017.npz')

    b80_mae = master['b80']['by']['matched|v47_conv']['clone_mae']['mean']
    cal = master['calibration_and_mrd']['conformal']
    cal90 = sum(cal[f'v47_seed{s}']['alpha_0.1']['C1_cov'] for s in (42, 43, 44)) / 3.0 * 100.0
    cal95 = sum(cal[f'v47_seed{s}']['alpha_0.05']['C1_cov'] for s in (42, 43, 44)) / 3.0 * 100.0
    cscc_auroc = master['bt_and_real']['real_summary']['cscc']['EvoLoop_v47_Refined_ASE']['loh_tumor_auroc']
    r18k = e1['grid'][-1]
    npu_18k_s = r18k['sculpt_npu_s_mean']
    npu_18k_mb = r18k['sculpt_npu_peak_mb']

    # 1. Render pure SVG + high-DPI PNG of top architecture (a–c)
    svg_dir = W_DIR / 'paper_figures/vivid_fig0_bio_pastel'
    svg_dir.mkdir(parents=True, exist_ok=True)
    svg_txt = build_top_architecture_svg(b80_mae, cal90, cal95, cscc_auroc, npu_18k_s, npu_18k_mb)
    svg_p = svg_dir / 'sculpt_arch_top.svg'
    png_top_p = svg_dir / 'sculpt_arch_top.png'
    svg_p.write_text(svg_txt, encoding='utf-8')
    cairosvg.svg2png(url=str(svg_p), write_to=str(png_top_p), scale=2.6)

    # Also save solid-fill standalone SVG for PPTX
    solid_svg = svg_txt
    for gid, hex_col in [
        ('url(#titleGrad)', '#E2D4FC'), ('url(#alrGrad)', '#FDEED0'),
        ('url(#attnGrad)', '#EDE0FD'), ('url(#fisherGrad)', '#D9ECFE'), ('url(#bellGrad)', '#D5C7FA'),
    ]:
        solid_svg = solid_svg.replace(gid, hex_col)
    (svg_dir / 'sculpt_arch_solid_for_pptx.svg').write_text(solid_svg, encoding='utf-8')

    top_img = np.asarray(Image.open(png_top_p))

    # 2. Composite full NCS Fig. 1: Top Architecture (a-c) + Bottom Empirical White-Box Introspection (d-f)
    fig = plt.figure(figsize=(17.2, 14.8))
    ax_top = fig.add_axes([0.012, 0.340, 0.976, 0.652])
    ax_top.imshow(top_img, interpolation='lanczos')
    ax_top.axis('off')

    # Subtle horizontal divider separating schematic (a-c) and white-box mechanistic audit (d-f)
    fig.add_artist(plt.Line2D([0.025, 0.975], [0.330, 0.330], color='#CBD5E1', lw=0.9, ls='--'))
    fig.text(0.50, 0.335, 'White-Box Mechanistic Introspection Inside Frozen SCULPT Equilibrium Loop (Zero Retraining)',
             ha='center', va='bottom', fontsize=9.0, fontweight='bold', color='#475569',
             bbox=dict(boxstyle='round,pad=0.22', fc='#F8FAFC', ec='#CBD5E1', lw=0.7))

    # Bottom GridSpec: Panel d (2 sub-axes: spatial r_s + decile curve), Panel e (2 sub-axes: edge-cutting tissue + TVD bins), Panel f (round trajectory + cSCC inset)
    gs_bot = gridspec.GridSpec(1, 3, top=0.298, bottom=0.048, left=0.042, right=0.975, width_ratios=[1.16, 1.18, 1.08], wspace=0.24)

    # --- PANEL d: Analytical Fisher Observability r_s (Spatial Map + 64,224-Spot Decile Calibration) ---
    gs_d = gs_bot[0, 0].subgridspec(1, 2, width_ratios=[0.92, 1.18], wspace=0.28)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    co = wb17['coords']
    rel_17 = wb17['reliability']
    pi_gt = wb17['pi_true']
    gt_dom = np.argmax(pi_gt, axis=1)
    rel_cmap = LinearSegmentedColormap.from_list('fisher_rel', ['#F1F5F9', '#BAE6FD', '#38BDF8', '#2563EB', '#1E3A8A'], N=256)
    sc_r = ax_d1.scatter(co[:, 0], co[:, 1], c=rel_17, cmap=rel_cmap, vmin=0.35, vmax=1.0, s=19, edgecolors='#475569', linewidths=0.18)
    ax_d1.set_aspect('equal'); ax_d1.set_xticks([]); ax_d1.set_yticks([])
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_d1.spines[sp].set_visible(True); ax_d1.spines[sp].set_color(FRAME_EC); ax_d1.spines[sp].set_linewidth(0.7)
    ax_d1.set_title('d  Spot Fisher rₛ\n(patient_910017)', loc='left', fontsize=8.4, pad=5)
    cb_r = fig.colorbar(sc_r, ax=ax_d1, orientation='horizontal', fraction=0.055, pad=0.04)
    cb_r.set_ticks([0.4, 0.7, 1.0]); cb_r.ax.tick_params(labelsize=6.5)
    cb_r.set_label('rₛ = tr(Iₛ)/(1+tr(Iₛ))', fontsize=6.9, labelpad=2); cb_r.outline.set_edgecolor(FRAME_EC)

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    dec = e3['fisher_reliability_calibration']['deciles']
    dx = np.arange(1, 11)
    d_mae = np.array([r['mae_mean'] for r in dec])
    d_q25 = np.array([r['mae_q25'] for r in dec])
    d_q75 = np.array([r['mae_q75'] for r in dec])
    d_w90 = np.array([r['w90_mean'] for r in dec])

    ax_d2.fill_between(dx, d_q25, d_q75, color=HERO_COL, alpha=0.14, lw=0)
    l1 = ax_d2.plot(dx, d_mae, 'o-', color=HERO_COL, lw=2.0, ms=4.6, markeredgecolor='white', markeredgewidth=0.5, label='Spot MAE (↓)')
    ax_d2.set_xlabel('Fisher rₛ decile (64,224 spots)')
    ax_d2.set_ylabel('Empirical spot MAE', color=HERO_COL)
    ax_d2.tick_params(axis='y', labelcolor=HERO_COL)
    ax_d2.set_xticks([1, 3, 5, 7, 10]); ax_d2.set_ylim(0.02, 0.215)
    ax_d2.grid(alpha=0.22, color='#CBD5E1')

    ax_d2_r = ax_d2.twinx()
    ax_d2_r.spines['top'].set_visible(False)
    ax_d2_r.spines['right'].set_visible(True); ax_d2_r.spines['right'].set_color(BLUE_COL)
    l2 = ax_d2_r.plot(dx, d_w90, 's--', color=BLUE_COL, lw=1.6, ms=4.0, markeredgecolor='white', markeredgewidth=0.5, label='90% CI width (↓)')
    ax_d2_r.set_ylabel('Posterior 90% width', color=BLUE_COL, fontsize=7.6)
    ax_d2_r.tick_params(axis='y', labelcolor=BLUE_COL, labelsize=7.0)
    ax_d2_r.set_ylim(0.15, 0.54)
    rho_m = e3['fisher_reliability_calibration']['spearman_rho_rel_vs_mae']
    red_d = e3['fisher_reliability_calibration']['error_reduction_d1_to_d10_pct']
    ax_d2.set_title(f'Calibration (ρ={rho_m:.2f},\n−{red_d:.0f}% D1→D10)', loc='left', fontsize=8.3, pad=5)
    lns = l1 + l2
    ax_d2.legend(lns, [x.get_label() for x in lns], loc='upper right', fontsize=6.5, frameon=True, facecolor='white', edgecolor=FRAME_EC)

    # --- PANEL e: Boundary-Aware Spatial Edge Cutting W^(0) -> W^(T) ---
    gs_e = gs_bot[0, 1].subgridspec(1, 2, width_ratios=[1.02, 1.08], wspace=0.26)
    ax_e1 = fig.add_subplot(gs_e[0, 0])
    edges = wb17['edges']
    w0 = wb17['w0']
    wT = wb17['wT']
    ns = edges[0] != edges[1]
    du, su = edges[0, ns], edges[1, ns]
    # Keep short physical k-NN edges (top 6 nearest neighbors) for clean uncluttered edge rendering
    d_phys = np.linalg.norm(co[du] - co[su], axis=1)
    med_nn = float(np.median(cKDTree(co).query(co, k=2)[0][:, 1]))
    short_m = d_phys <= med_nn * 1.45
    du_s, su_s = du[short_m], su[short_m]
    rat_s = wT[ns][short_m] / np.maximum(w0[ns][short_m], 1e-8)

    segs = np.stack([co[du_s], co[su_s]], axis=1)
    edge_cmap = LinearSegmentedColormap.from_list('edge_cut', ['#DC2626', '#FCA5A5', '#CBD5E1', '#5EEAD4', '#0F766E'], N=256)
    # Plot amplified edges faintly underneath and suppressed cross-boundary edges crisply on top
    ord_e = np.argsort(-rat_s)
    lc = LineCollection(segs[ord_e], array=np.clip(rat_s[ord_e], 0.45, 1.55), cmap=edge_cmap,
                        linewidths=np.where(rat_s[ord_e] < 0.88, 1.25, 0.55), alpha=0.82, zorder=2)
    ax_e1.add_collection(lc)
    ax_e1.scatter(co[:, 0], co[:, 1], c=[CLONE_PALETTE[c] for c in gt_dom], s=14, edgecolors='#1E293B', linewidths=0.25, zorder=4)
    ax_e1.set_aspect('equal'); ax_e1.set_xticks([]); ax_e1.set_yticks([])
    ax_e1.set_xlim(co[:, 0].min() - med_nn * 0.8, co[:, 0].max() + med_nn * 0.8)
    ax_e1.set_ylim(co[:, 1].min() - med_nn * 0.8, co[:, 1].max() + med_nn * 0.8)
    for sp in ('top', 'right', 'left', 'bottom'):
        ax_e1.spines[sp].set_visible(True); ax_e1.spines[sp].set_color(FRAME_EC); ax_e1.spines[sp].set_linewidth(0.7)
    ax_e1.set_title('e  Graph cutting W⁽ᵀ⁾/W⁽⁰⁾\n(red = cut at clone border)', loc='left', fontsize=8.3, pad=5)
    cb_e = fig.colorbar(lc, ax=ax_e1, orientation='horizontal', fraction=0.055, pad=0.04)
    cb_e.set_ticks([0.5, 1.0, 1.5]); cb_e.set_ticklabels(['0.5× (cut)', '1.0×', '1.5× (pull)'])
    cb_e.ax.tick_params(labelsize=6.3); cb_e.outline.set_edgecolor(FRAME_EC)

    ax_e2 = fig.add_subplot(gs_e[0, 1])
    bins_d = e3['spatial_boundary_edge_cutting']['by_true_tvd_bin']
    b_keys = ['0.00_0.10', '0.10_0.25', '0.25_0.45', '0.45_1.00']
    b_lbls = ['<0.10\n(Pure)', '0.10–\n0.25', '0.25–\n0.45', '≥0.45\n(Border)']
    b_vals = [bins_d[k]['mean'] for k in b_keys]
    b_cols = ['#0F766E', '#2DD4BF', '#94A3B8', '#DC2626']
    bars_e = ax_e2.bar(range(4), b_vals, width=0.56, color=b_cols, edgecolor='#334155', lw=0.6, alpha=0.88)
    ax_e2.axhline(1.0, color='#475569', ls='--', lw=0.9, label='Static W⁽⁰⁾ (1.0×)')
    for bi_i, bv in enumerate(b_vals):
        ax_e2.text(bi_i, bv + 0.025, f'{bv:.2f}×', ha='center', va='bottom', fontsize=6.9,
                   fontweight='bold' if bi_i in (0, 3) else 'normal', color='#991B1B' if bi_i == 3 else '#0F172A')
    p_wil = e3['spatial_boundary_edge_cutting']['wilcoxon_p_greater']
    ax_e2.plot([0, 0, 3, 3], [1.36, 1.40, 1.40, 1.36], color='#334155', lw=0.85)
    ax_e2.text(1.5, 1.415, f'Wilcoxon P = {p_wil:.2e}', ha='center', va='bottom', fontsize=6.7, fontweight='bold', color='#1E293B')
    ax_e2.set_xticks(range(4)); ax_e2.set_xticklabels(b_lbls, fontsize=6.9)
    ax_e2.set_ylim(0.85, 1.50)
    ax_e2.set_xlabel('True neighbor clonal TVD')
    ax_e2.set_ylabel('Mean edge retention W⁽ᵀ⁾ / W⁽⁰⁾')
    ax_e2.set_title('Selective border suppression\nacross B80 (n = 240 runs)', loc='left', fontsize=8.3, pad=5)
    ax_e2.grid(axis='y', alpha=0.22, color='#CBD5E1')

    # --- PANEL f: 24-Round Monotone MAE Contraction & Log-Scale Residual Decay ---
    ax_f = fig.add_subplot(gs_bot[0, 2])
    rc = e3['per_round_convergence']['rounds']
    rds = np.array([r['round'] for r in rc])
    mae_r = np.array([r['mae_mean'] for r in rc])
    se_r = np.array([r['mae_se'] for r in rc])
    rpi_r = np.array([r['res_pi_mean'] for r in rc])
    rw_r = np.array([r['res_w_mean'] for r in rc])

    ax_f.fill_between(rds, mae_r - se_r, mae_r + se_r, color=HERO_COL, alpha=0.15, lw=0)
    lf1 = ax_f.plot(rds, mae_r, 'o-', color=HERO_COL, lw=2.1, ms=4.2, markeredgecolor='white', markeredgewidth=0.45, label='B80 Clone MAE (↓)')
    ax_f.axvline(16.0, color='#475569', ls=':', lw=1.1)
    ax_f.text(16.3, 0.1325, 'Median stop\n(T = 15–16)', fontsize=6.6, color='#334155', va='top')
    ax_f.set_xlabel('Unrolled closed-loop round t')
    ax_f.set_ylabel('Mean Clone MAE (n = 80)', color=HERO_COL)
    ax_f.tick_params(axis='y', labelcolor=HERO_COL)
    ax_f.set_xlim(0.5, 24.5); ax_f.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax_f.set_ylim(0.112, 0.138)
    ax_f.grid(alpha=0.22, color='#CBD5E1')

    ax_fr = ax_f.twinx()
    ax_fr.spines['top'].set_visible(False)
    ax_fr.spines['right'].set_visible(True); ax_fr.spines['right'].set_color(PURPLE_COL)
    lf2 = ax_fr.semilogy(rds, rpi_r, 's--', color=PURPLE_COL, lw=1.5, ms=3.5, label='Residual Δπ⁽ᵗ⁾')
    lf3 = ax_fr.semilogy(rds, rw_r, '^:', color=TEAL_COL, lw=1.5, ms=3.5, label='Residual ΔW⁽ᵗ⁾')
    ax_fr.axhline(0.005, color=PURPLE_COL, ls='-', lw=0.7, alpha=0.45)
    ax_fr.set_ylabel('Fixed-point residual (log)', color=PURPLE_COL, fontsize=7.6)
    ax_fr.tick_params(axis='y', labelcolor=PURPLE_COL, labelsize=6.9)
    ax_fr.set_ylim(2e-3, 0.55)
    ax_f.set_title('f  Monotone contraction of error & state residuals (t = 1 → 24)', loc='left', fontsize=8.4, pad=5)
    lns_f = lf1 + lf2 + lf3
    ax_f.legend(lns_f, [x.get_label() for x in lns_f], loc='upper right', fontsize=6.4, frameon=True, facecolor='white', edgecolor=FRAME_EC)

    for out_dir in (OUT_MAIN, OUT_LEGACY):
        for ext in ('png', 'pdf', 'svg'):
            p = out_dir / f'fig1_sculpt_framework_and_whitebox.{ext}'
            fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.05)
    shutil.copy2(OUT_MAIN / 'fig1_sculpt_framework_and_whitebox.png', ART_DIR / 'fig1_sculpt_framework_and_whitebox.png')
    plt.close(fig)
    print('SAVED -> fig1_sculpt_framework_and_whitebox.{png,pdf,svg}', flush=True)


if __name__ == '__main__':
    main()
