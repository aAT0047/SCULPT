#!/usr/bin/env python3
"""Unified Springer Nature Typography & Title-Free Panel Grammar Engine.

Enforces across all 24 SCULPT figures (Figs. 1-6, Extended Data Figs. 1-8, Supplementary Figs. 1-10):
1. Metric-exact Arial typeface ('Arimo' Regular/Bold/Italic/BoldItalic embedded as TrueType Type 42 in PDF
   and live editable text in SVG), eliminating all silent Linux fallbacks to DejaVu Sans.
2. Automatic conversion of non-Arial Unicode sub/superscript glyphs (e.g. W^(T), r_s, X = empty, in)
   into clean Matplotlib $...$ mathtext rendered in Arimo.
3. Authentic Nature figure grammar:
   - Zero top figure suptitle banners (fig.suptitle is suppressed).
   - Zero colored rounded pill boxes above facets (plain unboxed regular-weight dark-ink facet labels only).
   - Standalone quantitative plots carry ONLY bold lowercase panel letters ('a', 'b', 'c', ...) at top-left,
     never verbose narrative sentences repeating the figure legend.
"""
from __future__ import annotations

import re
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

FONT_DIR = Path('/root/WANGTIANCI/.agents/skills/vivid-illustration-skill/architecture/fonts/source-assets')
INK_DARK = '#0F172A'
INK_TEXT = '#1E293B'
INK_AXIS = '#334155'

_INSTALLED = False

# Map raw Unicode sub/superscript sequences lacking in Arial/Arimo to clean Arimo mathtext
_UNICODE_MATH_MAP = [
    ('ω₁⁽ᵗ⁾', r'$\omega_1^{(t)}$'),
    ('ω₀⁽ᵗ⁾', r'$\omega_0^{(t)}$'),
    ('W⁽ᵀ⁾/W⁽⁰⁾', r'$W^{(T)}/W^{(0)}$'),
    ('W⁽ᵀ⁾ / W⁽⁰⁾', r'$W^{(T)} / W^{(0)}$'),
    ('W⁽ᵗ⁺¹⁾', r'$W^{(t+1)}$'),
    ('W⁽ᵗ⁾', r'$W^{(t)}$'),
    ('W⁽ᵀ⁾', r'$W^{(T)}$'),
    ('W⁽⁰⁾', r'$W^{(0)}$'),
    ('Π⁽ᵗ⁾', r'$\Pi^{(t)}$'),
    ('Π⁽ᵀ⁾', r'$\Pi^{(T)}$'),
    ('ω⁽ᵗ⁺¹⁾', r'$\omega^{(t+1)}$'),
    ('ω⁽ᵗ⁾', r'$\omega^{(t)}$'),
    ('ω⁽ᵀ⁾', r'$\omega^{(T)}$'),
    ('ω⁽⁰⁾', r'$\omega^{(0)}$'),
    ('ω⁰', r'$\omega^{(0)}$'),
    ('Δπ⁽ᵗ⁾', r'$\Delta\pi^{(t)}$'),
    ('ΔW⁽ᵗ⁾', r'$\Delta W^{(t)}$'),
    ('Δω⁽ᵗ⁾', r'$\Delta\omega^{(t)}$'),
    ('Z⁽ᵗ⁾', r'$Z^{(t)}$'),
    ('μ⁽ᵗ⁾', r'$\mu^{(t)}$'),
    ('σ⁽ᵗ⁾', r'$\sigma^{(t)}$'),
    ('rₛ', r'$r_s$'),
    ('rᵤ', r'$r_u$'),
    ('Iₛ', r'$I_s$'),
    ('Qⱼ', r'$Q_j$'),
    ('Gⱼ', r'$G_j$'),
    ('fⱼ', r'$f_j$'),
    ('T₁', r'$T_1$'),
    ('T₂', r'$T_2$'),
    ('Tₗ', r'$T_L$'),
    ('σ₁..₃₂', r'$\sigma_{1..32}$'),
    ('10⁻³', r'$10^{-3}$'),
    ('10⁻²', r'$10^{-2}$'),
    ('10⁻⁴', r'$10^{-4}$'),
    ('10⁻⁵', r'$10^{-5}$'),
    ('10⁻⁶', r'$10^{-6}$'),
    ('⁻³', r'$^{-3}$'),
    ('⁻²', r'$^{-2}$'),
    ('⁻¹', r'$^{-1}$'),
    ('⁽⁰⁾', r'$^{(0)}$'),
    ('⁽¹⁾', r'$^{(1)}$'),
    ('⁽ᵗ⁾', r'$^{(t)}$'),
    ('⁽ᵀ⁾', r'$^{(T)}$'),
    ('⁰', r'$^{0}$'),
    ('₀', r'$_0$'),
    ('₁', r'$_1$'),
    ('ₛ', r'$_s$'),
    ('①', '#1'),
    ('②', '#2'),
    ('③', '#3'),
    ('④', '#4'),
    ('⑤', '#5'),
    ('⑥', '#6'),
    ('⑦', '#7'),
    ('⑧', '#8'),
    ('⑨', '#9'),
    ('⑩', '#10'),
    ('X = ∅', r'$X = \varnothing$'),
    ('X=∅', r'$X = \varnothing$'),
    ('∅', r'$\varnothing$'),
    ('∈', r'$\in$'),
]


def sanitize_arial_text(val):
    if not isinstance(val, str) or not val:
        return val
    # Do not double-wrap if already inside $...$
    if '$' in val:
        for k, v in [('∅', r'\varnothing'), ('∈', r'\in')]:
            val = val.replace(k, v)
        return val
    out = val
    for src, dst in _UNICODE_MATH_MAP:
        if src in out:
            out = out.replace(src, dst)
    return out


def add_panel_letter(ax: plt.Axes, letter: str, dx_pt: float = -10.0, dy_pt: float = 6.0, fontsize: float = 10.5) -> None:
    """Place a crisp Nature bold lowercase panel letter outside top-left of ax using fixed physical point offset."""
    if not letter:
        return
    ax.annotate(
        letter.strip(),
        xy=(0.0, 1.0), xycoords='axes fraction',
        xytext=(dx_pt, dy_pt), textcoords='offset points',
        ha='right', va='bottom',
        fontsize=fontsize, fontweight='bold', fontfamily='Arimo', color=INK_DARK,
        annotation_clip=False,
    )


def nature_facet_label(ax: plt.Axes, text: str, color: str = INK_TEXT, fontsize: float = 7.6,
                       bg: str = 'none', ec: str = 'none') -> None:
    """Clean unboxed regular-weight Nature facet label for multi-tissue / multi-method grids."""
    s = sanitize_arial_text(str(text).strip())
    m = re.match(r'^([a-z])\s{2,}(.*)$', s, flags=re.S)
    if m:
        letter, rest = m.group(1), m.group(2).strip()
        add_panel_letter(ax, letter, dx_pt=-6.0, dy_pt=5.0)
    else:
        rest = s
    # Keep facet tag concise (max 2 short lines, plain dark ink, regular weight, zero colored pill box)
    ax._orig_set_title(
        rest, fontsize=fontsize, fontweight='normal', color=INK_TEXT, pad=4.0, loc='center',
    )


def install_nature_style(strip_quant_titles: bool = True) -> None:
    """Register Arimo (Arial) fonts, unify rcParams, suppress suptitles, and enforce Nature panel letters."""
    global _INSTALLED
    for fn in ('Arimo-Regular.ttf', 'Arimo-Bold.ttf', 'Arimo-Italic.ttf', 'Arimo-BoldItalic.ttf'):
        fp = FONT_DIR / fn
        if fp.is_file():
            fm.fontManager.addfont(str(fp))

    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arimo', 'Arial', 'Helvetica'],
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arimo',
        'mathtext.sf': 'Arimo',
        'mathtext.it': 'Arimo:italic',
        'mathtext.bf': 'Arimo:bold',
        'mathtext.cal': 'Arimo:italic',
        'font.size': 8.0,
        'axes.titlesize': 8.2,
        'axes.titleweight': 'normal',
        'axes.labelsize': 8.0,
        'xtick.labelsize': 7.4,
        'ytick.labelsize': 7.4,
        'legend.fontsize': 7.2,
        'legend.frameon': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.72,
        'axes.edgecolor': '#475569',
        'xtick.color': INK_AXIS,
        'ytick.color': INK_AXIS,
        'text.color': INK_TEXT,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.dpi': 300,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })

    if _INSTALLED:
        return
    _INSTALLED = True

    # 1. Suppress all top-of-figure suptitle banners (Nature figures never put titles inside artwork)
    plt.Figure.suptitle = lambda self, *args, **kwargs: None

    # 2. Wrap text / label setters to guarantee zero missing-glyph Unicode sub/superscripts
    _orig_fig_text = plt.Figure.text
    _orig_ax_text = plt.Axes.text
    _orig_set_xlabel = plt.Axes.set_xlabel
    _orig_set_ylabel = plt.Axes.set_ylabel
    _orig_set_xticklabels = plt.Axes.set_xticklabels
    _orig_set_yticklabels = plt.Axes.set_yticklabels
    _orig_legend = plt.Axes.legend
    _orig_set_title = plt.Axes.set_title
    plt.Axes._orig_set_title = _orig_set_title

    def _ftext(self, x, y, s, *args, **kwargs):
        s_clean = sanitize_arial_text(s)
        if strip_quant_titles and isinstance(s_clean, str):
            m = re.match(r'^([a-z])\s{2,}.+$', s_clean.strip(), flags=re.S)
            if m:
                kwargs['fontsize'] = 11.0
                kwargs['fontweight'] = 'bold'
                kwargs['color'] = INK_DARK
                return _orig_fig_text(self, x, y, m.group(1), *args, **kwargs)
        return _orig_fig_text(self, x, y, s_clean, *args, **kwargs)

    def _atext(self, x, y, s, *args, **kwargs):
        return _orig_ax_text(self, x, y, sanitize_arial_text(s), *args, **kwargs)

    def _sxl(self, xlabel, *args, **kwargs):
        return _orig_set_xlabel(self, sanitize_arial_text(xlabel), *args, **kwargs)

    def _syl(self, ylabel, *args, **kwargs):
        return _orig_set_ylabel(self, sanitize_arial_text(ylabel), *args, **kwargs)

    def _sxtl(self, labels, *args, **kwargs):
        return _orig_set_xticklabels(self, [sanitize_arial_text(x) for x in labels], *args, **kwargs)

    def _sytl(self, labels, *args, **kwargs):
        return _orig_set_yticklabels(self, [sanitize_arial_text(x) for x in labels], *args, **kwargs)

    def _leg(self, *args, **kwargs):
        for h in self.get_lines() + self.patches + self.collections:
            lbl = h.get_label()
            if isinstance(lbl, str) and not lbl.startswith('_'):
                h.set_label(sanitize_arial_text(lbl))
        if len(args) >= 2 and isinstance(args[1], (list, tuple)):
            args = (args[0], [sanitize_arial_text(x) for x in args[1]]) + args[2:]
        if 'labels' in kwargs and kwargs['labels'] is not None:
            kwargs['labels'] = [sanitize_arial_text(x) for x in kwargs['labels']]
        return _orig_legend(self, *args, **kwargs)

    def _stitle(self, label, fontdict=None, loc=None, pad=None, *, y=None, **kwargs):
        s = sanitize_arial_text(str(label).strip())
        if not s:
            return _orig_set_title(self, '')
        if not strip_quant_titles:
            return _orig_set_title(self, s, fontdict=fontdict, loc=loc, pad=pad, y=y, **kwargs)

        # Match leading bold panel letter 'a  ...' .. 'z  ...'
        m = re.match(r'^([a-z])\s{2,}(.*)$', s, flags=re.S)
        if m:
            letter, rest = m.group(1), m.group(2).strip()
            is_img = (len(self.get_xticks()) == 0 and len(self.get_yticks()) == 0)
            add_panel_letter(self, letter, dx_pt=-6.0 if is_img else -10.0, dy_pt=4.0)
            # Only keep short spatial/ROI identifier on unticked tissue/image panels (e.g. 'ROI 1: ...')
            if is_img and ('ROI' in rest or 'Slide-seq' in rest or 'Visium' in rest):
                short_tag = rest.split('\n')[0]
                return _orig_set_title(self, short_tag, fontsize=7.6, fontweight='normal', color=INK_TEXT, loc='left', pad=4.0)
            return _orig_set_title(self, '')

        # Non-lettered title: keep only short facet tags (<= 26 chars, e.g. 'Breast (X = empty)', 'Prostate'), drop verbose plot titles
        first_line = s.split('\n')[0]
        if len(first_line) <= 28 and not any(w in s.lower() for w in ('calibration', 'selective', 'monotone', 'leaderboard', 'scaling', 'ablation')):
            return _orig_set_title(self, first_line, fontsize=7.6, fontweight='normal', color=INK_TEXT, loc=loc or 'center', pad=4.0)
        return _orig_set_title(self, '')

    plt.Figure.text = _ftext
    plt.Axes.text = _atext
    plt.Axes.set_xlabel = _sxl
    plt.Axes.set_ylabel = _syl
    plt.Axes.set_xticklabels = _sxtl
    plt.Axes.set_yticklabels = _sytl
    plt.Axes.legend = _leg
    plt.Axes.set_title = _stitle
