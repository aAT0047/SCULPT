<div align="center">

# SCULPT

### Closed-Loop Spatial Clonal Unmixing Across Heterogeneous Tumor Tissues

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![Platform](https://img.shields.io/badge/Hardware-CPU%20%7C%20CUDA%20%7C%20Ascend%20NPU-0F766E.svg)](#1-system-requirements)
[![Nature Software Checklist](https://img.shields.io/badge/Nature%20Portfolio-Software%20Checklist%20Compliant-C83E37.svg)](NATURE_SOFTWARE_CHECKLIST.md)

</div>

---

**SCULPT** (**S**patial **C**lonal **U**nmixing via **L**ikelihood- and **P**hylogeny-guided **T**erritories) is an observability-guided, closed-loop amortized variational framework that integrates bulk DNA candidate phylogenies with spatial transcriptomic or targeted spatial genomic readouts to jointly infer:

1. **Spot-level subclonal compositions** $\boldsymbol{\Pi}^{(T)} \in \Delta_C^N$ with diploid normal tissue anchored at index `0`;
2. **Boundary-preserving spatial affinity graphs** $W^{(T)}$ that selectively suppress cross-clone smoothing while borrowing strength along weakly identifiable genetic subspaces;
3. **Disambiguated candidate phylogeny posteriors** $\boldsymbol{\omega}^{(T)} \in \Delta_L$ protected by SHA-256 observational equivalence classes; and
4. **Finite-sample split-conformal credible intervals** (**Conformal U1**) with zero point-estimate drift.

<p align="center">
  <img src="assets/fig1_sculpt_overview.png" alt="SCULPT Architecture and White-Box Equilibrium Introspection" width="97%">
</p>

---

## Contents

- [Methodological Highlights](#methodological-highlights)
- [Benchmark, Whole-Slide Scaling & Clinical Results](#benchmark-whole-slide-scaling--clinical-results)
  - [1. Multi-Regime Benchmark (`B80`) & `18,288`-Bead Sub-Minute Scaling](#a-multi-regime-benchmark-b80--18288-bead-sub-minute-scaling)
  - [2. Zero-Shot `33×–46×` Scale-Up on *Nature* Human Tumor Tissue Geometries](#b-zero-shot-3346-scale-up-on-nature-human-tumor-tissue-geometries)
  - [3. Pre-Registered Closed-Loop Proof, 10-Arm Ablations & Biophysical ASE Calibration](#c-pre-registered-closed-loop-proof-10-arm-ablations--biophysical-ase-calibration)
  - [4. Orthogonal Validation Across Three Human Clinical Cancer Cohorts (`13,294` Spots)](#d-orthogonal-validation-across-three-human-clinical-cancer-cohorts-13294-spots)
- [Software Guide (Nature Portfolio Checklist)](#1-system-requirements)
  - [1. System Requirements](#1-system-requirements)
  - [2. Installation Guide](#2-installation-guide)
  - [3. Quick Start & Executable Demo](#3-quick-start--executable-demo)
  - [4. Running SCULPT on Your Own Data](#4-running-sculpt-on-your-own-data)
  - [5. Reproducing Manuscript Figures, Benchmarks & Source Data](#5-reproducing-manuscript-figures-benchmarks--source-data)
  - [6. Repository Structure](#6-repository-structure)
  - [7. Citation & License](#7-citation--license)

---

## Methodological Highlights

- **Analytical Beta-Binomial Quasi-Fisher Observability**: Computes closed-form per-spot information matrices $\mathcal{I}_s(\boldsymbol{\pi}_s)$, scalar observability $r_s \in [0, 1)$ (`-50.7%` empirical spot MAE drop from Decile 1 to Decile 10 across `64,224` spots, $P < 10^{-300}$), and orthogonal weak-subspace projectors $P_s^{\text{weak}} = (I_K + \mathcal{I}_s)^{-1}$ to gate attention, neighbor message passing, and cross-boundary edge cutting ($P = 1.90 \times 10^{-3}$).
- **Sub-Minute $\mathcal{O}(TNkC)$ Whole-Slide Scaling**: Active-locus sparse Beta-Binomial likelihood evaluation ($\Omega_+ = \{(s,m): T_{s,m} > 0\}$) and thin HVG spectral encoding unmix **18,288 Slide-seq 10-μm beads in `16.98 ± 0.27 s`** (`1.40 GiB` peak memory, linear slope `78.3 MB / 1,000 spots`; **`3,796×–12,469×` faster** than 30,000-sweep MCMC).
- **Zero-Retraining Cross-Platform & Modality-Flexible Generalization**: A single frozen 3-seed checkpoint ensemble (trained strictly on $N \le 400$ synthetic sections) generalizes zero-shot across arbitrary gene panels (`128` to `17,756+` genes), variable clone cardinalities ($C \in \{3,\dots,7\}$), and **expression-free** spatial DNA-mutation assays ($X = \varnothing$).
- **Observation-Only Clinical Biophysical ASE Calibration**: Optional test-time variational refinement (`--ase-refine`) estimates per-locus allelic transcription multipliers strictly on observed fit reads, elevating held-out test-split locus VAF correlation to **$r = 0.996$** (`Prostate`), **$r = 0.992$** (`Breast`), and **$r = 0.819$** (`cSCC`).

---

## Benchmark, Whole-Slide Scaling & Clinical Results

Across **74,904 spatial capture spots and beads** spanning controlled adversarial regimes, whole-puck *Nature* tissue templates, and three clinical cancer cohorts, SCULPT consistently outperforms existing MCMC and deep deconvolution baselines in accuracy, calibration, and scalability.

### A. Multi-Regime Benchmark (`B80`) & `18,288`-Bead Sub-Minute Scaling

SCULPT ranks **#1 across all 10 evaluation metrics** and **every scenario `S0–S7`** (including expression–genotype decoupling `S5`, checkerboard sparsity `S3`, and ambiguous multi-tree regimes `S7`), reducing Clone MAE by **`35.1%–45.3%`** against nine external and statistical baselines while preserving strict permutation-free genotype identity (`DNA_identity MAE = 0.1190` vs `ClonalGE 0.2253`) and restoring finite-sample credible interval coverage from `<27%` (MCMC) to **`88.8% / 94.0%`** (**Conformal U1**).

<p align="center">
  <img src="assets/fig2_benchmark_and_scaling.png" alt="B80 Multi-Regime Benchmark and 18,288-Bead Computational Scaling" width="97%">
</p>

| Method | Modality | Matched MAE ↓ | Spot JSD ↓ | Clone PCC ↑ | DomAcc ↑ | Moran Err ↓ | Branch F1 ↑ | Strict `DNA_id` MAE ↓ | `N = 18,288` Runtime ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SCULPT (3-seed closed-loop)** | **Bulk DNA + ST** | **0.1175** | **0.1072** | **0.7589** | **71.5%** | **0.0882** | **0.4910** | **0.1190** | **16.98 s (`1.40 GiB`)** |
| ClonalGE (30k MCMC) | Bulk DNA + ST | 0.1809 | 0.2091 | 0.5061 | 56.6% | 0.1684 | 0.4535 | 0.2253 | 58.8 h (`12,469×` slower) |
| `DNA_MAP` / `DNA_weighted_MAP` | Spatial SNV + Prior | 0.1844 | 0.1753 | 0.5698 | 58.4% | 0.2781 | 0.4557 | 0.1859 | 1,004.5 s (1-core) |
| GWSPADE | Expression only | 0.1936 | 0.2043 | 0.4363 | 51.8% | 0.1636 | — | — | — |
| SpatialCD | Expression only | 0.1972 | 0.2116 | 0.4310 | 51.2% | 0.1599 | — | — | — |
| STdeconvolve | Expression only | 0.1983 | 0.2202 | 0.4342 | 50.9% | 0.1743 | — | — | — |
| BayesTME ($\lambda = 1000$) | Expression only | 0.2016 | 0.2512 | 0.4437 | 50.8% | 0.1419 | — | — | — |
| Tumoroscope (30k MCMC) | Bulk DNA + ST | 0.2046 | 0.2292 | 0.4271 | 50.6% | 0.2367 | 0.4494 | 0.2229 | 17.9 h (`3,796×` slower) |

---

### B. Zero-Shot `33×–46×` Scale-Up on *Nature* Human Tumor Tissue Geometries

Although trained exclusively on synthetic sections of $N \le 400$ spots, frozen SCULPT generalizes **zero-shot** to whole-puck **18,288-bead 10-μm Slide-seq human colon cancer** (*Nature* 2022; `45.7×` training scale) and **13,311-spot five-section human prostate Visium** (*Nature* 2022; `33.3×` training scale, $C = 6$ clones). At whole-slide scale, open-loop single-pass inference remains trapped at $\boldsymbol{\omega}^{(0)} = [0.5, 0.5]$ and swaps subclonal branches across macroscopic tissue territories, whereas closed-loop SCULPT converges to $\omega_{\text{true}} = 1.000$ and cuts MAE by **`19.9%–24.4%`** over single-pass (`39.5%–45.9%` over `DNA_weighted_MAP`).

<p align="center">
  <img src="assets/ed_fig6_18k_templates.png" alt="Zero-Shot Generalization on 18,288 Slide-seq Beads and 13,311 Five-Section Visium Spots" width="97%">
</p>

---

### C. Pre-Registered Closed-Loop Proof, 10-Arm Ablations & Biophysical ASE Calibration

Pre-registered head-to-head hypotheses (`HB1–HB3`) confirm significant closed-loop gains over identically trained single-pass inference across all five evaluation suites after Holm multiplicity correction. Ten matched 24-epoch retrained component ablations (`9/10` statistically significant on independent `BT_160`, $n = 160$) isolate orthogonal functional roles—spatial feedback preserves Moran's $I$ spatial structure while tree feedback drives phylogenetic Branch F1 and recovers **`89.1%–99.8%` true tree posterior mass even under adversarial `90%–95%` wrong upstream tree priors**.

<p align="center">
  <img src="assets/fig3_ablations_and_ase.png" alt="Pre-Registered Closed-Loop Confirmation, 10-Arm Ablations, and 317-Locus Clinical ASE Calibration" width="97%">
</p>

---

### D. Orthogonal Validation Across Three Human Clinical Cancer Cohorts (`13,294` Spots)

Evaluated across **11 clinical tissue sections** and **33 stratified `70% / 10% / 20%` held-out read splits** spanning distinct sequencing technologies, gene panel sizes, clone counts, and expression availability:

1. **Human Cutaneous Squamous Cell Carcinoma (`cSCC Patient 4`, `1,369` Visium spots, `17,756` genes, `97` SNVs, `C = 4, L = 2`)**: Resolves a `50/50` bulk DNA phylogenetic tie to **`99.7%` bifurcating posterior mass**, aligns sharply with keratinizing squamous nests on high-magnification 10x Visium H&E histology, and validates against **`54,819` independent heterozygous germline LOH alleles** (**`AUROC = 0.762`** vs `Tumoroscope 0.527` / `ClonalGE 0.582`, while preventing `ClonalGE`'s catastrophic replicate polarity inversion on `P4_rep2`).
2. **Multifocal Human Prostate Adenocarcinoma (`296` spots, `13,170` genes, `280` SNVs, `C = 5`)**: Reduces held-out test-read NLL by **`45.5%`** (`0.1085` vs `0.1991 / 0.2008`), halves bulk DNA clonal fraction $L_1$ error (`0.0925` vs `0.1867 / 0.2078`), and recovers canonical luminal prostate markers (`KLK3/PSA`, `KLK2`, `KLK4`, `MSMB`, `ACPP`).
3. **Expression-Free Human Invasive Breast Carcinoma (`X = ∅`, `6` serial sections, `11,629` spots, `608` SNVs, `C = 7`)**: Where expression-dependent `ClonalGE` structurally fails to execute, SCULPT operates seamlessly via modality-dropout encoding, cutting held-out NLL by **`23.6%`** over official `Tumoroscope` (`0.1158` vs `0.1515`) at **`1.8×–5.7×` faster** runtime while reproducing symmetric subclonal territories across all three serial section pairs.

<p align="center">
  <img src="assets/fig4_cscc_histology_and_loh.png" alt="Human cSCC Dual-ROI High-Magnification H&E Pathology and 54,819-Allele Germline LOH Validation" width="97%">
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/fig5_prostate_multifocal.png" alt="Multifocal Human Prostate Cancer" width="100%"><br>
      <sub><b>Fig. 5 | Multifocal Human Prostate Cancer (C = 5)</b>: Held-out NLL reduced by 45.5% (locus VAF <i>r</i> = 0.996) &amp; canonical <i>KLK3</i>/<i>MSMB</i> marker recovery.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/fig6_breast_expression_free.png" alt="Expression-Free Human Breast Carcinoma" width="100%"><br>
      <sub><b>Fig. 6 | Expression-Free Human Breast Carcinoma (X = &empty;, 11,629 spots, C = 7)</b>: Seamless inference without gene expression across 6 serial sections.</sub>
    </td>
  </tr>
</table>

| Clinical Cohort | Method | Splits | Held-out Read NLL ↓ | Held-out Brier ↓ | Germline LOH AUROC / $\rho$ ↑ | Held-out Locus VAF $r$ ↑ | Bulk $L_1$ ↓ / Runtime |
|---|---|---:|---:|---:|---:|---:|---|
| **cSCC P4** (`C=4, L=2`) | **SCULPT (`Refined_ASE`)** | 6 | **0.4233** | **0.1322** | **0.762 / +0.390** | **0.819** | `198.2 s` (`1.7–7.2×` faster) |
| cSCC P4 (`C=4, L=2`) | SCULPT (`ZeroShot`) | 6 | 0.4651 | 0.1456 | **0.762 / +0.390** | 0.350 | **`66.3 s` (`5.2–21.5×` faster)** |
| cSCC P4 (`C=4, L=2`) | Tumoroscope / ClonalGE | 6 | 0.5007 / 0.5881 | 0.1629 / 0.1874 | 0.527 / 0.582 | — | `344 s` / `1,424 s` |
| **Prostate** (`C=5`) | **SCULPT (`Refined_ASE`)** | 9 | **0.1085** | **0.0329** | — | **0.996** (`83` loci) | **$L_1 = 0.0925$** · `45 s` |
| Prostate (`C=5`) | ClonalGE / Tumoroscope | 9 | 0.1991 / 0.2008 | 0.0584 / 0.0593 | — | — | $L_1 = 0.1867$ / $0.2078$ |
| **Breast** (`C=7, X=∅`) | **SCULPT (`Refined_ASE`)** | 18 | **0.1158** | **0.0369** | — | **0.992** (`228` loci) | `805 s` (`1.8×` faster) |
| Breast (`C=7, X=∅`) | SCULPT (`ZeroShot`) | 18 | 0.1558 | 0.0480 | — | 0.730 (`228` loci) | **`249 s` (`5.7×` faster)** |
| Breast (`C=7, X=∅`) | Tumoroscope / ClonalGE | 18 | 0.1515 / *Fails* | 0.0469 / *Fails* | — | — | `1,429 s` / *Requires $X$* |

---

## 1. System Requirements

### Operating Systems & Hardware
- **Operating systems**: Linux (`x86_64` and `aarch64`), macOS (`arm64` / `x86_64`), or Windows WSL2.
- **Hardware**: Runs out-of-the-box on any standard desktop/laptop **CPU** (`>= 4 GB` RAM). Optional hardware acceleration is supported automatically on **NVIDIA CUDA GPUs** (`--device cuda`) and **Huawei Ascend NPUs** (`--device npu`, tested on Ascend 910B4 with CANN 8.5.2). No non-standard hardware is required.

### Software Dependencies
- `Python >= 3.10` (tested on `3.10.20` and `3.11`)
- `torch >= 2.1`
- `numpy >= 1.24`, `scipy >= 1.10`, `pandas >= 2.0`, `matplotlib >= 3.7`, `openpyxl >= 3.1`
- `pytest >= 7.4` (for unit and invariance test suite)

---

## 2. Installation Guide

```bash
git clone https://github.com/aAT0047/SCULPT.git
cd SCULPT

# Option A: Conda environment (recommended)
conda env create -f environment.yml
conda activate sculpt

# Option B: Existing Python >= 3.10 + PyTorch >= 2.1 environment
pip install -e .[dev]
```

- **Typical installation time**: **~2–3 minutes** for a fresh Conda environment on a standard desktop computer with normal internet connectivity (**< 30 seconds** when installing into an existing PyTorch environment).

Verify the installation and bundled SHA-256 frozen checkpoints (`checkpoints/sculpt_seed{42,43,44}.pt`):

```bash
sculpt info
pytest -v tests/
```

---

## 3. Quick Start & Executable Demo

All three frozen model checkpoints (`6.3 MB` total) and two self-contained benchmark/clinical datasets (`demo_data/`) are included directly in this repository so reviewers and users can verify SCULPT immediately without external downloads:

```bash
sculpt demo --device cpu
```

### Expected Output
The demo executes two end-to-end tasks using the frozen 3-seed ensemble and writes predictions to `demo/outputs/demo_predictions.npz`:

1. **Controlled 4-Clone Bifurcating Benchmark Tumor (`b80_patient_910017`, `N = 256` spots, `M = 60` SNVs, `P = 500` genes)**:
   - `Matched Clone MAE`: **`0.0531`** (`Strict DNA_id MAE`: **`0.0531`**)
   - `Dominant-Clone Accuracy`: **`85.9%`**
   - `Conformal U1 Coverage`: calibrated `90%` (`99.7%` empirical) and `95%` (`100.0%` empirical) interval coverage
2. **Clinical Human Cutaneous Squamous Cell Carcinoma (`cSCC P4_rep1`, `N = 705` Visium spots, `17,756` genes, `97` somatic SNVs, competing Linear vs. Bifurcating trees at `0.50 / 0.50` bulk prior)**:
   - `SCULPT Tree Posterior`: **`Linear = 0.0007 | Bifurcating = 0.9993`** (resolving the `50/50` bulk VAF ambiguity)
   - `Held-out 20% Test NLL`: **`0.3907`** (Zero-Shot)
   - `Germline LOH Validation`: **`Tumor AUROC = 0.719`**, **`Spearman rho = +0.412`** (`n = 700` spots) against `54,819` independent heterozygous germline SNPs never observed by the model.

### Expected Runtime
- **~35 seconds total** (~18 s per dataset) on a standard desktop/laptop CPU (`< 4 seconds` on CUDA GPU / Ascend NPU).

---

## 4. Running SCULPT on Your Own Data

### Input `.npz` Format
Prepare a compressed NumPy archive (`sample_observed.npz`) containing the following strictly observed arrays (clone index `0` is always diploid normal with `rates[:, 0, :] == 0`):

| Key | Shape & Dtype | Required | Description |
|---|---|---|---|
| `coords` | `(N, 2) float32` | Yes | Spatial `(x, y)` coordinates of `N` spots/beads |
| `allele_alt` | `(N, M) float32` | Yes | Variant read counts across `N` spots and `M` somatic loci |
| `allele_total` | `(N, M) float32` | Yes | Total read coverage (`ALT + REF`) across `N` spots and `M` loci |
| `rates` | `(L, C, M) float32` | Yes | Expected somatic allele rates under `L` candidate trees (`rates[:, 0, :] == 0`) |
| `candidate_weights` | `(L,) float32` | Yes | Normalized upstream prior weights over the `L` candidate phylogenies |
| `candidate_trees` | JSON string | Yes | JSON-serialized list of `L` dicts: `[{"clone_ids": [...], "parents": [-1, 0, 1, ...], "frequency_prior": [...]}]` |
| `clone_ids` | `(C,) str` | Yes | Unique clone identifiers (`clone_ids[0] == "normal"`) |
| `variant_ids` | `(M,) str` | Yes | Unique somatic variant identifiers |
| `bulk_alt`, `bulk_total` | `(R, M) float32` | Yes | Bulk DNA variant and total read counts across `R >= 1` samples |
| `X_counts` | `(N, P) float32` | Optional | Raw spatial gene expression count matrix (omit for expression-free assays `X = None`) |
| `section_ids` | `(N,) int64` | Optional | Section indices for multi-section cohorts (defaults to zeros) |
| `n_est` | `(N,) float32` | Optional | Estimated cells/nuclei per capture spot (defaults to ones) |

### Command-Line Interface

```bash
# Fast zero-shot closed-loop inference (default)
sculpt infer -i demo_data/b80_patient_910017.npz -o outputs/b80_pred.npz --device cpu

# Enable observation-only biophysical ASE locus calibration (recommended for clinical spatial RNA-seq)
sculpt infer -i demo_data/cscc_P4_rep1_split42.npz -o outputs/cscc_ase_pred.npz --ase-refine --device cpu
```

### Python API

```python
from sculpt import load_observed_npz, run_sculpt_ensemble

obs, _ = load_observed_npz("demo_data/cscc_P4_rep1_split42.npz")
result = run_sculpt_ensemble(obs, device="cpu", ase_refine=False)

pi_hat = result["clone_proportions"]          # (N, C) posterior mean clonal proportions
omega_hat = result["candidate_tree_posterior"] # (L,) disambiguated phylogeny posterior
ci90_lo, ci90_hi = result["conformal_90_lo"], result["conformal_90_hi"]
```

---

## 5. Reproducing Manuscript Figures, Benchmarks & Source Data

- **Source Data (`source_data/`)**: All **14** multi-sheet Nature Portfolio Source Data Excel workbooks (`Source_Data_Fig_1.xlsx` through `Source_Data_Fig_6.xlsx` and `Source_Data_Extended_Data_Fig_1.xlsx` through `Source_Data_Extended_Data_Fig_8.xlsx`) are provided directly in [`source_data/`](source_data/).
- **Programmatic Figure & Benchmark Scripts (`reproduce/`)**:
  - `python reproduce/run_ncs_experiments_e1_to_e4.py all`: Executes cross-scale runtime/memory scaling (`E1`, up to `18,288` beads), *Nature* whole-puck Slide-seq & 5-section Visium generalization (`E2`), `64,224`-spot white-box equilibrium introspection & `317`-locus clinical ASE calibration (`E3`), and adversarial prior/hyperparameter audits (`E4`).
  - `python reproduce/build_fig1.py` & `python reproduce/build_figs2_to_6.py`: Regenerate Main **Figs. 1–6** (`300 DPI PNG + vector PDF + SVG`).
  - `python reproduce/build_extended_and_supp_figs.py`: Regenerates **Extended Data Figs. 1–8** and **Supplementary Figs. 1–10**.
  - `python reproduce/export_source_data.py`: Rebuilds all 14 Excel Source Data workbooks from master evaluation JSON summaries.

---

## 6. Repository Structure

```text
SCULPT/
├── sculpt/                         # Core standalone Python package
│   ├── data.py                     # SpatialObserved container, .npz I/O & HVG thin-SVD encoding
│   ├── likelihood.py               # Active-locus sparse Beta-Binomial & quasi-Fisher diagnostics
│   ├── layers.py                   # Spatial GAT, cross-attention & permutation-invariant tree encoder
│   ├── model.py                    # SCULPTModel closed-loop solver & biophysical ASE calibration
│   ├── inference.py                # 3-seed ensemble runner, Conformal U1 & downstream MRD selector
│   └── cli.py                      # `sculpt` command-line entrypoint
├── assets/                         # High-resolution architectural & experimental result figures
├── checkpoints/                    # Frozen 3-seed weights (6.3 MB total), Conformal U1 quantiles & SHA-256
├── demo/                           # Out-of-the-box verification script (`run_quick_demo.py`)
├── demo_data/                      # Self-contained B80 & human cSCC spatial+bulk demo bundles
├── tests/                          # Automated unit, permutation-invariance & integration tests
├── reproduce/                      # Reproduction scripts for Figs. 1–6, ED Figs. 1–8, Supp Figs. 1–10 & E1–E4
├── source_data/                    # All 14 Nature Source Data Excel workbooks (.xlsx)
├── NATURE_SOFTWARE_CHECKLIST.md    # Completed Springer Nature Software Submission Checklist
├── pyproject.toml / environment.yml / Dockerfile
└── LICENSE                         # OSI-approved MIT License
```

---

## 7. Citation & License

If you use **SCULPT** in your research, please cite:

```bibtex
@article{sculpt2026,
  title   = {Closed-loop spatial clonal unmixing across heterogeneous tumor tissues with SCULPT},
  author  = {SCULPT Authors},
  journal = {Manuscript submitted for publication},
  year    = {2026},
  url     = {https://github.com/aAT0047/SCULPT}
}
```

Released under the **MIT License** (see [`LICENSE`](LICENSE)).
