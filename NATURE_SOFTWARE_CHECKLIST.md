# Springer Nature / *Nature Computational Science* Software Submission Checklist

This document maps every item required by the **Springer Nature Software & Code Peer-Review Policy** directly to executable files in this repository.

| Checklist Item | Status | Repository Location & Verification |
|---|---|---|
| **1. System requirements** | Complete | Documented in [`README.md#1-system-requirements`](README.md#1-system-requirements), [`pyproject.toml`](pyproject.toml), [`environment.yml`](environment.yml), and [`Dockerfile`](Dockerfile). Tested on Linux (`x86_64` & `aarch64`), Python `3.10`/`3.11`, PyTorch `>=2.1` (CPU, CUDA GPU, and Ascend 910B4 NPU). No non-standard hardware is required to run inference or the demo. |
| **2. Installation guide & typical install time** | Complete | Documented in [`README.md#2-installation-guide`](README.md#2-installation-guide). Editable installation (`pip install -e .`) completes in **< 1 minute** inside an existing PyTorch environment, or **~2–3 minutes** from a clean Conda/pip environment on a standard desktop. |
| **3. Self-contained executable demo, expected output & expected runtime** | Complete | Bundled frozen 3-seed weights (`checkpoints/sculpt_seed{42,43,44}.pt`, 6.3 MB total) and two self-contained demo datasets (`demo_data/b80_patient_910017.npz` and `demo_data/cscc_P4_rep1_split42.npz`). Run `sculpt demo --device cpu` (`~10–20 s` on CPU; `< 3 s` on accelerator). Exact expected console metrics are listed in [`README.md#3-quick-start--executable-demo`](README.md#3-quick-start--executable-demo). |
| **4. Instructions for use on user data** | Complete | Full CLI (`sculpt infer -i input.npz -o output.npz`) and Python API (`from sculpt import load_observed_npz, run_sculpt_ensemble`) plus `.npz` input tensor specifications in [`README.md#4-running-sculpt-on-your-own-data`](README.md#4-running-sculpt-on-your-own-data). |
| **5. Automated tests & invariance verification** | Complete | `pytest -v tests/` verifies active-locus sparse Beta-Binomial exactness, gene-column permutation invariance, expression-free (`X = None`) modality handling, zero truth-leakage guards, and end-to-end demo accuracy (`.github/workflows/ci.yml`). |
| **6. Reproduction of manuscript results, figures & Source Data** | Complete | Scripts in [`reproduce/`](reproduce/) and all 14 multi-sheet Excel workbooks in [`source_data/`](source_data/). |
| **7. OSI-approved open-source license** | Complete | MIT License ([`LICENSE`](LICENSE)) + [`CITATION.cff`](CITATION.cff). |
