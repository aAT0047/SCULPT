# Reproducing All Manuscript Figures, Tables, and Benchmarks

This directory contains the 100% programmatic Python scripts used to generate every figure, Extended Data item, Supplementary Figure, and Source Data Excel workbook in the manuscript:

- `run_ncs_experiments_e1_to_e4.py`: Executes cross-scale runtime/memory scaling (`E1`, up to `N = 18,288` beads), zero-shot *Nature* tissue-templated Slide-seq & 5-section Visium benchmarks (`E2`), white-box Fisher/graph/trajectory introspection & 317-locus clinical ASE calibration (`E3`), and hyperparameter/adversarial tree-prior sweeps (`E4`).
- `build_fig1.py`: Generates Main **Fig. 1** (`a-c` architecture + `d-f` 64,224-spot white-box introspection).
- `build_figs2_to_6.py`: Generates Main **Figs. 2-6** (`B80` benchmark & scaling, 10-arm ablations & ASE calibration, human `cSCC` dual-ROI H&E & germline LOH, multifocal `Prostate`, and expression-free `Breast`).
- `build_extended_and_supp_figs.py`: Generates **Extended Data Figs. 1-8** and **Supplementary Figs. 1-10**.
- `export_source_data.py`: Exports all 14 `Source_Data_*.xlsx` workbooks in `../source_data/`.
