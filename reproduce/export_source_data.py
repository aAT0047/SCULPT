#!/usr/bin/env python3
"""Export Nature Portfolio-compliant Source Data Excel workbooks (.xlsx) for all 6 Main Figures
(Source_Data_Fig_1.xlsx .. Source_Data_Fig_6.xlsx) and all 8 Extended Data Figures
(Source_Data_Extended_Data_Fig_1.xlsx .. Source_Data_Extended_Data_Fig_8.xlsx).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W_DIR = Path('/root/WANGTIANCI')
V47 = Path('/mnt/evoloop_data/EvoLoop/v47_conv_ablation_20261126')
NCS = Path('/mnt/evoloop_data/EvoLoop/sculpt_ncs_20261206')
U46 = Path('/mnt/evoloop_data/EvoLoop/universal_v46_20261122')
ROOT = W_DIR / 'EvoLoop'
OUT_SD = W_DIR / 'paper_figures/source_data'
OUT_SD.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [str(W_DIR / 'paper_figures'), str(U46), str(ROOT)]
from generate_showcase_figures import load_real_mean


def write_workbook(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for sname, df in sheets.items():
            clean_name = sname[:31]
            df.to_excel(writer, sheet_name=clean_name, index=False)
    print(f'[SOURCE DATA] Wrote {path.name} ({len(sheets)} sheets)', flush=True)


def main() -> None:
    master = json.loads((V47 / 'eval/v47_conv_master_summary.json').read_text())
    ncs = json.loads((NCS / 'sculpt_ncs_experiments_summary.json').read_text())
    BY = master['b80']['by']
    PA = master['b80']['paired']
    SCEN = master['b80']['scenario_mae']
    CAL = master['calibration_and_mrd']['conformal']
    HB = master['bt_and_real']['hb']
    RS = master['bt_and_real']['real_summary']

    e1 = ncs['e1_scaling']
    e2 = ncs['e2_templates']
    e3 = ncs['e3_introspection']
    e4 = ncs['e4_robustness']

    # --- Fig. 1 Source Data ---
    wb17 = np.load(NCS / 'e3_introspection/whitebox_patient_910017.npz')
    wbc = np.load(NCS / 'e3_introspection/whitebox_cscc_P4_rep1.npz')
    tvd_bins = e3['spatial_boundary_edge_cutting']['by_true_tvd_bin']
    write_workbook(OUT_SD / 'Source_Data_Fig_1.xlsx', {
        'Panel_d_cSCC_Spot_Fisher_r_s': pd.DataFrame({
            'x': wbc['coords'][:, 0], 'y': wbc['coords'][:, 1],
            'fisher_observability_rs': wbc['reliability'],
        }),
        'Panel_b_cSCC_Tree_Trajectory': pd.DataFrame({
            'round': np.arange(1, len(wbc['omega_tree0_trajectory']) + 1),
            'omega_bifurcating': 1.0 - wbc['omega_tree0_trajectory'],
            'omega_linear': wbc['omega_tree0_trajectory'],
        }),
        'Panel_d_Decile_Calibration': pd.DataFrame(e3['fisher_reliability_calibration']['deciles']),
        'Panel_e_Edge_TVD_Bins': pd.DataFrame([
            dict(true_tvd_bin=k, **v) for k, v in tvd_bins.items()
        ]),
        'Panel_f_24Round_Trajectory': pd.DataFrame(e3['per_round_convergence']['rounds']),
    })

    # --- Fig. 2 Source Data ---
    m_map = {
        'v47_conv': 'SCULPT', 'clonalge_30k': 'ClonalGE_30k', 'gwspade': 'GWSPADE',
        'spatialcd': 'SpatialCD', 'dna_MAP': 'DNA_MAP', 'DNA_weighted_MAP': 'DNA_weighted_MAP',
        'stdeconvolve': 'STdeconvolve', 'bayestme_1000': 'BayesTME_1000', 'tumoroscope_30k': 'Tumoroscope_30k',
    }
    lb_rows = []
    for mk, ml in m_map.items():
        r = {'method': ml}
        for k in ('clone_mae', 'spot_composition_jsd_base2', 'clone_pcc_macro', 'cosine', 'dom_acc', 'moran_i_abs_error', 'mean_score_rare_clone_ap_5pct'):
            r[k] = BY[f'matched|{mk}'][k]['mean']
        if f'DNA_identity|{mk}' in BY:
            r['dna_identity_clone_mae'] = BY[f'DNA_identity|{mk}']['clone_mae']['mean']
        lb_rows.append(r)
    scen_rows = [dict(method=ml, **{f'S{i}': SCEN[mk][f'S{i}'] for i in range(8)}) for mk, ml in m_map.items()]
    cal_rows = [
        dict(seed=s, alpha=ak, **CAL[f'v47_seed{s}'][ak])
        for s in (42, 43, 44) for ak in ('alpha_0.1', 'alpha_0.05')
    ]
    write_workbook(OUT_SD / 'Source_Data_Fig_2.xlsx', {
        'Panel_a_d_Leaderboard_DNAid': pd.DataFrame(lb_rows),
        'Panel_b_Scenario_MAE': pd.DataFrame(scen_rows),
        'Panel_e_Conformal_U1': pd.DataFrame(cal_rows),
        'Panel_f_Runtime_Memory_Scale': pd.DataFrame(e1['grid']),
    })

    # --- Fig. 3 Source Data ---
    abl_names = [
        'abl_no_spatial_graph', 'abl_no_dna_prior', 'abl_no_fisher_full', 'abl_single_pass',
        'abl_no_guidance', 'abl_no_spatial_feedback', 'abl_no_grad_refine', 'abl_no_both_feedbacks',
        'abl_no_expression', 'abl_no_tree_feedback',
    ]
    abl_rows = []
    for mr in abl_names:
        mf = mr.replace('abl_', 'inf_')
        pb = PA[f'v47_conv_s42|matched|{mr}']['clone_mae']
        pf = PA[f'v47_conv|matched|{mf}']['clone_mae']
        bt = HB['bt160_ablations'][mr]['deg_mae']
        abl_rows.append(dict(
            ablation_arm=mr.replace('abl_', 'wo_'),
            b80_retrained_deg_mae=-pb['mean'], b80_retrained_lo95=-pb['hi95'], b80_retrained_hi95=-pb['lo95'],
            b80_frozen_deg_mae=-pf['mean'], b80_frozen_lo95=-pf['hi95'], b80_frozen_hi95=-pf['lo95'],
            bt160_retrained_deg_mae=bt['mean'], bt160_lo95=bt['lo95'], bt160_hi95=bt['hi95'],
        ))
    ase_pts = np.load(NCS / 'e3_introspection/ase_locus_calibration_points.npz')
    write_workbook(OUT_SD / 'Source_Data_Fig_3.xlsx', {
        'Panel_a_ClosedLoop_Suites': pd.DataFrame([
            dict(suite='B80', delta_mae=-PA['v47_conv|matched|v47_sp']['clone_mae']['mean']),
            dict(suite='BT_ID_HB1', delta_mae=HB['HB1']['mean']),
            dict(suite='BT_stress_HB2', delta_mae=HB['HB2']['mean']),
            dict(suite='RouteA_200', delta_mae=HB['a_stress_200']['mean']),
            dict(suite='Clinical_Rel_NLL_HB3', delta_mae=HB['real_zs']['mean']),
        ]),
        'Panel_b_c_d_10Arm_Ablations': pd.DataFrame(abl_rows),
        'Panel_e_ASE_317_Clinical_Loci': pd.DataFrame({
            'cohort': ase_pts['cohorts'], 'section': ase_pts['sections'], 'heldout_test_reads': ase_pts['test_reads'],
            'empirical_test_vaf': ase_pts['emp_vaf'], 'sculpt_zeroshot_vaf': ase_pts['zs_vaf'], 'sculpt_refined_ase_vaf': ase_pts['ase_vaf'],
        }),
    })

    # --- Fig. 4 (cSCC), Fig. 5 (Prostate), Fig. 6 (Breast) Source Data ---
    for fig_i, coh, secs in [
        (4, 'cscc', ('P4_rep1', 'P4_rep2')),
        (5, 'prostate', ('P1.2', 'P2.4', 'P3.3')),
        (6, 'breast', ('112_C1', '112_D1', '114_C1', '114_D1', '113_A1', '113_B1')),
    ]:
        sheets = {
            'Summary_Metrics': pd.DataFrame([
                dict(method=mk.replace('EvoLoop_v47', 'SCULPT'), **mv) for mk, mv in RS[coh].items()
            ])
        }
        for sec in secs:
            H = load_real_mean('evoloop_ase', coh, sec)
            df_s = pd.DataFrame(H, columns=[f'clone_{k}' for k in range(H.shape[1])])
            df_s.insert(0, 'spot_idx', np.arange(len(H)))
            sheets[f'SCULPT_{sec}'] = df_s
        write_workbook(OUT_SD / f'Source_Data_Fig_{fig_i}.xlsx', sheets)

    # --- Extended Data Figs. 1–8 Source Data (strictly sequential matching manuscript) ---
    # ED Fig. 1: Adaptive convergence & cSCC tree trajectory
    write_workbook(OUT_SD / 'Source_Data_Extended_Data_Fig_1.xlsx', {
        'cSCC_Tree_Trajectory': pd.DataFrame({
            'round': np.arange(1, len(e3['per_round_convergence']['cscc_P4_rep1_omega_trajectory']) + 1),
            'omega_linear': e3['per_round_convergence']['cscc_P4_rep1_omega_trajectory'],
            'omega_bifurcating': 1.0 - np.array(e3['per_round_convergence']['cscc_P4_rep1_omega_trajectory']),
        }),
    })
    # ED Fig. 2: White-box S5 & cSCC introspection
    wb33 = np.load(NCS / 'e3_introspection/whitebox_patient_910033.npz')
    write_workbook(OUT_SD / 'Source_Data_Extended_Data_Fig_2.xlsx', {
        'S5_patient_910033': pd.DataFrame({
            'x': wb33['coords'][:, 0], 'y': wb33['coords'][:, 1], 'fisher_rs': wb33['reliability'], 'spot_mae': wb33['spot_mae'],
        })
    })
    # ED Fig. 3: B80 per-scenario MAE & S5
    write_workbook(OUT_SD / 'Source_Data_Extended_Data_Fig_3.xlsx', {'B80_Scenario_MAE': pd.DataFrame(scen_rows)})
    # ED Fig. 4: Split-conformal U1 calibration & seeds
    write_workbook(OUT_SD / 'Source_Data_Extended_Data_Fig_4.xlsx', {'Conformal_Seeds': pd.DataFrame(cal_rows)})
    # ED Fig. 5: Empirical runtime & memory scaling
    write_workbook(OUT_SD / 'Source_Data_Extended_Data_Fig_5.xlsx', {
        'Scaling_Grid': pd.DataFrame(e1['grid']),
        'B80_SingleCore_WallClock': pd.DataFrame([dict(method=k, **v) for k, v in e1['b80_audited_30k_wall_seconds'].items()]),
    })
    # ED Fig. 6: High-throughput 18k Slide-seq & 13k Visium templates
    col_s = e2['slideseq_colon_18288']
    ed6_colon = pd.DataFrame([
        dict(depth_regime=rg, method=mk, **mv)
        for rg in ('low', 'mid', 'high') for mk, mv in col_s[rg]['methods'].items()
    ])
    ed6_pros5 = pd.DataFrame([
        dict(section=sn, **sv) for sn, sv in e2['visium_prostate_5sec_13311']['per_section'].items()
    ])
    write_workbook(OUT_SD / 'Source_Data_Extended_Data_Fig_6.xlsx', {
        'Colon_18288_SlideSeq': ed6_colon, 'Prostate_13311_5Section': ed6_pros5,
    })
    # ED Fig. 7: Retrained vs frozen ablations & Route-A stress
    write_workbook(OUT_SD / 'Source_Data_Extended_Data_Fig_7.xlsx', {'Ablations_B80_BT160': pd.DataFrame(abl_rows)})
    # ED Fig. 8: Replicate clinical sections & 33-split NLL
    write_workbook(OUT_SD / 'Source_Data_Extended_Data_Fig_8.xlsx', {
        'Cross_Cohort_NLL': pd.DataFrame([
            dict(cohort=ck, method=mk.replace('EvoLoop_v47', 'SCULPT'), **mv)
            for ck in ('cscc', 'prostate', 'breast') for mk, mv in RS[ck].items()
        ])
    })
    print('[ALL 14 SOURCE DATA WORKBOOKS EXPORTED SUCCESSFULLY]', flush=True)


if __name__ == '__main__':
    main()
