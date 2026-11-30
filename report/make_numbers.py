"""Generate report/numbers.tex (LaTeX macros) and report/tables/*.tex from results/.

Every number printed in the report comes from here. For each macro and table cell the source
spec (file + field) is written to numbers_registry.json / tables/*.cells.json, which
verify_numbers.py re-reads independently.

    python report/derive_diagnostics.py && python report/make_numbers.py
"""
import json
import math
from pathlib import Path

from numlib import C, CM, J, JL, X, ev, fmt

REP = Path(__file__).resolve().parent
T1, T2, T3 = "results/task1/", "results/task2/", "results/task3/"
DG = "report/derived/diagnostics.json"
REG = {}


def M(name, spec, code, note=""):
    assert name.isalpha(), name
    assert name not in REG, name
    REG[name] = {"spec": spec, "fmt": code, "text": fmt(ev(spec), code), "note": note}


def d1(k, name, code):
    M(name, J(DG, "task1", k), code)


def d2(k, name, code):
    M(name, J(DG, "task2", k), code)


def d3(k, name, code):
    M(name, J(DG, "task3", k), code)


# ----------------------------------------------------------------------------------- Task 1
SUM = T1 + "tables/summary_all_conditions.csv"
RESO = T1 + "tables/resources.csv"
BS = T1 + "tables/bootstrap_paired_ci.json"
CO = T1 + "tables/calibration_carryover.json"
COND = {
    "fp16": "Fp", "p1_mag_s25": "MagQ", "p1_mag_s50": "MagH", "p1_mag_s75": "MagT",
    "p2_wanda_s25": "WanQ", "p2_wanda_s50": "WanH", "p2_wanda_s75": "WanT",
    "p3_s50": "PtH", "p3_s75": "PtT", "p2_wanda_2of4": "Nm",
    "q1_rtn_int8": "RtnEight", "q1_rtn_int4": "RtnFour", "q1_rtn_int3": "RtnThree",
    "q2_awq_int8": "AwqEight", "q2_awq_int4": "AwqFour", "q2_awq_int3": "AwqThree",
    "q3_int4budget": "QtFour", "q3_int3budget": "QtThree", "q2_awq_int2_probe": "AwqTwo",
}


def ppl_code(v):
    return "sci1" if v >= 1000 else "f2"


for c, k in COND.items():
    s = lambda col: C(SUM, col, condition=c)
    M(f"TaWikiPPL{k}", s("wiki_ppl"), ppl_code(ev(s("wiki_ppl"))))
    M(f"TaWikiNLL{k}", s("wiki_nll"), "f3")
    M(f"TaCfPPL{k}", s("c4_ppl"), ppl_code(ev(s("c4_ppl"))))
    M(f"TaCfNLL{k}", s("c4_nll"), "f3")
    M(f"TaHsNorm{k}", s("hs_acc_norm"), "pp1")
    M(f"TaHsAcc{k}", s("hs_acc"), "pp1")
    M(f"TaHsN{k}", s("hs_n"), "int")
    M(f"TaHsFiveNorm{k}", s("hs512_acc_norm"), "pp1")
    M(f"TaDHs{k}", s("d_hs_acc_norm_pp_paired"), "s1")
    M(f"TaMB{k}", s("total_MB"), "f1")
    M(f"TaCalib{k}", s("calib_nll"), "f3")
    M(f"TaDev{k}", s("dev_nll"), "f3")
    if c != "fp16":
        M(f"TaBits{k}", s("effective_bits_incl_meta"), "f2")
        M(f"TaSize{k}", s("size_vs_fp16"), "pp1")
    if c != "q2_awq_int2_probe":
        r = lambda col: C(RESO, col, condition=c)
        M(f"TaPrefA{k}", r("prefill_512_ms"), "f1")
        M(f"TaPrefB{k}", r("prefill_2048_ms"), "f1")
        M(f"TaDec{k}", r("decode64_ms_per_token"), "f2")
        M(f"TaPeak{k}", r("eval_peak_allocated_MiB"), "int")
        M(f"TaRatioDec{k}", r("measured_decode_ratio"), "f3")
        M(f"TaRatioPref{k}", r("measured_prefill512_ratio"), "f3")
        if c != "fp16":
            M(f"TaComp{k}", r("compress_total_s"), "f0")
            M(f"TaCompPeak{k}", r("compress_peak_MiB"), "int")
M("TaWeightMiB", C(RESO, "weight_memory_MiB_allocated", condition="fp16"), "f1")
M("TaNmEstMB", C(RESO, "nm24_estimate_MB", condition="p2_wanda_2of4"), "f1")
M("TaFpEvalTime", J(T1 + "conditions/fp16/summary.json", "eval_time_s"), "f0")
M("TaLatReps", J(T1 + "conditions/fp16/summary.json", "latency", "reps"), "int")
M("TaLatWarm", J(T1 + "conditions/fp16/summary.json", "latency", "warmup"), "int")
# differences used in prose
M("TaQtwoPeakExcess", X("a-b", a=C(RESO, "eval_peak_allocated_MiB", condition="q2_awq_int4"),
                        b=C(RESO, "eval_peak_allocated_MiB", condition="q1_rtn_int4")), "int")

BSC = {
    "p3_s50 - p2_wanda_s50": "PtHWanH", "p3_s75 - p2_wanda_s75": "PtTWanT",
    "q3_int4budget - q2_awq_int4": "QtFourAwqFour", "q3_int3budget - q2_awq_int3": "QtThreeAwqThree",
    "p2_wanda_s50 - p1_mag_s50": "WanHMagH", "p2_wanda_s75 - p1_mag_s75": "WanTMagT",
    "p2_wanda_2of4 - p2_wanda_s50": "NmWanH", "q2_awq_int4 - q1_rtn_int4": "AwqFourRtnFour",
    "q2_awq_int3 - q1_rtn_int3": "AwqThreeRtnThree",
}
for comp, k in BSC.items():
    for suite, sk in [("wikitext2", "Wiki"), ("c4_validation", "Cf")]:
        pt = ev(J(BS, comp, suite, "point"))
        code = "sci2" if abs(pt) >= 1000 else ("s2" if abs(pt) >= 1 else "s3")
        M(f"TaBs{sk}{k}", J(BS, comp, suite, "point"), code)
        M(f"TaBs{sk}Lo{k}", J(BS, comp, suite, "ci95", 0), code)
        M(f"TaBs{sk}Hi{k}", J(BS, comp, suite, "ci95", 1), code)
        M(f"TaBs{sk}NLL{k}", J(BS, comp, suite, "nll_point"), "s3")
    M(f"TaBsHs{k}", J(BS, comp, "hellaswag", "correct_norm", "point_pp"), "s2")
    M(f"TaBsHsLo{k}", J(BS, comp, "hellaswag", "correct_norm", "ci95_pp", 0), "s2")
    M(f"TaBsHsHi{k}", J(BS, comp, "hellaswag", "correct_norm", "ci95_pp", 1), "s2")
    M(f"TaBsHsN{k}", J(BS, comp, "hellaswag", "n_examples"), "int")
M("TaBsWindowsWiki", J(BS, "p3_s50 - p2_wanda_s50", "wikitext2", "n_units"), "int")
M("TaBsWindowsCf", J(BS, "p3_s50 - p2_wanda_s50", "c4_validation", "n_units"), "int")
for comp, k in [("p3_s50 - p2_wanda_s50", "PtHWanH"), ("p3_s75 - p2_wanda_s75", "PtTWanT"),
                ("q3_int4budget - q2_awq_int4", "QtFourAwqFour"), ("q3_int3budget - q2_awq_int3", "QtThreeAwqThree")]:
    M(f"TaCoCalib{k}", J(CO, comp, "d_calib_nll"), "s3")
    M(f"TaCoDev{k}", J(CO, comp, "d_dev_nll"), "s3")
    M(f"TaCoWiki{k}", J(CO, comp, "d_wiki_nll"), "s3")
    M(f"TaCoCf{k}", J(CO, comp, "d_c4val_nll"), "s3")
M("TaSpearWiki", J(CO, "spearman_across_conditions", "wiki_nll"), "f2")
M("TaSpearHs", J(CO, "spearman_across_conditions", "hs512_acc_norm"), "f2")
SEL = T1 + "selection/p3_selection.json"
M("TaPtRuns", J(CO, "p3_selection.json", "n_dev_runs"), "int")
M("TaPtSelTime", J(CO, "p3_selection.json", "total_time_s"), "f0")
M("TaQtRuns", J(CO, "q3_selection.json", "n_dev_runs"), "int")
M("TaQtSelTime", J(CO, "q3_selection.json", "total_time_s"), "f0")
M("TaPtHLambda", J(SEL, "chosen", "0.5", "lambda"), "f2")
M("TaPtTLambda", J(SEL, "chosen", "0.75", "lambda"), "f2")
M("TaPtHDev", J(SEL, "chosen", "0.5", "dev_nll"), "f3")
M("TaPtHDevUni", J(SEL, "chosen", "0.5", "uniform_dev_nll"), "f3")
M("TaPtTDev", J(SEL, "chosen", "0.75", "dev_nll"), "f3")
M("TaPtTDevUni", J(SEL, "chosen", "0.75", "uniform_dev_nll"), "f3")
M("TaPtTDevOwl", J(SEL, "runs", 17, "dev_nll"), "f3")
M("TaPtTDevFisher", J(SEL, "runs", 20, "dev_nll"), "f3")
M("TaPtHDevOwl", J(SEL, "runs", 2, "dev_nll"), "f3")
M("TaQtFourDevRel", J(T1 + "selection/q3_selection.json", "runs", 1, "dev_nll"), "f3")
M("TaQtFourDevFis", J(T1 + "selection/q3_selection.json", "runs", 0, "dev_nll"), "f3")
M("TaQtThreeDevRel", J(T1 + "selection/q3_selection.json", "runs", 3, "dev_nll"), "f3")
M("TaQtThreeDevFis", J(T1 + "selection/q3_selection.json", "runs", 2, "dev_nll"), "f3")
M("TaProbeTime", J(T1 + "sensitivity/p3_block_dnll.json", "time_s"), "f0")
MB = T1 + "tables/matched_budget_checks.json"
M("TaPtHZeros", X("a-b", a=J(T1 + "baseline_checks.json", "accounting", "eligible_params"), b=J(MB, "p3_s50 vs p2_wanda_s50", "p3_eligible_nonzeros")), "int")
M("TaNnzDiffH", J(MB, "p3_s50 vs p2_wanda_s50", "difference"), "int")
M("TaNnzDiffT", J(MB, "p3_s75 vs p2_wanda_s75", "difference"), "int")
M("TaQtFourBytes", J(MB, "q3_int4budget vs q2_awq_int4", "q3_total_bytes"), "int")
M("TaQtFourBudget", J(MB, "q3_int4budget vs q2_awq_int4", "budget_total_bytes"), "int")
M("TaQtThreeBytes", J(MB, "q3_int3budget vs q2_awq_int3", "q3_total_bytes"), "int")
M("TaQtThreeBudget", J(MB, "q3_int3budget vs q2_awq_int3", "budget_total_bytes"), "int")
for b in ["2", "3", "4", "8"]:
    nm = {"2": "Two", "3": "Three", "4": "Four", "8": "Eight"}[b]
    M(f"TaQtFourHist{nm}", J(MB, "q3_int4budget vs q2_awq_int4", "q3_bits_histogram", b), "int")
    M(f"TaQtThreeHist{nm}", J(MB, "q3_int3budget vs q2_awq_int3", "q3_bits_histogram", b), "int")
BC = T1 + "baseline_checks.json"
M("TaEligMatrices", J(BC, "eligible", "n_eligible_matrices"), "int")
M("TaEligParams", J(BC, "accounting", "eligible_params"), "int")
M("TaUniqueParams", J(BC, "accounting", "unique_params"), "int")
M("TaEmbParams", J(BC, "accounting", "embedding_params"), "int")
M("TaFpBytes", J(BC, "accounting", "fp16_bytes_total"), "int")
FC = T1 + "sensitivity/awq_fold_check.json"
M("TaFoldRel", J(FC, "logits_rel_l2"), "sci1")
M("TaFoldMax", J(FC, "logits_max_abs_diff"), "f3")
for k, name, code in [
    ("wiki_windows", "TaWikiWindows", "int"), ("c4_windows", "TaCfWindows", "int"),
    ("wiki_scored_tokens", "TaN", "int"),
    ("wiki_mean_tokens_per_window", "TaWikiTokPerWin", "f0"), ("c4_mean_tokens_per_window", "TaCfTokPerWin", "f0"),
    ("jaccard_mean_s0.25", "TaJacQ", "f2"), ("jaccard_mean_s0.5", "TaJacH", "f2"), ("jaccard_mean_s0.75", "TaJacT", "f2"),
    ("jaccard_o_proj_s0.5", "TaJacOH", "f2"), ("jaccard_gate_proj_s0.5", "TaJacGateH", "f2"),
    ("jaccard_min_s0.5", "TaJacMinH", "f2"), ("jaccard_max_s0.5", "TaJacMaxH", "f2"),
    ("iso_err_ratio_mag_over_wanda_median_s0.25", "TaIsoRatioQ", "f1"),
    ("iso_err_ratio_mag_over_wanda_median_s0.5", "TaIsoRatioH", "f1"),
    ("iso_err_ratio_mag_over_wanda_median_s0.75", "TaIsoRatioT", "f1"),
    ("spearman_mag_wanda_mean", "TaSpearMagWanda", "f2"), ("spearman_mag_wanda_min", "TaSpearMagWandaMin", "f2"),
    ("actnorm_attn_in_median_over_layers", "TaActAttn", "f0"), ("actnorm_mlp_in_median_over_layers", "TaActMlp", "f0"),
    ("actnorm_down_in_median_over_layers", "TaActDown", "f0"), ("actnorm_down_in_max_over_layers", "TaActDownMax", "int"),
    ("actnorm_down_in_argmax_layer", "TaActDownMaxLayer", "int"), ("actnorm_down_top1pct_share_max", "TaActDownTopShare", "pp0"),
    ("iso_block_dnll_sum_s0.5", "TaIsoSumH", "f3"), ("joint_dnll_s0.5", "TaJointH", "f3"), ("joint_over_iso_sum_s0.5", "TaJointRatioH", "f2"),
    ("iso_block_dnll_sum_s0.75", "TaIsoSumT", "f2"), ("joint_dnll_s0.75", "TaJointT", "f2"), ("joint_over_iso_sum_s0.75", "TaJointRatioT", "f1"),
    ("iso_block_dnll_argmax_s0.75", "TaIsoArgmaxT", "int"), ("iso_block_dnll_argmax_s0.5", "TaIsoArgmaxH", "int"),
    ("hidden_drift_last_p1_mag_s50", "TaDriftMagH", "f2"), ("hidden_drift_last_p2_wanda_s50", "TaDriftWanH", "f2"),
    ("hidden_drift_last_p2_wanda_s75", "TaDriftWanT", "f2"), ("hidden_drift_last_p3_s75", "TaDriftPtT", "f2"),
    ("hidden_drift_last_p3_s50", "TaDriftPtH", "f2"), ("hidden_drift_last_p2_wanda_2of4", "TaDriftNm", "f2"),
    ("block_err_mean_p2_wanda_s75", "TaBlkErrWanT", "f2"), ("block_err_mean_p3_s75", "TaBlkErrPtT", "f2"),
    ("block_err_mean_q1_rtn_int4", "TaBlkErrRtnFour", "f3"), ("block_err_mean_q2_awq_int4", "TaBlkErrAwqFour", "f3"),
    ("block_err_mean_q1_rtn_int3", "TaBlkErrRtnThree", "f3"), ("block_err_mean_q2_awq_int3", "TaBlkErrAwqThree", "f3"),
    ("block_err_mean_q3_int4budget", "TaBlkErrQtFour", "f3"), ("block_err_mean_q3_int3budget", "TaBlkErrQtThree", "f3"),
    ("awq_alpha_median_q2_awq_int4", "TaAlphaMedFour", "f1"), ("awq_alpha_zero_frac_q2_awq_int3", "TaAlphaZeroThree", "pp1"),
    ("awq_alpha_zero_frac_q2_awq_int4", "TaAlphaZeroFour", "pp1"), ("awq_groups_q2_awq_int4", "TaAwqGroups", "int"),
    ("p3_s0.5_block_min", "TaPtHMin", "pp0"), ("p3_s0.5_block_max", "TaPtHMax", "pp0"),
    ("p3_s0.75_block_min", "TaPtTMin", "pp0"), ("p3_s0.75_block_max", "TaPtTMax", "pp0"),
    ("p3_s0.75_block_argmin", "TaPtTArgmin", "int"), ("p3_s0.5_block_argmin", "TaPtHArgmin", "int"),
    ("p3_s0.75_lambda_grid_max", "TaLambdaMax", "f2"),
    ("q3_int4budget_meanbits_k_proj", "TaQtFourK", "f1"), ("q3_int4budget_meanbits_v_proj", "TaQtFourV", "f1"),
    ("q3_int4budget_meanbits_gate_proj", "TaQtFourGate", "f1"), ("q3_int3budget_meanbits_v_proj", "TaQtThreeV", "f1"),
    ("q3_int3budget_meanbits_gate_proj", "TaQtThreeGate", "f1"), ("q3_int3budget_meanbits_k_proj", "TaQtThreeK", "f1"),
]:
    d1(k, name, code)

# ----------------------------------------------------------------------------------- Task 2
BE = T2 + "tables/partA_bench.csv"
ER = T2 + "tables/partA_errors.csv"
for L in ["1024", "4096", "8192"]:
    Lw = {"1024": "One", "4096": "Four", "8192": "Eight"}[L]
    for dt, dk in [("float16", "H"), ("float32", "F")]:
        for impl, ik in [("dense", "Dense"), ("tiled", "Tiled"), ("sdpa_default", "Sdpa"), ("sdpa_math", "Math"), ("sdpa_efficient", "Eff")]:
            M(f"TbFwd{ik}{dk}{Lw}", C(BE, "forward_mean_ms", L=L, dtype=dt, impl=impl), "f1" if ev(C(BE, "forward_mean_ms", L=L, dtype=dt, impl=impl)) >= 10 else "f2")
            M(f"TbFb{ik}{dk}{Lw}", C(BE, "forward_backward_mean_ms", L=L, dtype=dt, impl=impl), "f1" if ev(C(BE, "forward_backward_mean_ms", L=L, dtype=dt, impl=impl)) >= 10 else "f2")
            M(f"TbFbMem{ik}{dk}{Lw}", C(BE, "forward_backward_peak_allocated_MiB", L=L, dtype=dt, impl=impl), "int")
            M(f"TbFwdMem{ik}{dk}{Lw}", C(BE, "forward_peak_allocated_MiB", L=L, dtype=dt, impl=impl), "int")
for dt, dk in [("float16", "H"), ("float32", "F")]:
    for impl, ik in [("dense", "Dense"), ("tiled", "Tiled"), ("sdpa_default", "Sdpa")]:
        M(f"TbErr{ik}{dk}", C(ER, "out_rel_fro_err", L="8192", dtype=dt, impl=impl), "sci1")
        M(f"TbErrDq{ik}{dk}", C(ER, "dq_rel_fro_err", L="8192", dtype=dt, impl=impl), "sci1")
M("TbRefFloor", C(ER, "out_rel_fro_err", L="2048", dtype="float32", impl="reference_fp32_vs_fp64"), "sci1")
M("TbTiledOverSdpaFb", X("a/b", a=C(BE, "forward_backward_mean_ms", L="8192", dtype="float16", impl="tiled"),
                         b=C(BE, "forward_backward_mean_ms", L="8192", dtype="float16", impl="sdpa_default")), "f0")
M("TbDenseOverSdpaMem", X("a/b", a=C(BE, "forward_backward_peak_allocated_MiB", L="8192", dtype="float16", impl="dense"),
                          b=C(BE, "forward_backward_peak_allocated_MiB", L="8192", dtype="float16", impl="sdpa_default")), "f0")
IS = T2 + "tables/partA_intermediate_storage.csv"
M("TbScoreBytesEight", C(IS, "dense_scores_plus_probs_bytes", L="8192", dtype="float16"), "int")
M("TbTileBytes", C(IS, "tiled_tile_scores_bytes", L="8192", dtype="float16"), "int")
M("TbCausalMax", C(T2 + "tables/partA_causality.csv", "max_abs_change_at_or_before_i0", dtype="float16", impl="tiled"), "f1")
M("TbAWarm", J(T2 + "config.json", "A_WARMUP"), "int")
M("TbAReps", J(T2 + "config.json", "A_REPS"), "int")

ACC = T2 + "tables/partB_accuracy.csv"
RUNS = T2 + "tables/partB_runs.csv"
CFG = {  # config -> (macro key, trained cell)
    "dense_mixed_K4": ("DenseMixK", "K4_mixed"), "dense_mixed_K8": ("DenseMixKe", "K8_mixed"),
    "dense_mixed_K16": ("DenseMix", "K16_mixed"), "dense_near_K16": ("DenseNear", "K16_near"),
    "window_near_K4": ("WinNearK", "K4_near"), "window_near_K8": ("WinNearKe", "K8_near"),
    "window_near_K16": ("WinNear", "K16_near"), "window_mixed_K16": ("WinMix", "K16_mixed"),
    "linear_mixed_K4": ("LinK", "K4_mixed"), "linear_mixed_K8": ("LinKe", "K8_mixed"), "linear_mixed_K16": ("Lin", "K16_mixed"),
    "dilated_mixed_K4": ("DilK", "K4_mixed"), "dilated_mixed_K16": ("Dil", "K16_mixed"),
    "b3_hybrid_l1w16_mixed_K16": ("Hyb", "K16_mixed"),
}
for cfg, (k, cell) in CFG.items():
    K = cell.split("_")[0]
    for reg in ["near", "far", "mixed"]:
        R = reg.capitalize()
        M(f"TbAcc{k}{R}", C(ACC, f"{K}_{reg}", 0, config=cfg), "f3")
        M(f"TbSd{k}{R}", C(ACC, f"{K}_{reg}", 1, config=cfg), "f3")
for cfg in ["dense_mixed_K16", "window_near_K16"]:
    k = CFG[cfg][0]
    for reg in ["near", "far", "mixed"]:
        for KK, kw in [("K4", "Kf"), ("K8", "Ke")]:
            M(f"TbAcc{k}{reg.capitalize()}{kw}", C(ACC, f"{KK}_{reg}", 0, config=cfg), "f3")
for KK, kw in [("K4", "Kf"), ("K8", "Ke")]:
    M(f"TbAccLinMixed{kw}", C(ACC, f"{KK}_mixed", 0, config="linear_mixed_K16"), "f3")
    M(f"TbAccHybMixed{kw}", C(ACC, f"{KK}_mixed", 0, config="b3_hybrid_l1w16_mixed_K16"), "f3")
for s in ["6304", "6305", "6306"]:
    sw = {"6304": "A", "6305": "B", "6306": "C"}[s]
    for run, k in [("linear_mixed_K16", "Lin"), ("b3_hybrid_l1w16_mixed_K16", "Hyb"), ("window_mixed_K16", "WinMix"), ("dilated_mixed_K4", "DilK")]:
        M(f"TbDev{k}{sw}", C(RUNS, "final_dev_acc_trained_cell", name=f"{run}_s{s}"), "f3")
        M(f"TbTest{k}{sw}", J(T2 + f"partB/runs/{run}_s{s}/test_summary.json", run.split("_")[-1] + "/mixed", "acc"), "f3")
for n, k in [("linear_mixed_K16_s6305", "LinB"), ("linear_mixed_K16_s6306", "LinC")]:
    d2(f"escape_step_{n}", f"TbEscape{k}", "int")
for n, k in [("linear_mixed_K16_s6304", "LinA"), ("b3_hybrid_l1w16_mixed_K16_s6304", "HybA"),
             ("b3_hybrid_l1w16_mixed_K16_s6305", "HybB"), ("b3_hybrid_l1w16_mixed_K16_s6306", "HybC")]:
    d2(f"final_loss_{n}", f"TbLoss{k}", "f2")
d2("ln16", "TbLnSixteen", "f2")
for k, name, code in [("b3_n_pass", "TbBthreePass", "int"), ("b3_test_K16mixed_seeds_min", "TbBthreeMin", "f3"),
                      ("b3_test_K16mixed_seeds_max", "TbBthreeMax", "f3"), ("b3_dev2000_max", "TbBthreeDevTwoK", "f3"),
                      ("b3_far_mean", "TbBthreeFar", "f3"), ("b3_bin_range", "TbBthreeBinRange", "f3"),
                      ("kv_K_err_ratio_mean", "TcKErrRatio", "f1"), ("kv_K_topmed_max", "TcKTopMedMax", "f0"),
                      ("kv_K_topmed_median", "TcKTopMedMedian", "f1"), ("kv_V_topmed_median", "TcVTopMedMedian", "f1"),
                      ("kv_V_topmed_max", "TcVTopMedMax", "f1"), ("kv_layers", "TcLayers", "int")]:
    d2(k, name, code)
RS = T2 + "tables/partB_resources.csv"
for arch, k in [("dense", "Dense"), ("window", "Win"), ("dilated", "Dil"), ("linear", "Lin"), ("hybrid_l1w16", "Hyb")]:
    M(f"TbPairs{k}", C(RS, "softmax_pairs_per_layer_T256", arch=arch), "int")
    M(f"TbState{k}", C(RS, "state_bytes_per_layer_fp32", arch=arch), "int")
    M(f"TbMsUpd{k}", C(RS, "measured_ms_per_update", arch=arch), "f1")
    M(f"TbTrainPeak{k}", C(RS, "measured_train_peak_MiB", arch=arch), "int")
M("TbParams", C(RS, "params", arch="dense"), "int")
M("TbDensePairs", C(RS, "dense_causal_pairs_per_layer", arch="dense"), "int")
BB = T2 + "tables/partB_bootstrap.csv"
for comp, cell, k in [("window_mixed_K16 - dense_mixed_K16 [window_test]", "K16/mixed", "WinTest"),
                      ("linear_mixed_K16 - dense_mixed_K16", "K16/mixed", "LinDense"),
                      ("dilated_mixed_K16 - window_mixed_K16", "K16/mixed", "DilWin"),
                      ("b3_hybrid_l1w16_mixed_K16 - linear_mixed_K16", "K16/mixed", "HybLin"),
                      ("window_near_K16 - dense_near_K16", "K16/near", "WinNearDense")]:
    for col, suf in [("diff_acc_pp", ""), ("ci95_lo_pp", "Lo"), ("ci95_hi_pp", "Hi")]:
        M(f"TbBs{k}{suf}", C(BB, col, comparison=comp, test_cell=cell), "s1")
MC = T2 + "tables/partB_mask_controls.csv"
M("TbIsoMix", C(MC, "K16_mixed", 0, model="dense_mixed_K16", test_time_attention="window_test"), "f3")
M("TbIsoFar", C(MC, "K16_far", 0, model="dense_mixed_K16", test_time_attention="window_test"), "f3")
M("TbIsoNear", C(MC, "K16_near", 0, model="dense_mixed_K16", test_time_attention="window_test"), "f3")
M("TbTopkMix", C(MC, "K16_mixed", 0, model="dense_mixed_K16", test_time_attention="topk:8"), "f3")
M("TbReachMix", C(T2 + "tables/partB_reachability.csv", "K16/mixed reachable", arch="window"), "f3")
DB = T2 + "tables/partB_distance_bins.csv"
M("TbWinMixNearBin", C(DB, "[0,32)", 0, config="window_mixed_K16"), "f3")
M("TbWinMixMidBin", C(DB, "[32,64)", 0, config="window_mixed_K16"), "f3")
M("TbWinNearMidBin", C(DB, "[32,64)", 0, config="window_near_K16"), "f3")
M("TbBthreeSelOne", J(T2 + "partB/b3_selection.json", "candidates", 0, "dev_acc_mixed_K16_final"), "f3")
M("TbBthreeSelTwo", J(T2 + "partB/b3_selection.json", "candidates", 1, "dev_acc_mixed_K16_final"), "f3")
M("TbBthreeStateDiff", X("(a-b)/b", a=C(RS, "state_bytes_per_layer_fp32", arch="hybrid_l1w16"), b=C(RS, "state_bytes_per_layer_fp32", arch="linear")), "spp2")

CM_ = T2 + "tables/partC_main.csv"
POL = {"fp16_full": "Full", "evict_sink_recent": "Sink", "evict_question": "Quest", "int4_tokenwise": "Tok",
       "int4_kivi": "Kivi", "hybrid_int2": "Hyb"}
for p, k in POL.items():
    M(f"TcAcc{k}", C(CM_, "accuracy", policy=p), "pp1")
    M(f"TcCorrect{k}", X("round(a*b)", a=C(CM_, "accuracy", policy=p), b=C(CM_, "n", policy=p)), "int")
    M(f"TcNLL{k}", C(CM_, "answer_nll", policy=p), "f4" if ev(C(CM_, "answer_nll", policy=p)) < 0.1 else "f2")
    M(f"TcKLf{k}", C(CM_, "kl_first_token", policy=p), "f4" if ev(C(CM_, "kl_first_token", policy=p)) < 0.1 else "f2")
    M(f"TcKLtf{k}", C(CM_, "kl_teacher_forced", policy=p), "f4" if ev(C(CM_, "kl_teacher_forced", policy=p)) < 0.1 else "f2")
    M(f"TcFrac{k}", C(CM_, "frac_of_fp16_mean", policy=p), "pp1")
    M(f"TcOver{k}", C(CM_, "max_bytes_over_budget", policy=p), "int")
    if p in ("evict_sink_recent", "evict_question", "hybrid_int2"):
        M(f"TcEvid{k}", C(CM_, "evidence_retained", policy=p), "pp1")
    if p in ("int4_tokenwise", "int4_kivi", "hybrid_int2"):
        M(f"TcErrK{k}", C(CM_, "recon_err_k", policy=p), "f3")
        M(f"TcErrV{k}", C(CM_, "recon_err_v", policy=p), "f3")
M("TcN", C(CM_, "n", policy="fp16_full"), "int")
M("TcBudgetMB", C(CM_, "budget_bytes_mean", policy="fp16_full"), "mb1")
M("TcFullMB", C(CM_, "context_bytes_mean", policy="fp16_full"), "mb1")
CB = T2 + "tables/partC_bootstrap.csv"
for comp, k in [("evict_question - evict_sink_recent", "QuestSink"), ("int4_kivi - int4_tokenwise", "KiviTok"),
                ("hybrid_int2 - evict_question", "HybQuest"), ("hybrid_int2 - int4_kivi", "HybKivi"),
                ("int4_kivi - evict_question", "KiviQuest"), ("hybrid_int2 - fp16_full", "HybFull")]:
    for col, suf in [("diff", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
        M(f"TcBsAcc{k}{suf}", C(CB, col, comparison=comp, metric="accuracy (pp)"), "s1")
        v = ev(C(CB, "diff", comparison=comp, metric="answer NLL"))
        M(f"TcBsNLL{k}{suf}", C(CB, col, comparison=comp, metric="answer NLL"), "s2" if abs(v) >= 0.1 else "s4")
SY = T2 + "tables/partC_systems.csv"
for p, k in POL.items():
    for L, lw in [("2048", "Two"), ("4096", "Four")]:
        s = lambda col: C(SY, col, policy=p, target_tokens=L)
        M(f"TcScore{k}{lw}", s("score_ms"), "f1")
        M(f"TcCompress{k}{lw}", s("compress_ms"), "f1")
        M(f"TcDecode{k}{lw}", s("decode_ms_per_token"), "f1")
        M(f"TcPacked{k}{lw}", s("packed_context_bytes"), "mb1")
        M(f"TcWork{k}{lw}", s("working_cache_tensor_bytes_end"), "mb1")
        M(f"TcPeak{k}{lw}", s("peak_allocated_MiB"), "int")
M("TcPrefillTwo", C(SY, "prefill_shared_ms", policy="fp16_full", target_tokens="2048"), "f0")
M("TcPrefillFour", C(SY, "prefill_shared_ms", policy="fp16_full", target_tokens="4096"), "f0")
M("TcPrefillPeakFour", C(SY, "prefill_peak_allocated_MiB", policy="fp16_full", target_tokens="4096"), "int")
CD = T2 + "tables/partC_codec.csv"
for case, L, bt, pre, k in [("KV-2048-start-0-00", "2633", "1", "direct batch", "TwoOne"), ("KV-2048-start-0-00", "2633", "8", "direct batch", "TwoEight"),
                            ("KV-4096-start-0-00", "5217", "1", "direct batch", "FourOne"), ("KV-4096-start-0-00", "5217", "8", "replicated batch-1", "FourEight")]:
    for lay, lk in [("kivi_int4", "Kivi"), ("tokenwise_int4", "Tok"), ("kivi_int2", "Two")]:
        s = lambda col: C(CD, col, case=case, batch=bt, prefill=pre, layout=lay)
        M(f"TcPack{lk}{k}", s("pack_ms"), "f1")
        M(f"TcUnpack{lk}{k}", s("unpack_dequant_ms"), "f1")
        M(f"TcStepFp{lk}{k}", s("decode_step_fp16_ms"), "f1")
        M(f"TcStepUn{lk}{k}", s("decode_step_with_unpack_ms"), "f1")
        M(f"TcSlow{lk}{k}", s("slowdown"), "f2")
        M(f"TcSer{lk}{k}", s("serialized_bytes"), "mb1")
        M(f"TcFpBytes{lk}{k}", s("fp16_cache_bytes"), "mb1")
    M(f"TcCtx{k}", C(CD, "context_len", case=case, batch=bt, prefill=pre, layout="kivi_int4"), "int")
BD = T2 + "tables/partC_breakdown.csv"
for lv, lk in [("start", "Start"), ("middle", "Mid"), ("end", "End")]:
    M(f"TcSinkPos{lk}", C(BD, "evict_sink_recent", factor="position", level=lv, metric="correct"), "pp1")
    M(f"TcSinkEvid{lk}", C(BD, "evict_sink_recent", factor="position", level=lv, metric="evidence_retained_frac"), "pp1")
for L, lw in [("2048", "Two"), ("4096", "Four")]:
    M(f"TcCtxMean{lw}", CM(T2 + "tables/partC_by_cell.csv", "context_tokens_mean", {"target_tokens": L, "position": "middle", "distractors": "0"}), "int")
C1 = T2 + "tables/partC_c1_validation.csv"
M("TcCOneMaxKL", C(C1, "full_vs_split_max_kl", id="KV-2048-start-0-00"), "sci1")

# ----------------------------------------------------------------------------------- Task 3
CH = T3 + "tables/sampler_chi2.csv"
for smp, g, k in [("correct", "2", "CorTwo"), ("correct", "4", "CorFour"), ("negative_residual_is_p", "2", "NegRes"),
                  ("negative_no_target_rollback", "2", "NegRoll")]:
    M(f"TcChi{k}", C(CH, "chi2", sampler=smp, gamma=g), "f1" if ev(C(CH, "chi2", sampler=smp, gamma=g)) < 1000 else "int")
    M(f"TcChiP{k}", C(CH, "p_value", sampler=smp, gamma=g), "f4" if ev(C(CH, "p_value", sampler=smp, gamma=g)) > 0 else "raw")
M("TcChiDof", C(CH, "dof", sampler="correct", gamma="2"), "int")
M("TcChiN", C(CH, "n", sampler="correct", gamma="2"), "int")
M("TcChiMinExp", C(CH, "min_expected", sampler="correct", gamma="2"), "f0")
EN = T3 + "tables/sampler_exact_enumeration.csv"
for g, L, k in [("2", "3", "TwoThree"), ("4", "3", "FourThree"), ("2", "5", "TwoFive"), ("4", "5", "FourFive")]:
    M(f"TcEnum{k}", C(EN, "max_abs_diff", sampler="correct", gamma=g, length=L), "sci1")
    M(f"TcEnumNeg{k}", C(EN, "max_abs_diff", sampler="negative_residual_is_p", gamma=g, length=L), "f3")
    M(f"TcEnumBranch{k}", C(EN, "n_branches", sampler="correct", gamma=g, length=L), "int")
ES = T3 + "tables/sampler_chi2_extra_seeds.csv"
M("TcPooledP", C(ES, "p_value", seed="pooled"), "f2")
M("TcPooledN", C(ES, "n", seed="pooled"), "int")
M("TcKSP", J(T3 + "checks/markov_chi2_extra_seeds.json", "summary", "ks_uniform_p"), "f2")
M("TcExtraRejected", J(T3 + "checks/markov_chi2_extra_seeds.json", "summary", "rejected_at_0.01"), "int")
DR = T3 + "tables/distill_runs.csv"
DC = T3 + "tables/distill_cost.csv"
RUNM = {"offpolicy_s6304": "OffA", "offpolicy_s6305": "OffB", "onpolicy_s6304": "OnA", "onpolicy_s6305": "OnB"}
for r, k in RUNM.items():
    M(f"TcUpd{k}", C(DR, "updates", run=r), "int")
    M(f"TcSkip{k}", C(DR, "skipped", run=r), "int")
    M(f"TcEffUpd{k}", X("a-b", a=C(DR, "updates", run=r), b=C(DR, "skipped", run=r)), "int")
    M(f"TcPres{k}", C(DR, "presentations", run=r), "int")
    M(f"TcWall{k}", C(DC, "run_wall_s", run=r), "f0")
    M(f"TcRoll{k}", C(DC, "student_rollout_s", run=r), "f0")
    M(f"TcTotal{k}", C(DC, "total_s (wall + pool + merge)", run=r), "f0")
    M(f"TcScoreT{k}", C(DC, "teacher_scoring_s", run=r), "f0")
    M(f"TcFwdBwd{k}", C(DC, "student_fwd_bwd_s", run=r), "f0")
    M(f"TcPeakT{k}", C(DR, "peak_MiB", run=r), "int")
    M(f"TcDevKL{k}", C(T3 + "tables/checkpoint_selection.csv", "dev_fkl", run=r, update="157"), "f3")
    M(f"TcMergeMax{k}", C(T3 + "tables/merge_check.csv", "max_abs_logit_diff", run=r), "f2")
    M(f"TcMergeAgree{k}", C(T3 + "tables/merge_check.csv", "argmax_agreement", run=r), "pp1")
    M(f"TcMergeKL{k}", C(T3 + "tables/merge_check.csv", "mean_kl", run=r), "sci1")
M("TcPoolS", C(DC, "teacher_pool_generation_s (shared, full)", run="offpolicy_s6304"), "f0")
M("TcAdapterParams", C(DR, "adapter_params", run="offpolicy_s6304"), "int")
M("TcBackboneParams", C(DR, "backbone_params", run="offpolicy_s6304"), "int")
M("TcScoredMath", C(DR, "scored_math", run="offpolicy_s6304"), "int")
M("TcScoredShort", C(DR, "scored_short", run="offpolicy_s6304"), "int")
TP = T3 + "distill/teacher_pool_cost.json"
M("TcPoolResp", J(TP, "responses"), "int")
M("TcPoolDistinct", J(TP, "distinct_sequences_short"), "int")
d3("onoff_run_wall_ratio", "TcOnOffWall", "f1")
d3("onoff_total_ratio", "TcOnOffTotal", "f1")
SC = T3 + "tables/spec_costs.csv"
for L, lw in [("128", "A"), ("256", "B"), ("512", "C")]:
    M(f"TcCost{lw}", C(SC, "c", context_len=L), "f3")
    M(f"TcTgtStep{lw}", C(SC, "target_step_ms", context_len=L), "f1")
    M(f"TcDftStep{lw}", C(SC, "draft_step_ms", context_len=L), "f1")
    M(f"TcVTwo{lw}", C(SC, "v_g2", context_len=L), "f3")
    M(f"TcVFour{lw}", C(SC, "v_g4", context_len=L), "f3")
M("TcSPerfTwo", X("3/(2*c+v)", c=C(SC, "c", context_len="128"), v=C(SC, "v_g2", context_len="128")), "f2")
M("TcSPerfFour", X("5/(4*c+v)", c=C(SC, "c", context_len="128"), v=C(SC, "v_g4", context_len="128")), "f2")
SM = T3 + "tables/spec_speedup_model.csv"
M("TcBreakTwo", C(SM, "break_even_alpha", draft="original", gamma="2"), "f3")
M("TcBreakFour", C(SM, "break_even_alpha", draft="original", gamma="4"), "f3")
SP = T3 + "tables/spec_main.csv"
SB = T3 + "tables/spec_bootstrap.csv"
DRAFTS = {"original": "Orig", "offpolicy_s6304": "OffA", "offpolicy_s6305": "OffB", "onpolicy_s6304": "OnA", "onpolicy_s6305": "OnB"}
for dname, k in DRAFTS.items():
    for g, gw in [("2", "Two"), ("4", "Four")]:
        s = lambda col: C(SP, col, draft=dname, gamma=g)
        M(f"TcAlpha{k}{gw}", s("accepted/examined"), "f3")
        M(f"TcAccProp{k}{gw}", s("accepted/proposed"), "f3")
        M(f"TcPrefix{k}{gw}", s("mean_accepted_prefix"), "f2")
        M(f"TcTPass{k}{gw}", s("target_passes/token"), "f3")
        M(f"TcDPass{k}{gw}", s("draft_passes/token"), "f2")
        M(f"TcS{k}{gw}", s("measured_S_per_token"), "f3")
        M(f"TcWallR{k}{gw}", s("wall_ratio_unnormalised"), "f3")
        M(f"TcSpecPeak{k}{gw}", s("spec_peak_MiB"), "int")
        M(f"TcEos{k}{gw}", s("eos_rate"), "pp1")
        M(f"TcPred{k}{gw}", C(SM, "predicted_S", draft=dname, gamma=g), "f3")
        M(f"TcDecS{k}{gw}", C(SM, "measured_decode_S_per_token", draft=dname, gamma=g), "f3")
        lab = f"{dname}: per-token speedup vs same-session target-only"
        M(f"TcSLo{k}{gw}", C(SB, "ci95_lo", comparison=lab, gamma=g), "f3")
        M(f"TcSHi{k}{gw}", C(SB, "ci95_hi", comparison=lab, gamma=g), "f3")
M("TcTgtPeak", C(SP, "target_peak_MiB", draft="original", gamma="2"), "int")
for g, gw in [("2", "Two"), ("4", "Four")]:
    for c1, c2, k in [("onpolicy_s6304", "offpolicy_s6304", "OnOffA"), ("onpolicy_s6305", "offpolicy_s6305", "OnOffB")]:
        lab = f"{c1} - {c2}: per-token speedup (each vs its same-session target-only)"
        for col, suf in [("estimate", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
            M(f"TcDS{k}{gw}{suf}", C(SB, col, comparison=lab, gamma=g), "s3")
        lab = f"{c1} - {c2}: accepted/examined"
        for col, suf in [("estimate", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
            M(f"TcDA{k}{gw}{suf}", C(SB, col, comparison=lab, gamma=g), "s3")
    for d in ["offpolicy_s6304", "offpolicy_s6305", "onpolicy_s6304", "onpolicy_s6305"]:
        lab = f"{d} - original: accepted/examined"
        for col, suf in [("estimate", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
            M(f"TcDAOrig{DRAFTS[d]}{gw}{suf}", C(SB, col, comparison=lab, gamma=g), "s3")
for k, name, code in [("alpha_min_g2", "TcAlphaMinTwo", "f3"), ("alpha_max_g2", "TcAlphaMaxTwo", "f3"),
                      ("alpha_min_g4", "TcAlphaMinFour", "f3"), ("alpha_max_g4", "TcAlphaMaxFour", "f3"),
                      ("S_min_g2", "TcSMinTwo", "f3"), ("S_max_g2", "TcSMaxTwo", "f3"),
                      ("S_min_g4", "TcSMinFour", "f3"), ("S_max_g4", "TcSMaxFour", "f3"),
                      ("c_min", "TcCMin", "f2"), ("c_max", "TcCMax", "f2"),
                      ("draft_share_min_g2", "TcDraftShareMinTwo", "pp0"), ("draft_share_max_g4", "TcDraftShareMaxFour", "pp0"),
                      ("draft_share_min_g4", "TcDraftShareMinFour", "pp0"), ("draft_share_max_g2", "TcDraftShareMaxTwo", "pp0")]:
    d3(k, name, code)
RB = T3 + "tables/spec_round_breakdown.csv"
for g, gw in [("2", "Two"), ("4", "Four")]:
    for col, k in [("draft_ms/token", "Draft"), ("verify_ms/token", "Verify"), ("prefill_ms/token", "Prefill"),
                   ("accept_ms/token", "Accept"), ("cache_ms/token", "Cache"), ("host_ms/token", "Host"), ("target_only_ms/token", "TgtOnly")]:
        M(f"TcRb{k}{gw}", C(RB, col, draft="original", gamma=g), "f2" if ev(C(RB, col, draft="original", gamma=g)) < 1 else "f1")
UM = T3 + "tables/spec_unmerged.csv"
M("TcUnmergedStep", C(UM, "unmerged_draft_step_ms", context_len="128"), "f1")
M("TcMergedStep", C(UM, "merged_draft_step_ms", context_len="128"), "f1")
F64 = T3 + "tables/spec_fixed64.csv"
M("TcFixUnmergedFour", C(F64, "measured_S_per_token", draft="offpolicy_s6304_unmerged", gamma="4"), "f3")
M("TcFixOrigTwo", C(F64, "measured_S_per_token", draft="original", gamma="2"), "f3")
M("TcFixOrigFour", C(F64, "measured_S_per_token", draft="original", gamma="4"), "f3")
WL = T3 + "tables/spec_by_workload.csv"
for w, wk in [("math", "Math"), ("familiar", "Fam"), ("shifted", "Shift")]:
    for g, gw in [("2", "Two"), ("4", "Four")]:
        M(f"TcWlS{wk}{gw}", C(WL, "measured_S_per_token", draft="original", gamma=g, workload=w), "f3")
        M(f"TcWlDecS{wk}{gw}", C(WL, "measured_S_per_token", draft="offpolicy_s6304", gamma=g, workload=w), "f3")
        M(f"TcWlAlpha{wk}{gw}", C(WL, "accepted/examined", draft="original", gamma=g, workload=w), "f3")
        M(f"TcWlOut{wk}{gw}", C(WL, "mean_output_tokens", draft="original", gamma=g, workload=w), "f1")
EV = T3 + "tables/expected_vs_measured.csv"
for w, wk in [("math", "Math"), ("familiar", "Fam"), ("shifted", "Shift")]:
    for dname, k in DRAFTS.items():
        M(f"TcExp{k}{wk}", C(EV, "expected_accept_teacher_bank", draft=dname, gamma="4", workload=w), "f3")
        M(f"TcMeas{k}{wk}Four", C(EV, "accepted/examined", draft=dname, gamma="4", workload=w), "f3")
        M(f"TcMeas{k}{wk}Two", C(EV, "accepted/examined", draft=dname, gamma="2", workload=w), "f3")
AM = T3 + "tables/align_main.csv"
for bank, bk in [("teacher", "Tea"), ("original_draft", "Odr"), ("exact_spec_original_gamma4", "Exs")]:
    for dname, k in DRAFTS.items():
        for pos, pk in [("1-64", "S"), ("65-192", "L")]:
            for met in ["tv", "fkl", "rkl", "exp_accept", "greedy_agree"]:
                mk = {"tv": "Tv", "fkl": "Fkl", "rkl": "Rkl", "exp_accept": "Ea", "greedy_agree": "Ga"}[met]
                M(f"TcAl{mk}{bk}{k}{pk}", C(AM, met, bank=bank, draft=dname, positions=pos), "f3")
for dname, k in list(DRAFTS.items())[1:]:
    for pos, pk in [("1-64", "S"), ("65-192", "L")]:
        M(f"TcAlTvOwn{k}{pk}", C(AM, "tv", bank=f"student_{dname}", draft=dname, positions=pos), "f3")
ABS = T3 + "tables/align_bootstrap.csv"
for bank, bk in [("teacher", "Tea"), ("original_draft", "Odr"), ("exact_spec_original_gamma4", "Exs")]:
    for pos, pk in [("1-64", "S"), ("65-192", "L")]:
        for comp, ck in [("offpolicy - onpolicy", "OffOn"), ("offpolicy - original", "OffOrig"), ("onpolicy - original", "OnOrig")]:
            for met, mk in [("tv", "Tv"), ("rkl", "Rkl"), ("fkl", "Fkl")]:
                sel = dict(bank=bank, positions=pos, workload="all", comparison=comp, metric=met)
                try:
                    ev(CM(ABS, "estimate", sel))
                except KeyError:
                    continue
                for col, suf in [("estimate", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
                    M(f"TcAb{mk}{ck}{bk}{pk}{suf}", CM(ABS, col, sel), "s4")
# workload-split TV bootstrap on the teacher bank (positions 1-64)
for w, wk in [("math", "Math"), ("familiar", "Fam"), ("shifted", "Shift")]:
    for comp, ck in [("offpolicy - original", "OffOrig"), ("onpolicy - original", "OnOrig"), ("offpolicy - onpolicy", "OffOn")]:
        sel = dict(bank="teacher", positions="1-64", workload=w, comparison=comp, metric="tv")
        try:
            ev(CM(ABS, "estimate", sel))
        except KeyError:
            continue
        for col, suf in [("estimate", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
            M(f"TcAbTv{ck}{wk}{suf}", CM(ABS, col, sel), "s4")
XE = T3 + "tables/align_cross_eval.csv"
for bank, bk in [("student_onpolicy_s6304", "OnA"), ("student_onpolicy_s6305", "OnB"), ("student_offpolicy_s6304", "OffA"), ("student_offpolicy_s6305", "OffB")]:
    sel = dict(bank=bank, positions="1-64", workload="all", metric="tv")
    for col, suf in [("estimate", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
        M(f"TcXe{bk}{suf}", CM(XE, col, sel), "s4")
CS = T3 + "tables/align_consistency.csv"
for comp, ck in [("teacher vs exact_spec_original_gamma4", "Exs"), ("teacher vs original_draft", "Odr")]:
    for st, sk in [("mean target entropy (pos 1-64)", "Ent"), ("mean TV original draft (pos 1-64)", "Tv"), ("response length (cap 192)", "Len")]:
        M(f"TcCons{sk}{ck}", C(CS, "sign_flip_p", comparison=comp, statistic=st), "f3")
        M(f"TcConsT{sk}{ck}", C(CS, "teacher_mean", comparison=comp, statistic=st), "f3" if sk != "Len" else "f1")
        M(f"TcConsO{sk}{ck}", C(CS, "other_mean", comparison=comp, statistic=st), "f3" if sk != "Len" else "f1")
AB = T3 + "tables/align_breakdown.csv"
for w, wk in [("math", "Math"), ("familiar", "Fam"), ("shifted", "Shift")]:
    for b, bkk in [("1-16", "A"), ("17-32", "B"), ("33-64", "C"), ("65-192", "D")]:
        for dr, dk in [("original", "Orig"), ("offpolicy", "Off"), ("onpolicy", "On")]:
            M(f"TcBdTv{wk}{bkk}{dk}", C(AB, "tv", bank="teacher", workload=w, bin=b, draft=dr), "f3")
QU = T3 + "tables/quality.csv"
QM = {"target": "Tgt", "original": "Orig", "offpolicy_s6304": "OffA", "offpolicy_s6305": "OffB", "onpolicy_s6304": "OnA", "onpolicy_s6305": "OnB"}
for m, mk in QM.items():
    for w, wk in [("math", "Math"), ("familiar", "Fam"), ("shifted", "Shift")]:
        M(f"TcQ{mk}{wk}", C(QU, "accuracy", model=m, workload=w), "pp1")
        M(f"TcQTr{mk}{wk}", C(QU, "truncated", model=m, workload=w), "pp1")
        if w != "math":
            M(f"TcQGold{mk}{wk}", C(QU, "gold_contained_posthoc", model=m, workload=w), "pp1")
            M(f"TcQRel{mk}{wk}", C(QU, "relaxed_match", model=m, workload=w), "pp1")
    M(f"TcQN{mk}Math", C(QU, "responses", model=m, workload="math"), "int")
M("TcQNFam", C(QU, "responses", model="target", workload="familiar"), "int")
QB = T3 + "tables/quality_bootstrap.csv"
for w, wk in [("math", "Math"), ("familiar", "Fam"), ("shifted", "Shift")]:
    for d in ["offpolicy_s6304", "offpolicy_s6305", "onpolicy_s6304", "onpolicy_s6305"]:
        sel = dict(workload=w, comparison=f"{d} - original", metric="accuracy")
        for col, suf in [("estimate", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
            M(f"TcQb{DRAFTS[d]}{wk}{suf}", CM(QB, col, sel), "spp1")
    M(f"TcQbN{wk}", CM(QB, "prompts", dict(workload=w, comparison="offpolicy_s6304 - original", metric="accuracy")), "int")
AC = T3 + "tables/amortized_cost.csv"
M("TcBreakReqOffBFour", C(AC, "break_even_requests_vs_original", run="offpolicy_s6305", gamma="4"), "int")
M("TcSaveOffBFour", C(AC, "saving_vs_original_s/request", run="offpolicy_s6305", gamma="4"), "f3")
M("TcLossTgtOnly", C(AC, "saving_vs_target_only_s/request", run="offpolicy_s6305", gamma="4"), "f3")
M("TcTgtReqMs", C(AC, "target_only_ms/request", run="offpolicy_s6305", gamma="4"), "int")
RX = T3 + "tables/sampler_real_exactness.csv"
M("TcRealPMin", X("min(a,b,c)", a=C(RX, "spec_p", prompt_id="GSM8K-0000"), b=C(RX, "spec_p", prompt_id="GSM8K-0001"), c=C(RX, "spec_p", prompt_id="GSM8K-0002")), "f2")
RC = T3 + "tables/sampler_real_cache.csv"
M("TcSplitMax", X("max(a,b,c,d)", a=C(RC, "max_abs_logit_diff_split", check="split_prefill", prompt_id="GSM8K-0000", model="target"),
                   b=C(RC, "max_abs_logit_diff_split", check="split_prefill", prompt_id="GSM8K-0001", model="target"),
                   c=C(RC, "max_abs_logit_diff_split", check="split_prefill", prompt_id="SHORT-familiar-0000", model="target"),
                   d=C(RC, "max_abs_logit_diff_split", check="split_prefill", prompt_id="SHORT-familiar-0001", model="target")), "f3")

# required-evidence checks quoted in the main text (min/max over the listed rows)
SPEC_EDGE = X("min(qa,qb,qc,qd,qe,qf,qg)", qa=C(T3 + "tables/sampler_edge_cases.csv", "p_value", check='gamma=1'), qb=C(T3 + "tables/sampler_edge_cases.csv", "p_value", check='gamma=3'), qc=C(T3 + "tables/sampler_edge_cases.csv", "p_value", check='gamma=5'), qd=C(T3 + "tables/sampler_edge_cases.csv", "p_value", check='cap=2,gamma=4 (final-token truncation)'), qe=C(T3 + "tables/sampler_edge_cases.csv", "p_value", check='cap=4,gamma=2 (one-token rounds)'), qf=C(T3 + "tables/sampler_edge_cases.csv", "p_value", check='draft == target (fully accepted rounds, bonus path)'), qg=C(T3 + "tables/sampler_edge_cases.csv", "p_value", check='EOS symbol (sequences stop at EOS, cap 4)'))
M("TcEdgeMinP", SPEC_EDGE, "f2")
M("TcRollMax", X("max(qa,qb,qc,qd,qe,qf,qg,qh)", qa=C(RC, "max_abs_logit_diff", check="crop_refeed", prompt_id='GSM8K-0000', model='target'), qb=C(RC, "max_abs_logit_diff", check="crop_refeed", prompt_id='GSM8K-0000', model='draft'), qc=C(RC, "max_abs_logit_diff", check="crop_refeed", prompt_id='GSM8K-0001', model='target'), qd=C(RC, "max_abs_logit_diff", check="crop_refeed", prompt_id='GSM8K-0001', model='draft'), qe=C(RC, "max_abs_logit_diff", check="crop_refeed", prompt_id='SHORT-familiar-0000', model='target'), qf=C(RC, "max_abs_logit_diff", check="crop_refeed", prompt_id='SHORT-familiar-0000', model='draft'), qg=C(RC, "max_abs_logit_diff", check="crop_refeed", prompt_id='SHORT-familiar-0001', model='target'), qh=C(RC, "max_abs_logit_diff", check="crop_refeed", prompt_id='SHORT-familiar-0001', model='draft')), "f2")
M("TcEosMin", X("min(qa,qb,qc,qd,qe,qf,qg,qh,qi,qj)", qa=C(SP, "eos_rate", draft='original', gamma='2'), qb=C(SP, "eos_rate", draft='original', gamma='4'), qc=C(SP, "eos_rate", draft='offpolicy_s6304', gamma='2'), qd=C(SP, "eos_rate", draft='offpolicy_s6304', gamma='4'), qe=C(SP, "eos_rate", draft='offpolicy_s6305', gamma='2'), qf=C(SP, "eos_rate", draft='offpolicy_s6305', gamma='4'), qg=C(SP, "eos_rate", draft='onpolicy_s6304', gamma='2'), qh=C(SP, "eos_rate", draft='onpolicy_s6304', gamma='4'), qi=C(SP, "eos_rate", draft='onpolicy_s6305', gamma='2'), qj=C(SP, "eos_rate", draft='onpolicy_s6305', gamma='4')), "pp0")
M("TcEosMax", X("max(qa,qb,qc,qd,qe,qf,qg,qh,qi,qj)", qa=C(SP, "eos_rate", draft='original', gamma='2'), qb=C(SP, "eos_rate", draft='original', gamma='4'), qc=C(SP, "eos_rate", draft='offpolicy_s6304', gamma='2'), qd=C(SP, "eos_rate", draft='offpolicy_s6304', gamma='4'), qe=C(SP, "eos_rate", draft='offpolicy_s6305', gamma='2'), qf=C(SP, "eos_rate", draft='offpolicy_s6305', gamma='4'), qg=C(SP, "eos_rate", draft='onpolicy_s6304', gamma='2'), qh=C(SP, "eos_rate", draft='onpolicy_s6304', gamma='4'), qi=C(SP, "eos_rate", draft='onpolicy_s6305', gamma='2'), qj=C(SP, "eos_rate", draft='onpolicy_s6305', gamma='4')), "pp0")
M("TcMergeMaxAll", X("max(qa,qb,qc,qd)", qa=C(T3 + "tables/merge_check.csv", "max_abs_logit_diff", run='offpolicy_s6304'), qb=C(T3 + "tables/merge_check.csv", "max_abs_logit_diff", run='offpolicy_s6305'), qc=C(T3 + "tables/merge_check.csv", "max_abs_logit_diff", run='onpolicy_s6304'), qd=C(T3 + "tables/merge_check.csv", "max_abs_logit_diff", run='onpolicy_s6305')), "f2")
M("TcMergeAgreeMin", X("min(qa,qb,qc,qd)", qa=C(T3 + "tables/merge_check.csv", "argmax_agreement", run='offpolicy_s6304'), qb=C(T3 + "tables/merge_check.csv", "argmax_agreement", run='offpolicy_s6305'), qc=C(T3 + "tables/merge_check.csv", "argmax_agreement", run='onpolicy_s6304'), qd=C(T3 + "tables/merge_check.csv", "argmax_agreement", run='onpolicy_s6305')), "pp1")

# ---------------------------------------------------------------------------------- tables
class Cell:
    def __init__(self, tmpl, parts):
        self.tmpl, self.parts = tmpl, parts

    def text(self):
        return self.tmpl.format(*[fmt(ev(s), c) for s, c in self.parts])


def cl(spec, code, tmpl="{0}"):
    return Cell(tmpl, [(spec, code)])


def ci(pt, lo, hi, code, tmpl="{0} [{1}, {2}]"):
    return Cell(tmpl, [(pt, code), (lo, code), (hi, code)])


def table(name, head, rows, foot=r"\bottomrule"):
    """head: list of raw LaTeX lines (incl. \\begin{tabular}...\\midrule). rows: list of lists of str|Cell, or raw str."""
    out, cells = [f"% AUTO-GENERATED by report/make_numbers.py ({name}); sources in tables/{name}.cells.json"], []
    out += head
    r = 0
    for row in rows:
        if isinstance(row, str):
            out.append(row)
            continue
        txt = []
        for j, c in enumerate(row):
            if isinstance(c, Cell):
                t = c.text()
                cells.append({"row": r, "col": j, "tmpl": c.tmpl, "parts": [{"spec": s, "fmt": f} for s, f in c.parts], "text": t})
                txt.append(t)
            else:
                txt.append(c)
        out.append(" & ".join(txt) + f" \\\\ %r{r}")
        r += 1
    out += [foot, r"\end{tabular}"]
    (REP / "tables").mkdir(exist_ok=True)
    (REP / "tables" / f"{name}.tex").write_text("\n".join(out) + "\n", encoding="utf8")
    (REP / "tables" / f"{name}.cells.json").write_text(json.dumps(cells, indent=1), encoding="utf8")


def pplc(c, col):
    s = C(SUM, col, condition=c)
    return cl(s, ppl_code(ev(s)))


# Table: Task 1 summary of all conditions
LAB = {
    "fp16": "FP16 reference", "p1_mag_s25": "P1 magnitude 25\\%", "p1_mag_s50": "P1 magnitude 50\\%", "p1_mag_s75": "P1 magnitude 75\\%",
    "p2_wanda_s25": "P2 Wanda 25\\%", "p2_wanda_s50": "P2 Wanda 50\\%", "p2_wanda_s75": "P2 Wanda 75\\%",
    "p3_s50": "P3 non-uniform 50\\%", "p3_s75": "P3 non-uniform 75\\%", "p2_wanda_2of4": "Wanda 2:4 (50\\%)",
    "q1_rtn_int8": "Q1 RTN INT8", "q1_rtn_int4": "Q1 RTN INT4", "q1_rtn_int3": "Q1 RTN INT3",
    "q2_awq_int8": "Q2 AWQ INT8", "q2_awq_int4": "Q2 AWQ INT4", "q2_awq_int3": "Q2 AWQ INT3",
    "q3_int4budget": "Q3 mixed, INT4 budget", "q3_int3budget": "Q3 mixed, INT3 budget", "q2_awq_int2_probe": "Q2 AWQ INT2 (probe)",
}
ORDER = [["fp16"], ["p1_mag_s25", "p1_mag_s50", "p1_mag_s75", "p2_wanda_s25", "p2_wanda_s50", "p2_wanda_s75", "p3_s50", "p3_s75", "p2_wanda_2of4"],
         ["q1_rtn_int8", "q1_rtn_int4", "q1_rtn_int3", "q2_awq_int8", "q2_awq_int4", "q2_awq_int3", "q3_int4budget", "q3_int3budget", "q2_awq_int2_probe"]]
SHORT = {"fp16": "FP16", "p1_mag_s25": "P1 25\\%", "p1_mag_s50": "P1 50\\%", "p1_mag_s75": "P1 75\\%",
         "p2_wanda_s25": "P2 25\\%", "p2_wanda_s50": "P2 50\\%", "p2_wanda_s75": "P2 75\\%", "p3_s50": "P3 50\\%", "p3_s75": "P3 75\\%",
         "p2_wanda_2of4": "2:4 50\\%", "q1_rtn_int8": "Q1 INT8", "q1_rtn_int4": "Q1 INT4", "q1_rtn_int3": "Q1 INT3",
         "q2_awq_int8": "Q2 INT8", "q2_awq_int4": "Q2 INT4", "q2_awq_int3": "Q2 INT3", "q3_int4budget": "Q3 @INT4", "q3_int3budget": "Q3 @INT3",
         "q2_awq_int2_probe": "Q2 INT2$^\\ast$"}


def sumcells(c):
    s = lambda col: C(SUM, col, condition=c)
    bits = "16" if c == "fp16" else cl(s("effective_bits_incl_meta"), "f2")
    n = ev(s("hs_n"))
    dhs = "--" if c == "fp16" else cl(s("d_hs_acc_norm_pp_paired"), "s1", "{0}" + (r"$^\dagger$" if n == 2000 else ""))
    return [SHORT[c], bits, pplc(c, "wiki_ppl"), pplc(c, "c4_ppl"), cl(s("hs_acc_norm"), "pp1") if n == 2000 else "--", cl(s("hs512_acc_norm"), "pp1"), dhs]


left = ["fp16"] + ORDER[1]
right = ORDER[2]
rows = []
for i in range(len(left)):
    r = sumcells(left[i]) + (sumcells(right[i]) if i < len(right) else [""] * 7)
    rows.append(r)
table("t1_summary", [r"\begin{tabular}{@{}lrrrrrr@{\hspace{10pt}}lrrrrrr@{}}", r"\toprule",
                     r" & Bits & Wiki & C4 & \multicolumn{2}{c}{acc\_n (\%)} & $\Delta$ & & Bits & Wiki & C4 & \multicolumn{2}{c}{acc\_n (\%)} & $\Delta$ \\",
                     r"\cmidrule(lr){5-6}\cmidrule(lr){12-13}",
                     r"Pruning & /w & PPL & PPL & 2000 & 512 & pp & Quantization & /w & PPL & PPL & 2000 & 512 & pp \\", r"\midrule"], rows)

# Table: Task 1 paired bootstrap CIs and calibration carry-over
rows = []
CIORDER = [("p2_wanda_s50 - p1_mag_s50", "P2 $-$ P1, 50\\%"), ("p2_wanda_s75 - p1_mag_s75", "P2 $-$ P1, 75\\%"),
           ("p3_s50 - p2_wanda_s50", "P3 $-$ P2, 50\\%"), ("p3_s75 - p2_wanda_s75", "P3 $-$ P2, 75\\%"),
           ("p2_wanda_2of4 - p2_wanda_s50", "2:4 $-$ unstruct., 50\\%"),
           ("q2_awq_int4 - q1_rtn_int4", "Q2 $-$ Q1, INT4"), ("q2_awq_int3 - q1_rtn_int3", "Q2 $-$ Q1, INT3"),
           ("q3_int4budget - q2_awq_int4", "Q3 $-$ Q2, INT4 bytes"), ("q3_int3budget - q2_awq_int3", "Q3 $-$ Q2, INT3 bytes")]
for comp, lab in CIORDER:
    a, b = comp.split(" - ")
    cells = []
    for suite in ["wikitext2", "c4_validation"]:
        pt = ev(J(BS, comp, suite, "point"))
        code = "sci1" if abs(pt) >= 1000 else "s2"
        cells.append(ci(J(BS, comp, suite, "point"), J(BS, comp, suite, "ci95", 0), J(BS, comp, suite, "ci95", 1), code))
    hs = Cell("{0} [{1}, {2}] ({3})", [(J(BS, comp, "hellaswag", "correct_norm", "point_pp"), "s1"),
                                       (J(BS, comp, "hellaswag", "correct_norm", "ci95_pp", 0), "s1"),
                                       (J(BS, comp, "hellaswag", "correct_norm", "ci95_pp", 1), "s1"),
                                       (J(BS, comp, "hellaswag", "n_examples"), "int")])
    dcal = cl(X("x-y", x=C(SUM, "calib_nll", condition=a), y=C(SUM, "calib_nll", condition=b)), "s3")
    ddev = cl(X("x-y", x=C(SUM, "dev_nll", condition=a), y=C(SUM, "dev_nll", condition=b)), "s3")
    dwn = cl(J(BS, comp, "wikitext2", "nll_point"), "s3")
    rows.append([lab] + cells + [hs, dcal, ddev, dwn])
    if comp in ("p2_wanda_2of4 - p2_wanda_s50", "p3_s75 - p2_wanda_s75", "q2_awq_int3 - q1_rtn_int3"):
        rows.append(r"\midrule")
table("t1_ci", [r"\begin{tabular}{@{}lllllll@{}}", r"\toprule",
                r" & $\Delta$PPL Wiki & $\Delta$PPL C4 & $\Delta$acc\_n pp & \multicolumn{3}{c}{$\Delta$NLL (nats/token)} \\",
                r"\cmidrule(l){5-7}",
                r"Comparison & [95\% CI] & [95\% CI] & [95\% CI] ($n$) & calib & dev & Wiki \\", r"\midrule"], rows[:-1] if rows[-1] == r"\midrule" else rows)

# Table: Task 1 resources (compact, main) and full (appendix)
def res_rows(conds):
    out = []
    for c in conds:
        r = lambda col: C(RESO, col, condition=c)
        out.append([LAB[c], cl(r("packed_or_sparse_MB"), "f0"), cl(r("theoretical_storage_ratio"), "f3"),
                    cl(r("prefill_512_ms"), "f1"), cl(r("prefill_2048_ms"), "f1"), cl(r("decode64_ms_per_token"), "f2"),
                    cl(r("measured_decode_ratio"), "f3"), cl(r("eval_peak_allocated_MiB"), "int"),
                    "--" if c == "fp16" else cl(r("compress_total_s"), "f0")])
    return out
RHEAD = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & Packed & Storage & Prefill 512 & Prefill 2048 & Decode & Decode & Eval peak & Compress \\",
         r"Condition & MB & ratio & ms & ms & ms/tok & ratio & MiB & s \\", r"\midrule"]
table("t1_res", RHEAD, res_rows(["fp16", "p2_wanda_s50", "p3_s50", "p2_wanda_2of4", "q1_rtn_int4", "q2_awq_int4", "q3_int4budget"]))
table("t1_res_full", RHEAD, res_rows([c for g in ORDER for c in g if c != "q2_awq_int2_probe"]))

# Table: Task 1 P3 selection grid (appendix)
sel = ev(J(SEL, "runs"))
rows = []
for tgt in [0.5, 0.75]:
    for sens, slab in [("uniform", "uniform"), ("owl", "OWL ratio"), ("fisher_err", "Fisher-weighted error"), ("block_dnll", "isolated block $\\Delta$NLL")]:
        idx = [i for i, rr in enumerate(sel) if rr["target"] == tgt and rr["sensitivity"] == sens]
        cells = [cl(J(SEL, "runs", i, "dev_nll"), "f4") for i in idx]
        if sens == "uniform":
            cells = cells * 1 + ["", "", ""]
        rows.append([f"{int(tgt*100)}\\%", slab] + cells)
    if tgt == 0.5:
        rows.append(r"\midrule")
table("t1_p3grid", [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
                    r"Target & Sensitivity & $\lambda{=}0.04$ & $0.08$ & $0.12$ & $0.16$ \\", r"\midrule"], rows)
QS = T1 + "selection/q3_selection.json"
qsel = ev(J(QS, "runs"))
rows = []
for i, rr in enumerate(qsel):
    rows.append([rr["budget"].replace("budget", " budget").upper().replace(" BUDGET", " budget"), rr["sensitivity"].replace("_", "\\_"),
                 cl(J(QS, "runs", i, "eligible_bytes"), "int"), cl(J(QS, "runs", i, "budget_eligible_bytes"), "int"), cl(J(QS, "runs", i, "dev_nll"), "f4")])
table("t1_q3grid", [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
                    r"Budget & Sensitivity & Eligible bytes & Budget bytes & Dev NLL \\", r"\midrule"], rows)

# Table: Task 2 MQAR accuracy + per-seed + cost
MQ = [("dense_mixed_K4", "Dense", "mixed", "4"), ("dense_mixed_K8", "Dense", "mixed", "8"), ("dense_mixed_K16", "Dense", "mixed", "16"),
      ("dense_near_K16", "Dense", "near", "16"), ("window_near_K4", "Window $W{=}64$", "near", "4"), ("window_near_K8", "Window $W{=}64$", "near", "8"),
      ("window_near_K16", "Window $W{=}64$", "near", "16"), ("window_mixed_K16", "Window $W{=}64$", "mixed", "16"),
      ("dilated_mixed_K4", "Local+dilated", "mixed", "4"), ("dilated_mixed_K16", "Local+dilated", "mixed", "16"),
      ("linear_mixed_K4", "Linear (ELU+1)", "mixed", "4"), ("linear_mixed_K8", "Linear (ELU+1)", "mixed", "8"),
      ("linear_mixed_K16", "Linear (ELU+1)", "mixed", "16"), ("b3_hybrid_l1w16_mixed_K16", "B3 hybrid (1 local $w{=}16$)", "mixed", "16")]
ARCH = {"dense": "dense", "window": "window", "dilated": "dilated", "linear": "linear", "b3": "hybrid_l1w16"}
rows = []
for cfg, lab, reg, K in MQ:
    cells = [Cell(r"{0}\,$\pm$\,{1}", [(C(ACC, f"K{K}_{r}", 0, config=cfg), "f3"), (C(ACC, f"K{K}_{r}", 1, config=cfg), "f3")]) for r in ["near", "far", "mixed"]]
    seeds = Cell("{0}/{1}/{2}", [(J(T2 + f"partB/runs/{cfg}_s{s}/test_summary.json", f"K{K}/{reg}", "acc"), "f2") for s in (6304, 6305, 6306)])
    arch = ARCH[cfg.split("_")[0]]
    rs = lambda col: C(RS, col, arch=arch)
    rows.append([lab, f"{reg}, {K}"] + cells + [seeds, cl(rs("softmax_pairs_per_layer_T256"), "int"), cl(rs("state_bytes_per_layer_fp32"), "int"),
                 cl(rs("measured_ms_per_update"), "f1"), cl(rs("measured_train_peak_MiB"), "int")])
    if cfg in ("dense_near_K16", "window_mixed_K16", "dilated_mixed_K16", "linear_mixed_K16"):
        rows.append(r"\midrule")
table("t2_mqar", [r"\begin{tabular}{@{}llllllrrrr@{}}", r"\toprule",
                  r" & Train & \multicolumn{3}{c}{Test accuracy at trained $K$ (mean\,$\pm$\,sd, 3 seeds)} & Trained cell & Softmax & State B & Meas. & Train \\",
                  r"\cmidrule(lr){3-5}",
                  r"Attention & regime, $K$ & near & far & mixed & per seed & pairs/layer & /layer & ms/upd & MiB \\", r"\midrule"], rows)
rows = []
for arch, lab in [("dense", "Dense"), ("window", "Window $W{=}64$"), ("dilated", "Local+dilated"), ("linear", "Linear"), ("hybrid_l1w16", "B3 hybrid")]:
    s = lambda col: C(RS, col, arch=arch)
    rows.append([lab, cl(s("softmax_pairs_per_layer_T256"), "int"), cl(s("state_bytes_per_layer_fp32"), "int"),
                 cl(s("measured_ms_per_update"), "f1"), cl(s("measured_train_peak_MiB"), "int")])
table("t2_cost", [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
                  r" & Softmax pairs & State bytes & Measured & Train peak \\",
                  r"Attention & /layer & /layer (FP32) & ms/update & MiB \\", r"\midrule"], rows)

# Table: Task 2 Part C matched budget
PL = [("fp16_full", "FP16 full cache"), ("evict_sink_recent", "Evict: sink+recent"), ("evict_question", "Evict: question-aware"),
      ("int4_tokenwise", "INT4 token-wise K,V"), ("int4_kivi", "INT4 channel-K/token-V"), ("hybrid_int2", "Hybrid FP16 + INT2")]
rows = []
for p, lab in PL:
    s = lambda col: C(CM_, col, policy=p)
    def num(col):
        v = ev(s(col))
        return cl(s(col), "f4" if v < 0.1 else "f2")
    rows.append([lab, cl(s("accuracy"), "pp1"), num("answer_nll"), num("kl_first_token"), num("kl_teacher_forced"),
                 cl(s("evidence_retained"), "pp1") if p in ("evict_sink_recent", "evict_question", "hybrid_int2") else "--",
                 cl(s("frac_of_fp16_mean"), "pp1"),
                 cl(s("recon_err_k"), "f3") if p in ("int4_tokenwise", "int4_kivi", "hybrid_int2") else "--",
                 cl(s("recon_err_v"), "f3") if p in ("int4_tokenwise", "int4_kivi", "hybrid_int2") else "--"])
rows.append(r"\midrule")
for comp, lab in [("evict_question - evict_sink_recent", "Question-aware $-$ sink+recent"), ("int4_kivi - int4_tokenwise", "Channel-K $-$ token-wise INT4"),
                  ("hybrid_int2 - evict_question", "Hybrid $-$ question-aware"),
                  ("int4_kivi - evict_question", "Channel-K INT4 $-$ question-aware")]:
    a = CM(CB, "diff", dict(comparison=comp, metric="accuracy (pp)"))
    nl = ev(CM(CB, "diff", dict(comparison=comp, metric="answer NLL")))
    nc = "s2" if abs(nl) >= 0.1 else "s4"
    acc = Cell("{0} [{1}, {2}]", [(a, "s1"), (CM(CB, "ci95_lo", dict(comparison=comp, metric="accuracy (pp)")), "s1"),
                                   (CM(CB, "ci95_hi", dict(comparison=comp, metric="accuracy (pp)")), "s1")])
    nll = Cell(r"\multicolumn{{3}}{{l}}{{$\Delta$NLL {0} [{1}, {2}]}}", [
        (CM(CB, "diff", dict(comparison=comp, metric="answer NLL")), nc),
        (CM(CB, "ci95_lo", dict(comparison=comp, metric="answer NLL")), nc),
        (CM(CB, "ci95_hi", dict(comparison=comp, metric="answer NLL")), nc)])
    rows.append([r"\quad " + lab, acc, nll, r"\multicolumn{4}{l}{}"])
table("t2_kv", [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
                r" & Exact & Answer & KL 1st & KL teacher & Evidence & Bytes / & \multicolumn{2}{c}{Rel. recon. err.} \\",
                r"\cmidrule(l){8-9}",
                r"Policy (matched INT4 budget) & match \% & NLL & token & forced & kept \% & FP16 \% & K & V \\", r"\midrule"], rows)

# Table: Task 2 Part C systems (4096) + codec
rows = []
for p, lab in PL:
    s = lambda col: C(SY, col, policy=p, target_tokens="4096")
    rows.append([lab, cl(s("score_ms"), "f1"), cl(s("compress_ms"), "f1"), cl(s("decode_ms_per_token"), "f1"),
                 cl(s("packed_context_bytes"), "mb1"), cl(s("working_cache_tensor_bytes_end"), "mb1"), cl(s("peak_allocated_MiB"), "int")])
table("t2_sys", [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
                 r" & Scoring & Compress & Decode & Packed & GPU working & Peak alloc. \\",
                 r"Policy (4096-token cells, $n{=}90$) & ms & ms & ms/token & MB & cache MB & MiB \\", r"\midrule"], rows)
rows = []
for case, L, bt, pre, lab in [("KV-2048-start-0-00", "2633", "1", "direct batch", "2048 cell, batch 1"), ("KV-2048-start-0-00", "2633", "8", "direct batch", "2048 cell, batch 8"),
                              ("KV-4096-start-0-00", "5217", "1", "direct batch", "4096 cell, batch 1"), ("KV-4096-start-0-00", "5217", "8", "replicated batch-1", "4096 cell, batch 8$^\\ddagger$")]:
    for lay, ll in [("kivi_int4", "INT4 ch-K/tok-V")]:
        s = lambda col: C(CD, col, case=case, batch=bt, prefill=pre, layout=lay)
        rows.append([lab, ll, cl(s("context_len"), "int"), cl(s("serialized_bytes"), "mb1"), cl(s("fp16_cache_bytes"), "mb1"),
                     cl(s("pack_ms"), "f1"), cl(s("unpack_dequant_ms"), "f1"), cl(s("decode_step_fp16_ms"), "f1"),
                     cl(s("decode_step_with_unpack_ms"), "f1"), cl(s("slowdown"), "f2")])
table("t2_codec", [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
                   r" & & Tokens & Packed & FP16 & Pack & Unpack & Step FP16 & Step+unpack & Slow- \\",
                   r"Shape & Layout & $L$ & MB & MB & ms & ms & ms & ms & down \\", r"\midrule"], rows)
# full codec incl. token-wise (appendix)
rows = []
for case, L, bt, pre, lab in [("KV-2048-start-0-00", "2633", "1", "direct batch", "2048, b1"), ("KV-2048-start-0-00", "2633", "8", "direct batch", "2048, b8"),
                              ("KV-4096-start-0-00", "5217", "1", "direct batch", "4096, b1"), ("KV-4096-start-0-00", "5217", "8", "replicated batch-1", "4096, b8 (repl.)")]:
    for lay in ["kivi_int4", "tokenwise_int4", "kivi_int2"]:
        s = lambda col: C(CD, col, case=case, batch=bt, prefill=pre, layout=lay)
        rows.append([lab, lay.replace("_", "\\_"), cl(s("serialized_bytes"), "int"), cl(s("formula_bytes"), "int"), cl(s("pack_ms"), "f1"),
                     cl(s("unpack_dequant_ms"), "f1"), cl(s("decode_step_with_unpack_ms"), "f1"), cl(s("peak_MiB_step_unpack"), "int"), cl(s("peak_MiB_step_fp16"), "int")])
table("t2_codec_full", [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
                        r"Shape & Layout & Serialized B & Formula B & Pack ms & Unpack ms & Step ms & Peak MiB & FP16 peak \\", r"\midrule"], rows)

# Table: Task 3 sampler checks + distillation
rows = []
for smp, g, lab in [("correct", "2", "Correct sampler"), ("correct", "4", "Correct sampler"), ("negative_residual_is_p", "2", "Neg. control: residual $:= p$"),
                    ("negative_no_target_rollback", "2", "Neg. control: no target rollback")]:
    s = lambda col: C(CH, col, sampler=smp, gamma=g)
    pv = ev(s("p_value"))
    rows.append([lab, g, cl(s("chi2"), "f1" if ev(s("chi2")) < 1000 else "int"),
                 cl(s("p_value"), "f4") if pv > 0 else "0 (underflow)", "rejected" if pv < 0.01 else "not rejected"])
rows.append(r"\midrule")
for g, L in [("4", "3"), ("4", "5")]:
    rows.append([f"Exact enumeration, length {L}", g, cl(C(EN, "n_branches", sampler="correct", gamma=g, length=L), "int", "{0} branches"),
                 cl(C(EN, "max_abs_diff", sampler="correct", gamma=g, length=L), "sci1", "$\\max|\\Delta|$={0}"),
                 cl(C(EN, "max_abs_diff", sampler="negative_residual_is_p", gamma=g, length=L), "f3", "neg.\\ {0}")])
rows.append(r"\midrule")
rows.append([r"Edge cases: $\gamma{=}1,3,5$, bonus token, EOS, cap", "--", "--", cl(SPEC_EDGE, "f2", "min {0}"), "none rejected"])
table("t3_sampler", [r"\begin{tabular}{@{}lcrrl@{}}", r"\toprule",
                     r"Markov-toy check (3 symbols, order 2) & $\gamma$ & $\chi^2$ (26 dof) & $p$ & Outcome at $p<0.01$ \\", r"\midrule"], rows)
rows = []
for r, lab in [("offpolicy_s6304", "Off-policy, 6304"), ("offpolicy_s6305", "Off-policy, 6305"), ("onpolicy_s6304", "On-policy, 6304"), ("onpolicy_s6305", "On-policy, 6305")]:
    rows.append([lab, Cell("{0} ({1})", [(C(DR, "updates", run=r), "int"), (C(DR, "skipped", run=r), "int")]),
                 cl(C(DR, "presentations", run=r), "int"),
                 cl(C(DC, "teacher_pool_generation_s (shared, full)", run=r), "f0"), cl(C(DC, "student_rollout_s", run=r), "f0"),
                 cl(C(DC, "teacher_scoring_s", run=r), "f0"), cl(C(DC, "student_fwd_bwd_s", run=r), "f0"),
                 cl(C(DC, "run_wall_s", run=r), "f0"), cl(C(DC, "total_s (wall + pool + merge)", run=r), "f0"),
                 cl(C(T3 + "tables/checkpoint_selection.csv", "dev_fkl", run=r, update="157"), "f3")])
table("t3_distill", [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
                     r"Distillation run & Updates (skipped) & Present. & Pool s & Rollout s & Score s & Fwd/bwd s & Run wall s & Total s & Dev fKL \\", r"\midrule"], rows)

# Table: Task 3 alignment on shared banks + own banks
rows = []
for dname, lab in [("original", "Original 0.5B"), ("offpolicy_s6304", "Off-policy 6304"), ("offpolicy_s6305", "Off-policy 6305"),
                   ("onpolicy_s6304", "On-policy 6304"), ("onpolicy_s6305", "On-policy 6305")]:
    row = [lab]
    for bank, pos in [("teacher", "1-64"), ("teacher", "65-192"), ("original_draft", "1-64"), ("exact_spec_original_gamma4", "1-64")]:
        row.append(cl(C(AM, "tv", bank=bank, draft=dname, positions=pos), "f3"))
    row.append("--" if dname == "original" else cl(C(AM, "tv", bank=f"student_{dname}", draft=dname, positions="1-64"), "f3"))
    row += [cl(C(AM, "fkl", bank="teacher", draft=dname, positions="1-64"), "f3"), cl(C(AM, "rkl", bank="teacher", draft=dname, positions="1-64"), "f3"),
            cl(C(AM, "exp_accept", bank="teacher", draft=dname, positions="1-64"), "f3")]
    row += [cl(C(QU, "accuracy", model=dname, workload=w), "pp1") for w in ("math", "familiar", "shifted")]
    rows.append(row)
cirows = []
for comp, lab in [("offpolicy - onpolicy", "Off $-$ on (seed avg.)"), ("offpolicy - original", "Off $-$ original"), ("onpolicy - original", "On $-$ original")]:
    row = [lab]
    for bank, pos, met in [("teacher", "1-64", "tv"), ("teacher", "65-192", "tv"), ("original_draft", "1-64", "tv"), ("exact_spec_original_gamma4", "1-64", "tv"), ("teacher", "1-64", "rkl")]:
        sel = dict(bank=bank, positions=pos, workload="all", comparison=comp, metric=met)
        try:
            ev(CM(ABS, "estimate", sel))
        except KeyError:
            row.append("--")
            continue
        row.append(Cell(r"{0} [{1},{2}]", [(CM(ABS, "estimate", sel), "s3"), (CM(ABS, "ci95_lo", sel), "s3"), (CM(ABS, "ci95_hi", sel), "s3")]))
    cirows.append(row)
table("t3_align_ci", [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
                      r"Paired difference [95\% CI] & TV teacher 1--64 & TV teacher 65--192 & TV orig.\ draft 1--64 & TV exact spec.\ 1--64 & rKL teacher 1--64 \\", r"\midrule"], cirows)
rows.insert(0, ["Target 1.5B (reference)", "", "", "", "", "", "", "", ""] + [cl(C(QU, "accuracy", model="target", workload=w), "pp1") for w in ("math", "familiar", "shifted")])
table("t3_align", [r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}", r"\toprule",
                   r" & \multicolumn{5}{c}{TV distance to target (lower is better)} & \multicolumn{3}{c}{Teacher bank, pos.\ 1--64} & \multicolumn{3}{c}{Standalone acc.\ \%} \\",
                   r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}",
                   r" & Teacher & Teacher & Orig.\ draft & Exact spec. & Own & & & & & Fami- & Shif- \\",
                   r"Draft & 1--64 & 65--192 & 1--64 & 1--64 & rollouts & fKL & rKL & $1{-}$TV & Math & liar & ted \\", r"\midrule"], rows)

# Table: Task 3 standalone quality
rows = []
for m, lab in [("target", "Target 1.5B"), ("original", "Original 0.5B"), ("offpolicy_s6304", "Off-policy 6304"), ("offpolicy_s6305", "Off-policy 6305"),
               ("onpolicy_s6304", "On-policy 6304"), ("onpolicy_s6305", "On-policy 6305")]:
    row = [lab]
    for w in ["math", "familiar", "shifted"]:
        row.append(cl(C(QU, "accuracy", model=m, workload=w), "pp1"))
    for w in ["familiar", "shifted"]:
        row.append(cl(C(QU, "gold_contained_posthoc", model=m, workload=w), "pp1"))
    row.append(cl(C(QU, "truncated", model=m, workload="math"), "pp1"))
    rows.append(row)
table("t3_quality", [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
                     r" & \multicolumn{3}{c}{Accuracy \% (fixed extractor)} & \multicolumn{2}{c}{Gold present \%$^\ast$} & Math \\",
                     r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
                     r"Model (standalone, $T{=}1$) & Math & Familiar & Shifted & Familiar & Shifted & trunc.\ \% \\", r"\midrule"], rows)

# Table: Task 3 speculative decoding
rows = []
for dname, lab in [("original", "Original"), ("offpolicy_s6304", "Off 6304"), ("offpolicy_s6305", "Off 6305"), ("onpolicy_s6304", "On 6304"), ("onpolicy_s6305", "On 6305")]:
    for g in ["2", "4"]:
        s = lambda col: C(SP, col, draft=dname, gamma=g)
        m = lambda col: C(SM, col, draft=dname, gamma=g)
        lab_ = f"{dname}: per-token speedup vs same-session target-only"
        rows.append([lab if g == "2" else "", g, cl(s("accepted/examined"), "f3"), cl(s("accepted/proposed"), "f3"), cl(s("mean_accepted_prefix"), "f2"),
                     cl(s("target_passes/token"), "f3"), cl(s("draft_passes/token"), "f2"), cl(m("predicted_S"), "f3"),
                     Cell("{0} [{1}, {2}]", [(s("measured_S_per_token"), "f3"), (C(SB, "ci95_lo", comparison=lab_, gamma=g), "f3"), (C(SB, "ci95_hi", comparison=lab_, gamma=g), "f3")]),
                     cl(m("measured_decode_S_per_token"), "f3"), cl(m("break_even_alpha"), "f3")])
    if dname != "onpolicy_s6305":
        rows.append(r"\addlinespace[1pt]")
table("t3_spec", [r"\begin{tabular}{@{}lcrrrrrrlrr@{}}", r"\toprule",
                  r" & & Acc./ & Acc./ & Accepted & Target & Draft & Predicted & Measured $S_\gamma$ per token & Decode-only & Break- \\",
                  r"Draft & $\gamma$ & exam. & prop. & prefix & passes/tok & passes/tok & $\hat S_\gamma$ & [95\% CI] & $S_\gamma$ & even $\alpha$ \\", r"\midrule"], rows)

# Table: Task 3 workload split (appendix)
rows = []
for dname, lab in [("original", "Original"), ("offpolicy_s6304", "Off 6304"), ("offpolicy_s6305", "Off 6305"), ("onpolicy_s6304", "On 6304"), ("onpolicy_s6305", "On 6305")]:
    for w in ["math", "familiar", "shifted"]:
        e = C(EV, "expected_accept_teacher_bank", draft=dname, gamma="4", workload=w)
        rows.append([lab if w == "math" else "", w, cl(e, "f3"),
                     cl(C(EV, "accepted/examined", draft=dname, gamma="2", workload=w), "f3"), cl(C(EV, "accepted/examined", draft=dname, gamma="4", workload=w), "f3"),
                     cl(C(WL, "mean_output_tokens", draft=dname, gamma="4", workload=w), "f1"), cl(C(WL, "eos_rate", draft=dname, gamma="4", workload=w), "pp0"),
                     cl(C(WL, "measured_S_per_token", draft=dname, gamma="2", workload=w), "f3"), cl(C(WL, "measured_S_per_token", draft=dname, gamma="4", workload=w), "f3"),
                     cl(C(WL, "measured_decode_S_per_token", draft=dname, gamma="4", workload=w), "f3")])
table("t3_workload", [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
                      r" & & Expected & \multicolumn{2}{c}{Measured acc./exam.} & Output & EOS & \multicolumn{2}{c}{$S$ per token} & Decode $S$ \\",
                      r"\cmidrule(lr){4-5}\cmidrule(lr){8-9}",
                      r"Draft & Workload & $1{-}$TV & $\gamma{=}2$ & $\gamma{=}4$ & tokens & \% & $\gamma{=}2$ & $\gamma{=}4$ & $\gamma{=}4$ \\", r"\midrule"], rows)

exec(compile((REP / "_appendix_tables.py").read_text(encoding="utf8"), "_appendix_tables.py", "exec"))

# ---------------------------------------------------------------------------------- write numbers.tex
lines = ["% AUTO-GENERATED by report/make_numbers.py from results/ -- do not edit by hand.",
         "% Each macro's source file and field: numbers_registry.json / NUMBER_SOURCES.md"]
for k, v in REG.items():
    lines.append(f"\\newcommand{{\\{k}}}{{{v['text']}\\xspace}}")
(REP / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf8")
(REP / "numbers_registry.json").write_text(json.dumps(REG, indent=1), encoding="utf8")



print(f"wrote {len(REG)} macros and tables to {REP}")
