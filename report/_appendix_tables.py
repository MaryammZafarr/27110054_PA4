# Appendix tables and extra macros; executed at the end of make_numbers.py (shares its namespace).
M("TcExtraSeeds", J(T3 + "checks/markov_chi2_extra_seeds.json", "summary", "n_seeds"), "int")
M("TbSpanWin", C(T2 + "tables/partB_reachability.csv", "max_two_layer_span", arch="window"), "int")
for r, k in RUNM.items():
    M(f"TcLenShort{k}", C(DR, "mean_len_short", run=r), "f1")
    M(f"TcLenMath{k}", C(DR, "mean_len_math", run=r), "f0")
AS = T3 + "tables/align_seeds.csv"
for meth, k in [("offpolicy", "Off"), ("onpolicy", "On")]:
    M(f"TcSeedRange{k}", C(AS, "tv_seed_range", bank="teacher", positions="1-64", method=meth), "f4")
for a_, b_, k in [("offpolicy_s6304", "onpolicy_s6304", "A"), ("offpolicy_s6305", "onpolicy_s6305", "B")]:
    sel = dict(bank="teacher", positions="1-64", workload="all", comparison=f"{a_} - {b_}", metric="tv")
    for col, suf in [("estimate", ""), ("ci95_lo", "Lo"), ("ci95_hi", "Hi")]:
        M(f"TcAbTvSeed{k}{suf}", CM(ABS, col, sel), "s4")

ENV1, ENV2, ENV3 = T1 + "environment.json", T2 + "environment.json", T3 + "environment.json"
REV = T1 + "local_source_revisions.json"
rows = []
for lab, spec in [("Task 1 model", J(REV, "repos", "model_base")), ("\\quad revision", J(REV, "revisions", "model_base")),
                  ("Task 2C/3 target", J(REV, "repos", "model_target")), ("\\quad revision", J(REV, "revisions", "model_target")),
                  ("Task 3 draft", J(REV, "repos", "model_draft")), ("\\quad revision", J(REV, "revisions", "model_draft")),
                  ("C4 revision", J(REV, "revisions", "c4")), ("WikiText revision", J(REV, "revisions", "wikitext")),
                  ("HellaSwag revision", J(REV, "revisions", "hellaswag")), ("GSM8K revision", J(REV, "revisions", "gsm8k")),
                  ("PyTorch", J(ENV1, "torch")), ("Transformers", J(ENV1, "transformers")), ("huggingface\\_hub", J(ENV1, "huggingface_hub")),
                  ("Python", J(ENV1, "python")), ("GPU", J(ENV1, "cuda_device")), ("CUDA", J(ENV1, "cuda_version")),
                  ("cuDNN (Task 2)", J(ENV2, "cudnn")), ("Attention backend", J(ENV1, "attn_implementation")),
                  ("HellaSwag formatting", J(T1 + "conditions/fp16/summary.json", "hellaswag", "task_version")),
                  ("Task 3 precision", J(ENV3, "precision"))]:
    rows.append([lab, cl(spec, "tex95", "\\texttt{{{0}}}")])
table("a_env", [r"\begin{tabular}{@{}ll@{}}", r"\toprule", r"Item & Value (from the saved environment and revision files) \\", r"\midrule"], rows)

BK = T2 + "tables/partA_backends.csv"
rows = []
for L in ["1024", "8192"]:
    for dt in ["float16", "float32"]:
        cells = [L, dt]
        for b in ["math", "efficient", "flash", "cudnn", "default (forward_backward)"]:
            cells.append(cl(C(BK, "status", L=L, dtype=dt, backend=b, str_=True), "tex40"))
        rows.append(cells)
table("a_backends", [r"\begin{tabular}{@{}llp{0.8cm}p{1.2cm}p{2.8cm}p{2.8cm}p{2.3cm}@{}}", r"\toprule",
                     r"$L$ & dtype & math & efficient & flash & cuDNN & default (fwd+bwd) \\", r"\midrule"], rows)

rows = []
for mdl, tta, lab in [("dense_mixed_K16", "window_test", "dense mixed K16, $W{=}64$ at test only"), ("dense_near_K16", "window_test", "dense near K16, $W{=}64$ at test only"),
                      ("window_near_K16", "trained with W=64 (separately trained)", "window near K16 (trained with $W{=}64$)"),
                      ("dense_mixed_K16", "topk:8", "dense mixed K16, top-8 (post-hoc diagnostic)"), ("dense_near_K16", "topk:8", "dense near K16, top-8 (post-hoc diagnostic)")]:
    rows.append([lab] + [Cell("{0}$\\pm${1}", [(C(MC, f"K16_{r}", 0, model=mdl, test_time_attention=tta), "f3"), (C(MC, f"K16_{r}", 1, model=mdl, test_time_attention=tta), "f3")]) for r in ["near", "far", "mixed"]])
table("a_mqar_mask", [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Model / test-time attention ($K{=}16$ test cells) & near & far & mixed \\", r"\midrule"], rows)
OA = T2 + "tables/partB_offset_alignment.csv"
rows = []
for cfg, lab in [("dilated_mixed_K4", "local+dilated, $K{=}4$"), ("dilated_mixed_K16", "local+dilated, $K{=}16$"), ("dense_mixed_K16", "dense, $K{=}16$")]:
    rows.append([lab] + [cl(C(OA, f"valdist_mod4={m} (dist>=64)", config=cfg), "f3") for m in range(4)])
table("a_mqar_offset", [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Model (distances $\ge$64) & dist mod 4 = 0 & 1 & 2 & 3 \\", r"\midrule"], rows)

rows = []
for cid in ["KV-2048-start-0-00", "KV-2048-middle-0-00", "KV-2048-end-0-00", "KV-4096-start-0-00", "KV-4096-middle-0-00", "KV-4096-end-0-00"]:
    s_ = lambda col: C(C1, col, id=cid)
    rows.append([cid, cl(s_("n_context"), "int"), cl(s_("full_vs_split_max_abs"), "f3"), cl(s_("full_vs_split_max_kl"), "sci1"),
                 cl(C(C1, "full_retention_reproduces_generate", id=cid, str_=True), "raw"), cl(s_("evicted_vs_masked_max_abs"), "f3"),
                 cl(s_("scoring_vs_sdpa_rel_err"), "sci1"), cl(C(C1, "int4_roundtrip_exact", id=cid, str_=True), "raw")])
table("a_c1", [r"\begin{tabular}{@{}lrrrlrrl@{}}", r"\toprule",
               r" & Context & Full vs split & Full vs split & 100\% retention & Evicted vs 4-D & Scoring vs & INT4 pack \\",
               r"Prompt & tokens & max $|\Delta|$ logit & max KL & = generate & masked max $|\Delta|$ & SDPA rel.\ err & round trip \\", r"\midrule"], rows)

RJ = T2 + "partC/results.jsonl"
rows = []
for cid in ["KV-2048-start-8-00", "KV-4096-middle-8-00"]:
    for p, lab in PL:
        s_ = lambda k: JL(RJ, {"id": cid, "policy": p}, k)
        rows.append([cid if p == "fp16_full" else "", lab, cl(s_("code"), "raw", "\\texttt{{{0}}}"), cl(s_("generated_text"), "tex40", "\\texttt{{{0}}}"),
                     cl(s_("correct"), "raw"), cl(X("float(a)", a=s_("answer_nll_mean")), "f3")])
    rows.append(r"\midrule")
table("a_kvqual", [r"\begin{tabular}{@{}llllll@{}}", r"\toprule", r"Prompt & Policy & Gold & Greedy output & Correct & Answer NLL \\", r"\midrule"], rows[:-1])

rows = []
ACR = {(r["run"], r["gamma"]): r for r in __import__("numlib")._read(AC, "csv")}
for r, lab in [("offpolicy_s6304", "Off 6304"), ("offpolicy_s6305", "Off 6305"), ("onpolicy_s6304", "On 6304"), ("onpolicy_s6305", "On 6305")]:
    for g in ["2", "4"]:
        s_ = lambda col: C(AC, col, run=r, gamma=g)
        be = cl(s_("break_even_requests_vs_original"), "int") if ACR[(r, g)]["break_even_requests_vs_original"] else "never"
        rows.append([lab if g == "2" else "", g, cl(s_("training_cost_s"), "f0"), cl(s_("S_per_token"), "f3"), cl(s_("original_S_per_token"), "f3"),
                     cl(s_("spec_ms/request (normalised)"), "f0"), cl(s_("original_spec_ms/request (normalised)"), "f0"),
                     cl(s_("saving_vs_original_s/request"), "s3"), be, cl(s_("saving_vs_target_only_s/request"), "s3")])
table("a_amort", [r"\begin{tabular}{@{}lcrrrrrrrr@{}}", r"\toprule",
                  r" & & Training & $S$ & $S$ orig. & ms/request & orig.\ ms/ & Saving vs & Break-even & Saving vs \\",
                  r"Run & $\gamma$ & cost s & per token & draft & (normalised) & request & orig.\ s/req & requests & target s/req \\", r"\midrule"], rows)

rows = []
for bank, bl in [("teacher", "teacher"), ("original_draft", "original draft"), ("exact_spec_original_gamma4", "exact spec."), ("student_offpolicy_s6304", "student off 6304"), ("student_offpolicy_s6305", "student off 6305")]:
    for meth in ["offpolicy", "onpolicy"]:
        s_ = lambda col: C(AS, col, bank=bank, positions="1-64", method=meth)
        rows.append([bl if meth == "offpolicy" else "", meth, cl(s_("tv_s6304"), "f4"), cl(s_("tv_s6305"), "f4"), cl(s_("tv_seed_range"), "f4"),
                     cl(s_("fkl_s6304"), "f4"), cl(s_("fkl_s6305"), "f4")])
table("a_align_seeds", [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r"Bank (pos.\ 1--64) & Method & TV 6304 & TV 6305 & seed range & fKL 6304 & fKL 6305 \\", r"\midrule"], rows)

QC = T3 + "tables/qualitative.csv"
QCR = {(r["prompt_id"], r["condition"]): r for r in __import__("numlib")._read(QC, "csv")}
rows = []
for pid in ["GSM8K-0000", "SHORT-familiar-0000", "SHORT-shifted-0000"]:
    for cond, lab in [("target-only (seed of rep 0)", "target only"), ("speculative, draft=original, gamma=4", "spec., original"),
                      ("speculative, draft=offpolicy_s6304, gamma=4", "spec., off 6304"), ("speculative, draft=onpolicy_s6304, gamma=4", "spec., on 6304")]:
        s_ = lambda col, st=False: C(QC, col, prompt_id=pid, condition=cond, str_=st)
        rows.append([pid if cond.startswith("target") else "", lab, cl(s_("output_tokens"), "int"),
                     cl(s_("accepted/examined"), "f3") if QCR[(pid, cond)]["accepted/examined"] else "--", cl(s_("text", True), "tex110")])
    rows.append(r"\midrule")
table("a_t3qual", [r"\begin{tabular}{@{}llrrp{7.6cm}@{}}", r"\toprule", r"Prompt & Condition & Tokens & $\alpha$ & Output (truncated) \\", r"\midrule"], rows[:-1])

QH = T1 + "tables/qualitative_hellaswag.json"
qh = ev(J(QH, "rows"))
orders = sorted({r["order"] for r in qh})
keep = orders[3:]  # the three rule-selected failure cases (first three orders are the plain first-three examples)
rows = []
for i, rr in enumerate(qh):
    if rr["order"] not in keep or rr["condition"] not in ("fp16", "p2_wanda_s50", "p3_s50", "q2_awq_int3", "q3_int3budget", "p3_s75"):
        continue
    rows.append([cl(J(QH, "rows", i, "order"), "raw"), LAB[rr["condition"]], cl(J(QH, "rows", i, "gold"), "raw"), cl(J(QH, "rows", i, "pred_norm"), "raw")] +
                [cl(J(QH, "rows", i, "ll_per_char", j), "f3") for j in range(4)])
table("a_t1qual", [r"\begin{tabular}{@{}rlccrrrr@{}}", r"\toprule",
                   r"Example & Condition & Gold & Pred. & \multicolumn{4}{c}{log-likelihood per character, endings 0--3} \\", r"\midrule"], rows)
rows = []
for c in ["fp16", "p1_mag_s50", "p2_wanda_s50", "p2_wanda_2of4", "p3_s75", "q1_rtn_int3", "q2_awq_int3"]:
    rows.append([LAB[c], cl(J(T1 + f"conditions/{c}/summary.json", "continuations", 0, "continuation"), "tex120")])
table("a_t1cont", [r"\begin{tabular}{@{}lp{9.6cm}@{}}", r"\toprule", r"Condition & Greedy continuation of ``The capital of France is'' (32 tokens, truncated) \\", r"\midrule"], rows)

B3P = T2 + "partB/b3_prediction.json"
rows = [["written (UTC)", cl(J(B3P, "written_utc"), "tex60")], ["intervention", cl(J(B3P, "intervention"), "tex2000")],
        ["selection rule", cl(J(B3P, "development_selection_rule"), "tex2000")]]
for k in ["P1_primary", "P2_training_dynamics", "P3_no_reach_limit", "P4_paired", "P5_load_transfer"]:
    rows.append([k.replace("_", r"\_"), cl(J(B3P, "predictions", k), "tex2000")])
rows.append(["falsification", cl(J(B3P, "falsification"), "tex2000")])
table("a_b3pred", [r"\begin{tabular}{@{}lp{11.2cm}@{}}", r"\toprule", r"Field & Text of \texttt{partB/b3\_prediction.json} (verbatim, written before any B3 run) \\", r"\midrule"], rows)
