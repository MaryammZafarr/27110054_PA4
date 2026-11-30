# Task 3 (Policy Distillation and Speculative Decoding) — specification checklist

Source: `ATML_PA4.pdf` (16 pages). References are `p.<page> <section> — "<quoted phrase>"`.
"SEC" = *Shared Experimental Conventions* (p.2). Data repo: `atml-pa4-datasets` @ `6a0a9ec` (README, docs/DATA_FORMATS.md,
docs/REPRODUCIBILITY.md, scripts/setup_data.py). Column **Evidence** names the file in `results/task3/` that will hold
it (filled in after the run). Items marked **[I]** are interpretations of an under-specified point (listed again in §9).

## 0. Shared conventions and models

| # | Requirement | Source | Evidence |
|---|---|---|---|
| S1 | `transformers==4.57.1`, `huggingface_hub==0.36.2`; course lock for the rest | p.2 SEC — "Use transformers==4.57.1 and huggingface_hub==0.36.2" | `environment.json` |
| S2 | Reference seed 6304; extra seeds only where specified (training seeds 6304, 6305) | p.2 SEC — "The common reference seed is 6304"; p.13 table — "6304, 6305" | `config.json` |
| S3 | Record checkpoint revisions, tokenizer, torch/transformers versions, CUDA device, precision, selection IDs, attention backend | p.2 SEC — "Record the exact pretrained checkpoint revision, tokenizer, …, attention backend" | `environment.json`, `local_source_revisions.json`, `data_manifest.json` |
| S4 | No change of models, splits, budgets or scoring between matched comparisons | p.2 SEC — "Do not change models, data splits, optimization budgets, or scoring rules" | `config.json` (single source) |
| S5 | Latency: warm-up, CUDA sync around timed ops, fixed shapes for matched methods, unit + repetition count | p.2 SEC — "warm up the relevant path, synchronize CUDA around timed operations, keep input shapes fixed … report the measurement unit and number of repetitions" | every timing record (`unit`, `reps`, `warmup`) |
| S6 | Separate preprocessing, training, prefill, decode, postprocessing; theoretical vs measured speedup kept apart | p.2 SEC — "Separate preprocessing/calibration, training, prefill, decode, and postprocessing … theoretical arithmetic reduction from an actual measured speedup" | `spec/*.jsonl`, `tables/spec_speedup_model.md` |
| S7 | Save selected IDs, seeds, prompt templates for every dev/calibration subset | p.2 SEC — "save the selected IDs, token windows, random seeds, and prompt templates" | `data/dev_bank_manifest.json`, `prompt_template.json` |
| S8 | No held-out test outcome used to choose distillation checkpoints (fixed rule: final checkpoint) | p.2 SEC — "Do not use held-out test outcomes to choose … distillation checkpoints" | `distill/checkpoint_selection.json` |
| S9 | Report all conditions, including failures / OOM | p.2 SEC — "Report all specified conditions, including runs that fail" | `tables/*`, `run_log.txt` |
| S10 | Prefix banks from `setup_data.py --prefix-banks` on a CUDA GPU | p.2 SEC — "python scripts/setup_data.py –prefix-banks on a CUDA GPU" | `banks/teacher.jsonl.gz`, `banks/original_draft.jsonl.gz` (reproduced by `task3_speculative/banks.py`; the `setup_data.py --prefix-banks` failure under transformers 4.57.1 is in `checks/setup_data_prefix_banks.json`) |
| M1 | Target/teacher `Qwen/Qwen2.5-1.5B-Instruct`, draft/student `Qwen/Qwen2.5-0.5B-Instruct`, revisions from the lock | p.12 Models — "Use Qwen/Qwen2.5-1.5B-Instruct as the fixed teacher and speculative target, and Qwen/Qwen2.5-0.5B-Instruct as the initial draft/student" | `environment.json` |
| M2 | Both backbones frozen; LoRA adapters trained on the student | p.12 Models — "Keep both original backbones frozen for distillation; train LoRA adapters on the student" | `distill/<run>/param_counts.json` |
| M3 | Token IDs and chat-template outputs agree between models on a fixed prompt set | p.12 Models — "Check that token IDs and chat-template outputs agree between models on a fixed prompt set" | `checks/tokenizer_agreement.json` |
| M4 | One non-thinking assistant chat format and fixed EOS treatment for every condition | p.12 Models — "Use a common non-thinking assistant prompt format and fixed EOS treatment" | `prompt_template.json` |

## 1. Training data and prompt schedule

| # | Requirement | Source | Evidence |
|---|---|---|---|
| D1 | 500 supplied GSM8K training IDs + 300 short-form training examples = one 800-prompt pool for both methods; no resampling of examples | p.12 Training data — "Use the supplied IDs for 500 GSM8K training questions and the supplied 300 short-form … Do not resample examples. Use the same 800-prompt pool for both methods" | `data/train_pool.jsonl`, `data_manifest.json` |
| D2 | Prompt selection: fixed seeded round-robin permutation within each quota category; reuse after exhausting a category | p.12 — "selecting source prompts through a fixed, seeded round-robin permutation within the two quota categories; reuse prompts after exhausting a category" | `distill/<run>/presentations.jsonl` |
| D3 | Off-policy: frozen teacher-response collection first (stated temperature and caps), then cycle deterministically to the quota | p.12 — "first prepare a frozen teacher-response collection … then cycle deterministically through this collection to the token quota" | `distill/teacher_pool.jsonl.gz`, `distill/teacher_pool_cost.json` |
| D4 | On-policy: fresh student responses at the currently updated checkpoint, same prompt schedule; no gradient through generation | p.12 — "generate fresh student responses at the currently updated checkpoint with the same prompt schedule"; p.14 step 4 — "generation is not differentiated through" | `distill/onpolicy_*/presentations.jsonl` (`ckpt_update` field) |
| D5 | Per presentation: source ID, rollout seed, response token IDs, termination reason, teacher-scored token count | p.12 — "Store source ID, rollout seed, response token IDs, termination reason and number of teacher-scored tokens for every presentation" | `distill/<run>/presentations.jsonl` |
| D6 | GSM8K test questions and all final short-form prompts excluded from training; no evaluation prefix in the pool | p.12 — "The GSM8K test questions and all final short-form prompts are excluded from training"; p.14 step 3 — "no evaluation prefixes may enter it" | `checks/train_test_disjoint.json` |
| D7 | Short-form: training templates vs distinct held-out template families (familiar / shifted in `short_test.jsonl`) | p.12 — "retain some prompt templates for training and reserve distinct template families for held-out format transfer" | `checks/train_test_disjoint.json` (template heads) |
| D8 | Repeated sampling from training prompts allowed; keep prefix IDs and token counts | p.12 — "Responses may be sampled repeatedly from the training prompts; retain the resulting prefix IDs and token counts" | `distill/<run>/presentations.jsonl` |

## 2. Distillation budget and optimisation (fixed table, p.13)

| # | Requirement | Source | Evidence |
|---|---|---|---|
| T1 | Methods off-policy and on-policy × seeds 6304, 6305; each independently initialised from the original student | p.12 — "Train independently from the original student checkpoint for each method/seed"; p.13 table | `distill/{offpolicy,onpolicy}_s{6304,6305}/` |
| T2 | Quota 40,000 teacher-scored response tokens per method per seed: 30,000 mathematics + 10,000 short form (equalise scored tokens, not steps) | p.13 table — "40,000 per method per seed: 30,000 mathematics + 10,000 short form"; p.12 — "Equalize teacher-scored response tokens, not just optimizer steps" | `distill/<run>/train_summary.json` (`scored_tokens_math`, `scored_tokens_short`) |
| T3 | Response caps 192 math / 32 short; temperature 1, top-p 1 | p.13 table — "192 math; 32 short; temperature 1, top-p = 1" | `config.json`, `presentations.jsonl` (`termination`) |
| T4 | Microbatch 1; one optimizer update per 256 teacher-scored tokens (short final update allowed) **[I3]** | p.13 table — "Microbatch 1; one update per 256 teacher-scored response tokens (short final update permitted)" | `distill/<run>/train_log.jsonl` (tokens per update) |
| T5 | AdamW, LR 3e-4, weight decay 0.01 (constant LR **[I10]**) | p.13 table — "AdamW LR 3 × 10−4, weight decay 0.01" | `config.json`, `train_log.jsonl` (`lr`) |
| T6 | FP16 frozen backbone, FP32 adapters and optimizer state, FP16 autocast, dynamic gradient scaling, unscale before clipping | p.13 table — "FP16 frozen backbone, FP32 adapters and optimizer states, FP16 autocast with dynamic gradient scaling; unscale before clipping" | `distill/<run>/train_summary.json` (dtypes) |
| T7 | Global-norm clipping 1.0; KL normalised by supervised tokens in each update | p.13 table — "Global norm 1.0; normalize KL by supervised tokens in each optimizer update" | `train_log.jsonl` (`grad_norm`, `n_tokens`) |
| T8 | LoRA r = 8, α = 16, dropout 0 on q_proj, k_proj, v_proj, o_proj **[I8]** | p.13 table — "r = 8, α = 16, dropout 0; q_proj, k_proj, v_proj, o_proj" | `distill/<run>/param_counts.json` |
| T9 | Record skipped / overflowed updates; quota reached mid-response → score only the permitted prefix and record truncation | p.13 — "Record skipped or overflowed optimizer updates. If a run reaches the token quota mid-response, score only the permitted response prefix and record truncation" | `train_log.jsonl` (`skipped`), `presentations.jsonl` (`quota_truncated`) |
| T10 | Objective: forward KL(p_T ‖ q_φ) over the full common vocabulary on supervised response prefixes; never the sampled token as hard target | p.13 — "LKD(ϕ; H) = 1/|H| ∑ DKL(pT(· | h) ∥ qϕ(· | h)) … Do not treat the sampled token itself as a ground-truth target" | `task3_speculative/distill.py` (`kl_rows`), unit test |
| T11 | Cost: teacher generation, teacher scoring, student rollout generation, backward updates and adapter merging counted separately; offline teacher pool counted in total | p.13 — "Count teacher generation, teacher scoring, student rollout generation, backward updates and adapter merging separately"; p.12 — "include all offline teacher-response preparation in the total cost" | `distill/<run>/train_summary.json` (`cost_s`), `tables/distill_cost.md` |
| T12 | Log scored-token quotas, optimizer steps, loss, LR, generation lengths, training time, peak GPU memory | p.14 step 3 — "log scored-token quotas, optimizer steps, loss, learning rate, generation lengths, training time and peak GPU memory" | `train_log.jsonl`, `train_summary.json` |
| T13 | On-policy: same LoRA init rules, update settings and quota; rollout lengths and sampling cost separate; report differences in realised updates / total time | p.14 step 4 — "using the same LoRA initialization rules … Match the mathematical/short-form teacher-scored token quotas and report any differences in actual optimizer updates or total execution time" | `tables/distill_cost.md` |
| T14 | LoRA checkpoints saved during training; resume after a timeout (user requirement; resume verified bit-identical in a CPU kill/resume test) | user | `distill/<run>/resume.pt`, `adapter_u*.pt`, `resumes` in `train_summary.json` |
| T15 | Fixed checkpoint rule, no test outcome used: the **final** checkpoint (update 157) of every method/seed; development forward KL of the 25/50/75/100 % checkpoints logged as a diagnostic only **[I1]** | p.2 SEC — "Do not use held-out test outcomes to choose … distillation checkpoints"; user | `distill/checkpoint_selection.json` (`rule: final`, `dev_fkl_diagnostic_only`) |

## 3. Evaluation workload and prefix banks

| # | Requirement | Source | Evidence |
|---|---|---|---|
| E1 | 120 test prompts: 60 GSM8K test + 60 short-form (30 familiar, 30 shifted templates); identical prompts, formatting and stopping for all drafts | p.13 Held-out evaluation — "Use the 120 supplied test IDs/prompts … Preserve identical prompts, model formatting and stopping rules for all drafts" | `data/test_prompts.jsonl` |
| E2 | Temperature 1, top-p 1; γ ∈ {2, 4}; two paired repetitions per condition | p.13 — "Evaluate temperature-1, top-p = 1 sampling, proposal lengths γ ∈ {2, 4} … and two paired repetitions per condition" | `spec/*.jsonl` (`rep`) |
| E3 | Primary EOS-aware speed benchmark, 64-new-token cap | p.13 — "The primary EOS-aware speed benchmark uses a 64-new-token cap" | `spec/main_<draft>.jsonl` |
| E4 | Separate answer-quality evaluation: cap 512 math, 32 extraction | p.13 — "a separate answer-quality evaluation uses … 512 tokens for mathematics, 32 for extraction" | `quality/standalone.jsonl` |
| E5 | 24 fixed mathematics prompts: fixed-64-token throughput diagnostic ignoring EOS (timing only) | p.13 — "Select 24 mathematics prompts for an additional fixed-64-token throughput diagnostic that ignores EOS for timing only" | `spec/fixed64_<draft>.jsonl` |
| E6 | Banks (i) target, (ii) original student (supplied); (iii) exact speculative with original student, γ = 4 (own sampler) | p.13 Fixed prefix banks — "(i) the target, (ii) the original undistilled student, and (iii) correct exact speculative sampling using the original student at γ = 4"; repo README — "The exact-speculative bank is not provided" | `banks/teacher.jsonl.gz`, `banks/original_draft.jsonl.gz`, `banks/exact_spec_original_gamma4.jsonl.gz` |
| E7 | Up to 32 positions per prompt from response positions 1–64; bins [1,16], [17,32], [33,64]; separate long bank 65–192; same saved prefix IDs for every draft | p.13 — "Select up to 32 saved positions per prompt from generated response positions 1–64 … bins [1, 16], [17, 32], [33, 64]; … separate bank at positions 65–192. The same saved prefix IDs are evaluated for every draft" | `banks/*`, `align/metrics.jsonl` (`bin`) |
| E8 | Own-student rollout banks with recorded producing checkpoint; both trained students evaluated on each other's frozen rollouts; no unpaired comparisons | p.13 — "generate and evaluate prefixes sampled from each trained student's own policy, recording the producing checkpoint and evaluating both trained students on each other's frozen rollouts" | `banks/student_<run>.jsonl.gz` (`producing_checkpoint`) |
| E9 | Banks (i) and (iii) are consistency controls (same target-prefix law) | p.11 — "A speculative-prefix bank is therefore a distributional consistency control"; p.14 Watch — "a systematic gap suggests an implementation or evaluation problem" | `align/consistency_check.json` |

## 4. Steps 1–7

| # | Requirement | Source | Evidence |
|---|---|---|---|
| P1a | Exact sampler: draft proposal, single target verification, accept with min(1, p/q), positive-residual resampling, full-acceptance bonus token | p.13 step 1 — "Write the draft proposal, single target verification, accept/reject, positive-residual sampling, full-acceptance bonus-token path" | `task3_speculative/spec_sampler.py`, unit tests, `checks/markov_exact_enumeration.json` (deterministic branch enumeration, added after launch 1) |
| P1b | Correct cache rollback / advancement for draft and target | p.11 — "The draft and target caches must be rolled back or advanced to represent precisely the returned continuation"; p.13 step 1 | `checks/toy_edge_cases.json`, `checks/real_model_cache.json` (`crop_refeed`), `checks/markov_chi2.json` (`negative_no_target_rollback`) |
| P1c | Verify variable γ, final-token truncation, padding, EOS, one-token and fully-accepted rounds | p.13 step 1 — "Verify variable proposal lengths, final-token truncation, padding, EOS, and one-token and fully accepted rounds" | `checks/toy_edge_cases.json`, `checks/real_model_cache.json`, `checks/real_exactness.json`, unit tests |
| P1d | Multi-step 3-symbol Markov toy, exact joint distribution, 100,000 fixed-seed sequences of length 3, all expected counts ≥ 10, Pearson χ² not rejected at p < 0.01 | p.13 step 1 — "compare empirical sequence frequencies against the target distribution using 100,000 fixed-seed sampled sequences of length three … require the Pearson χ2 goodness-of-fit test not to reject" | `checks/markov_chi2.json`, `tables/sampler_chi2.md` |
| P1e | Negative control: residual replaced by p must be rejected at p < 0.01 | p.13 step 1 — "verify that a deliberately incorrect sampler that replaces the positive residual with p is rejected at p < 0.01" | `checks/markov_chi2.json` |
| P1f | Show joint-sequence probabilities, not only one-step marginals | p.13 step 1 — "Show joint-sequence probabilities, not only one-step marginals" | `tables/sampler_joint.md`, `figures/T1_markov_joint.png` |
| P1g | Real-model split-prefill equivalence and cache-position consistency before timing | p.13 step 1 — "Check real-model split-prefill equivalence and cache-position consistency before timing the sampler" | `checks/real_model_cache.json` |
| P1h | Same-condition target-only reference; speculative verification logits vs plain target forward on a fixed prompt batch, numerical error reported (user) | p.15 Evidence — "same-condition target-only reference"; user | `checks/real_model_cache.json` (`verify_vs_full_forward`) |
| P2a | Original 0.5B draft vs target-only, γ ∈ {2,4}: per-prompt accepted/examined, accepted/proposed, mean accepted prefix per verification, target passes per output token, draft forward passes, GPU memory, EOS/truncation flags, paired time and tokens/s | p.13–14 step 2 — "record per-prompt accepted/examined proposals, accepted/proposed proposals, mean accepted prefix per verification, target passes/output token, actual draft forward passes, GPU memory, EOS/truncation flags, and paired time/tokens per second" | `spec/main_original.jsonl`, `tables/spec_main.md` |
| P2b | Separate warm-setup, prefill and steady decode; isolated draft/target decode cost at several prompt lengths | p.14 step 2 — "Record separate warm-setup, prefill and steady decode measurements, and isolated draft/target decode cost on several prompt lengths" | `spec/isolated_costs.json`, `tables/spec_costs.md` |
| P3 | Off-policy: teacher-rollout pool, forward KL, two seeds; teacher-generation cost; logs per T12 | p.14 step 3 | `distill/offpolicy_s*/`, `distill/teacher_pool_cost.json` |
| P4 | On-policy: as T13 | p.14 step 4 | `distill/onpolicy_s*/` |
| P5a | Forward KL, reverse KL, TV, greedy next-token agreement, expected acceptance 1 − TV for original / off / on drafts on the same prefix IDs, positions and token-weighted denominators | p.14 step 5 — "compute forward KL, reverse KL, TV, greedy next-token agreement, and expected one-token acceptance 1 − TV … with the same prefix IDs, positions, and token-weighted denominators" | `align/metrics.jsonl`, `tables/align_main.md` |
| P5b | On 3 fixed banks + required own-student banks; split by mathematics / familiar / held-out extraction and short vs long positions | p.14 step 5 — "Separate mathematics, familiar extraction templates, and held-out extraction templates, and distinguish short versus long response positions" | `tables/align_breakdown.md`, `figures/T3_align_by_position.png`, `tables/align_cross_eval.md` (each student on the other's frozen rollouts, paired bootstrap) |
| P5c | Training-seed dispersion and a small set of aligned prefix-level disagreements | p.14 step 5 — "Include training-seed dispersion and a small collection of aligned prefix-level disagreements" | `tables/align_seeds.md`, `tables/align_disagreements.md`, `tables/align_bootstrap.md` (off − on paired prompt bootstrap, per-seed direction; added after launch 2) |
| P6a | Merge each LoRA into a fresh FP16 0.5B backbone, one merged checkpoint per seed × method; merged vs unmerged logits on the same prompt batch, numerical error | p.14 step 6 — "Merge each LoRA adapter into a fresh FP16 0.5B backbone … Verify merged/unmerged logits against the same prompt batch and report numerical error" | `checks/merge_check.json` |
| P6b | Same sampler, same EOS-aware 120-prompt evaluation for original + 4 merged drafts at γ = 2, 4 | p.14 step 6 — "Use the same student-written exact sampler and the same EOS-aware 120-prompt evaluation for the original and all four merged drafts, at γ = 2, 4" | `spec/main_<draft>.jsonl` |
| P6c | Counterbalanced benchmark order; adjacent target-only timing for every condition | p.14 step 6 — "Counterbalance benchmark order and time an adjacent target-only implementation for every condition" | `spec/main_<draft>.jsonl` (`order`) |
| P6d | Compare acceptance, output tokens, target verification work, draft work, per-prompt throughput ratios, peak allocated memory | p.14 step 6 | `tables/spec_main.md` |
| P6e | Per-round synchronized timing: draft proposal, target verification, acceptance/residual sampling, cache rollback/advance; prefill and host overhead separately | p.14 step 6 — "Time each speculative round with synchronized timers separated into draft proposal passes, target verification, acceptance/residual sampling and cache rollback/advancement; report prefill and host overhead separately" | `spec/rounds_main_<draft>.jsonl`, `spec/rounds_fixed64_<draft>.jsonl`, `figures/T5_round_breakdown.png` |
| P6f | c, v_γ, projected Ŝ_γ, measured S_γ, break-even α (or its nonexistence) per γ | p.12 cost model; p.14 step 6 — "Compute c, vγ, model-projected ˆSγ, measured Sγ, and the break-even α (or its nonexistence)" | `tables/spec_speedup_model.md`, `figures/T6_speedup_pred_vs_meas.png` |
| P6g | One unmerged adapter timed separately (wrapper overhead), not primary | p.14 step 6 — "Time one unmerged adapter separately to quantify its wrapper overhead" | `spec/unmerged_timing.json` |
| P7a | Outcomes by mathematics / familiar / shifted extraction and by actual output-length bins | p.14 step 7 — "Report speculative outcomes separately for mathematics, familiar short-form extraction, and shifted-template extraction, and by actual output-length bins" | `tables/spec_by_workload.md` |
| P7b | Expected acceptance on common banks vs measured acceptance on each draft's speculative trajectories | p.14 step 7 — "Compare expected acceptance on the common prefix banks with measured acceptance" | `tables/expected_vs_measured.md`, `figures/T4_expected_vs_measured.png` |
| P7c | Standalone student accuracy with answer caps: math answer extraction, extraction-format compliance; never ranked by speculative outputs | p.14 step 7 — "Evaluate standalone student accuracy with the separate answer-appropriate token cap, recording mathematical answer extraction and extraction-format compliance" | `quality/standalone.jsonl`, `tables/quality.md` (incl. post-hoc lenient `gold_contained_posthoc` diagnostic), `tables/quality_bootstrap.md` |
| P7d | Deployment break-even including distillation + merging cost, from measured per-request savings/slowdown | p.14 step 7 — "Include the upfront distillation and adapter-merging cost in a deployment break-even calculation" | `tables/amortized_cost.md` |

## 5. What to watch for (p.14–15)

| # | Requirement | Source | Evidence |
|---|---|---|---|
| W1 | Stochastic acceptance, never greedy-argmax equality; residual and bonus kept | p.14 Watch — "Do not replace stochastic acceptance with equality of greedy argmax tokens or omit the rejection residual or bonus token" | `spec_sampler.py`, `checks/markov_chi2.json` |
| W2 | Expected acceptance on banks ≠ empirical acceptance along trajectories; report both | p.14 Watch | P7b |
| W3 | Equal scored tokens ≠ equal wall-clock; teacher pool + student generation in total cost; realised updates | p.14 Watch | T11, T13 |
| W4 | Student-prefix banks analysed with a fixed, named producing checkpoint; shared-prefix comparisons for causal claims | p.14 Watch — "analyze each with a fixed, named producing checkpoint, and report shared-prefix comparisons" | `banks/student_*` header, `align/metrics.jsonl` |
| W5 | Merged adapters for the primary runtime comparison | p.14 Watch | P6a/P6g |
| W6 | 64-token cap truncates maths: flag unextractable and truncated, never treat speed outputs as solutions | p.15 Watch — "flag unextractable and truncated responses, and never treat short speed-test outputs as completed mathematical solutions" | `quality/standalone.jsonl` (`truncated`, `extractable`) |
| W7 | End-to-end time and number of target calls; no tuning on the held-out bank | p.15 Watch — "Report end-to-end time and number of target calls … do not tune on the held-out bank" | `tables/spec_main.md` |

## 6. Required evidence (p.15)

| # | Requirement | Evidence |
|---|---|---|
| R1 | Sampler: 100k Markov χ² + negative control, rollback and bonus tests, EOS, target-only reference | `checks/markov_chi2.json`, `checks/toy_edge_cases.json`, `checks/real_model_cache.json`, `checks/real_exactness.json`, `checks/markov_exact_enumeration.json`; diagnostic only: `checks/markov_chi2_extra_seeds.json` (the fixed-seed γ = 4 rejection in `markov_chi2.json` stands as reported) |
| R2 | Distillation: paired loss vs teacher-scored-token curves; model and adapter parameter counts; teacher-rollout, student-rollout, scoring/training, merging costs; training-seed variation | `figures/T2_distill_curves.png`, `distill/*/param_counts.json`, `tables/distill_cost.md` |
| R3 | Alignment: common-prefix fKL/rKL/TV/expected acceptance for original/off/on on 3 shared banks + own-student banks; by workload and position; target-vs-speculative consistency | `tables/align_main.md`, `tables/align_breakdown.md`, `tables/align_bootstrap.md`, `tables/align_cross_eval.md`, `align/consistency_check.json` |
| R4 | Speculative: accepted/examined, accepted/proposed, accepted-prefix lengths, target passes/token, draft work, per-prompt tokens/s and latency, peak memory, γ = 2, 4, four-part round decomposition, measured vs predicted speedup, break-even α; paired bootstrap 95% CIs over prompts, seeds separate | `tables/spec_main.md`, `tables/spec_bootstrap.md`, `figures/T5_*`, `figures/T6_*` |
| R5 | Task/systems: EOS/truncation frequency, standalone correctness, merged vs unmerged timing/error, amortised training-cost comparison, matched-prompt qualitative continuations (fixed selection rule) | `tables/quality.md`, `checks/merge_check.json`, `spec/unmerged_timing.json`, `tables/amortized_cost.md`, `tables/qualitative.md` |

## 7. Deliverables and pre-submission checks (p.16)

| # | Requirement | Evidence |
|---|---|---|
| X1 | Code, configs, environment spec, selection scripts, example IDs, machine-readable per-condition/per-example results, README reproduction, attribution | `task3_speculative/`, `README.md` §Task 3, `results/task3/` |
| X2 | No large checkpoints committed (merged FP16 drafts stay on Kaggle; only LoRA adapters ≈ 4 MB each are kept) | `.gitignore`, `results/task3/distill/*/adapter_final.pt` |
| X3 | Training/calibration disjoint from held-out evaluation; checkpoints chosen without test results; sampler passed distributional and cache tests; timings match the implementation | `checks/train_test_disjoint.json`, `distill/checkpoint_selection.json`, `checks/*` |
| X4 | No report text written by the assistant | — |

## 8. Plots and tables (planned)

`T1_markov_joint.png` (exact vs empirical joint probabilities, correct vs negative control) · `T2_distill_curves.png` (loss vs scored tokens, 4 runs) · `T3_align_by_position.png` (TV / fKL by position bin and bank) · `T4_expected_vs_measured.png` · `T5_round_breakdown.png` (four-part round time + prefill/host) · `T6_speedup_pred_vs_meas.png` (Ŝ_γ vs α with measured S_γ and break-even) · `T7_throughput_by_workload.png`. Tables listed in the Evidence column above, each as `.md` + `.csv`.

## 9. Interpretations that need sign-off

* **[I1] Checkpoint rule (user decision).** The final checkpoint (update 157) is used for every method and seed, so nothing is selected. A development teacher bank (48 training-pool prompts: 32 GSM8K + 16 short-form, seeded sample, rollout seeds disjoint from the pool, bank-rule positions 1–64) records the token-weighted forward KL of the checkpoints at 25/50/75/100 % of the quota as a **diagnostic only**. The final checkpoint is the named producing checkpoint of each student's rollout bank.
* **[I2] Category interleaving.** Each category has its own seeded permutation (seed = training seed) and is cycled. The next presentation comes from the category with the smaller completed fraction of its quota; ties go to mathematics.
* **[I3] Exactly 256 tokens per update.** A response that crosses an update boundary is split. Its teacher log-probs are cached and the remaining positions are re-scored by the student after the step. Both methods therefore make 156 × 256 + 1 × 64 = 157 updates. Realised differences then come only from GradScaler-skipped steps, which are reported.
* **[I4] Teacher pool (user decision).** One teacher response per GSM8K pool prompt (500), and **12 distinct teacher samples per short-form prompt** (3,600, independent seeds `stable_seed(pool, id, k)`), caps 192/32. The pool is shared by both off-policy seeds, and its cost is reported once. The v-th off-policy visit of a prompt uses sample v mod K, so short-form presentations draw different teacher samples rather than repeating one response. On-policy samples a fresh student response at every presentation.
* **[I5] Prompt format.** As in the supplied bank script: the raw question or input as one user turn, with the default Qwen2.5 chat template (default system prompt) and `add_generation_prompt`. EOS = {`<|im_end|>`, `<|endoftext|>`}, and the EOS token is scored. Math correctness = last number in the response vs the GSM8K `####` answer. Extraction is correct on an exact match after strip. It is format-compliant when the response is a bare answer of the family's type (month name, integer, 2-letter code).
* **[I6] Speculative bank.** Own sampler, original draft, γ = 4, same 120 prompts, cap 192, T = 1. Positions are drawn with the supplied rule (`random.Random("PA4-banks-v1:6304:<pid>:<bank>")`, 8/8/16/16 per bin). Consistency is checked against the teacher bank on prefix statistics (target entropy, draft TV, length, EOS rate), by permutation test.
* **[I7] Own-student banks.** Generated by each run's *selected* merged checkpoint on the same 120 test prompts and positions rule. Off- and on-policy students of the same seed are evaluated on each other's banks, and all drafts are evaluated on all banks.
* **[I8] LoRA** is implemented in-repo (no `peft`): A initialised Kaiming-uniform(a = √5), B = 0, scale α/r = 2, seeded by the training seed. Merging is W ← W + 2·B·A in FP32, then cast to FP16.
* **[I9] Standalone accuracy.** T = 1, two repetitions, caps 512/32, generated in batches with per-row seeded sampling. The target is included as a reference.
* **[I10]** LR is constant at 3e-4 (no schedule is given).
* **[I11] Timing.** Speculative and target-only runs use batch 1 with a static KV cache, fixed shapes and CUDA sync per timed part. Order is counterbalanced: ABBA by prompt and repetition. Two repetitions use seeds `6304 + 1000·rep + prompt_index`.

## 10. Plan and T4 runtime estimates

Estimates assume batch-1 HF forwards at ≈ 28 ms/step for the 1.5B target and ≈ 20 ms/step for the 0.5B draft, because Python/kernel-launch overhead dominates on a T4. Math responses run ≈ 150–192 tokens and short-form ones ≈ 3–5. Budget ×1.5 for uncertainty.

| Stage | Work | Est. |
|---|---|---|
| `setup` | env, lock, GSM8K train/test materialisation at the locked revision, tokenizer/template agreement, train/test disjointness | 5 min |
| `banks` | `setup_data.py --prefix-banks` (teacher + original draft, 120 prompts, cap 192) | 15 min |
| `sampler_check` | **full-size** Markov χ² (100,000 sequences per configuration: correct γ = 2, 4; negative controls residual := p and no target rollback; CPU), toy edge cases, real-model cache checks and 2-token joint test | 15 min |
| `costs` | isolated draft/target decode and verify cost at prompt lengths 128/256/512 (warm-up 3, reps 20) | 5 min |
| `spec_original` | 120 prompts × γ{2,4} × 2 reps, spec + adjacent target-only (cap 64) + 24-prompt fixed-64 diagnostic | 30 min |
| `spec_bank` | exact-speculative bank, original draft, γ = 4, cap 192 | 8 min |
| `teacher_pool` | 500 math + 3,600 short-form teacher responses (batched, per-row seeded) | 12 min |
| `dev_bank` | 48 dev teacher rollouts | 2 min |
| `distill_off` ×2 | 40k scored tokens each (teacher scoring + student fwd/bwd, ≈ 2.7k presentations) | 2 × 12 min |
| `distill_on` ×2 | the same plus sequential student rollouts at the current checkpoint | 2 × 30 min |
| `select` | final checkpoint (fixed rule); dev fKL of 4 checkpoints × 4 runs as diagnostic | 10 min |
| `merge` | merge 4 adapters, merged vs unmerged logits | 3 min |
| `student_banks` | 4 own-student banks (batched) | 15 min |
| `align` | 7 banks × (target + 5 drafts) full-vocab metrics | 15 min |
| `spec_distilled` | 4 merged drafts × (main + fixed-64) | 4 × 30 min |
| `unmerged` | 1 adapter unmerged, 24 math prompts, γ{2,4} | 8 min |
| `quality` | standalone accuracy: target + 5 drafts × 2 reps, caps 512/32 (batched) | 15 min |
| `analysis` | CPU tables, bootstrap, figures | 3 min |
| **Total** | | **≈ 5.3 h (≈ 8 h with ×1.5)** |

**12 h risk.** On-policy distillation (sequential rollouts) and the post-distillation speculative benchmarks dominate. A single launch could approach 12 h if per-step overhead is twice my estimate, so the work is split into two launches. Every stage is resumable: per-prompt rows are appended, and LoRA, optimizer, GradScaler and RNG state are checkpointed every 16 updates. A timeout therefore costs at most one chunk.

* **Launch 1 (≈ 3 h, ≤ 4.5 h):** setup, banks, sampler_check, costs, spec_original, spec_bank, teacher_pool, dev_bank, distill_off ×2, distill_on ×2, select, merge, analysis.
* **Launch 2 (≈ 3 h, ≤ 4.5 h):** student_banks, align, spec_distilled, unmerged, quality, analysis. Launch-1 results come back as an input dataset, re-gzipped after restore (the Task 2 lesson).
* **Deadline 30 Nov.** Launch 1 tonight (27 Nov) and launch 2 on 28 Nov leave 29–30 Nov for the report. Kaggle's weekly GPU quota (30 h) suffices. If launch 1 overruns, `distill_on` resumes from its last checkpoint in launch 2.
