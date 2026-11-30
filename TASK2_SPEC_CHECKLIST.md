# Task 2 (Attention and Context Memory) — specification checklist

Source: `ATML_PA4.pdf` (16 pages). References are `p.<page> <section> — "<quoted phrase>"`.
"SEC" = *Shared Experimental Conventions* (p.2). Data repo: `atml-pa4-datasets` @ `6a0a9ec` (README, docs/DATA_FORMATS.md,
docs/REPRODUCIBILITY.md, scripts/mqar_generator.py, scripts/setup_data.py).
Column **Evidence** names the file in `results/task2/` that will hold it (filled in after the run).

## 0. Shared conventions (apply to every Part)

| # | Requirement | Source | Evidence |
|---|---|---|---|
| S1 | `transformers==4.57.1`, `huggingface_hub==0.36.2` for the cache experiments | p.2 SEC — "Use transformers==4.57.1 and huggingface_hub==0.36.2 for the cache-editing experiments" | `environment.json` |
| S2 | Reference seed 6304; extra seeds only where specified (Part B: 6304/6305/6306) | p.2 SEC; p.7 Part B — "run seeds 6304, 6305, 6306" | `config.json` |
| S3 | Record checkpoint revision, tokenizer, torch/transformers versions, CUDA device, precision, dataset-selection IDs, attention backend | p.2 SEC — "Record the exact pretrained checkpoint revision, tokenizer, …" | `environment.json`, `local_source_revisions.json`, `data_manifest.json` |
| S4 | No change of models, splits, budgets or scoring rules between matched comparisons | p.2 SEC — "Do not change models, data splits, optimization budgets, or scoring rules" | `config.json` (single source) |
| S5 | Latency: warm-up, CUDA synchronize around timed ops, fixed shapes for matched methods, report unit and repetitions | p.2 SEC — "warm up the relevant path, synchronize CUDA …" | every `*timing*` record has `unit`, `warmup`, `reps`, `all_ms` |
| S6 | Separate preprocessing/calibration, training, prefill, decode, postprocessing | p.2 SEC — "Separate preprocessing/calibration, training, prefill, decode …" | Part B `train_log`, Part C per-prompt `timing` |
| S7 | Distinguish logical/packed storage from GPU allocation; theoretical arithmetic reduction from measured speedup | p.2 SEC — "Distinguish logical or packed storage from GPU allocation …" | Part B `resources_theoretical.json` vs measured columns (from `runs/*/train_summary.json`) in `tables/partB_resources.md`; Part C `packed_bytes` vs `peak_allocated` |
| S8 | For dev/calibration subsets save selected IDs, token windows, seeds, prompt templates | p.2 SEC — "save the selected IDs, token windows, random seeds, and prompt templates" | `data_manifest.json`, `partC/prompt_template.json`, `partB/b3_selection.json` |
| S9 | Never use held-out test outcomes to choose attention variants or parameters | p.2 SEC — "Do not use held-out test outcomes to choose … attention variants" | `partB/b3_selection.json` (dev only); Part C uses only fixed parameters |
| S10 | Report all specified conditions incl. failed runs / OOM | p.2 SEC — "Report all specified conditions, including runs that fail … or exceed memory limits" | OOM rows kept in Part A tables; Part B `did_not_learn` flag |
| S11 | Data: Task 2 needs only the bundled files (`data/mqar/*`, `data/kv_retrieval/*`); `--public` is Task 1, `--prefix-banks` is Task 3 | data README "Provided data by task" | notebook does **not** run `--prefix-banks` |

## 1. Part A — attention operators (p.7 "Part A", p.8–9 steps A1–A3)

| # | Requirement | Source | Evidence |
|---|---|---|---|
| A0 | Identical synthetic Q,K,V; B=2, H=4, d_h=64; L ∈ {256,512,1024,2048,4096,8192}; FP16 and FP32 "as supported" | p.7 Part A | `partA/tensors_spec.json` |
| A0b | Compare outputs **and gradients** vs dense FP32 reference at feasible lengths; benchmark larger shapes without forcing an infeasible dense baseline | p.7 Part A — "benchmark larger shapes without forcing an infeasible dense baseline" | `partA/correctness.jsonl` (rows marked `oom`/`skipped_infeasible`) |
| A0c | 10 warmed-up repetitions per supported condition | p.7 Part A — "Run ten warmed-up repetitions" | `partA/bench.jsonl` (`reps=10`) |
| A0d | Record the actual SDPA backend, do not assume | p.7 Part A — "Record the actual SDPA backend" | `partA/sdpa_backends.json` (forced-backend probe + profiler kernel names of default dispatch) |
| A1a | Dense: explicit QKᵀ, causal mask, stable softmax, ×V | p.8 A1 | `task2_attention/attention.py::dense_attention` |
| A1b | Verify causality by perturbing future K,V | p.8 A1 — "Verify causality by perturbing future keys and values" | `partA/causality.json` |
| A1c | Output error and backward-gradient error vs FP32 reference | p.8 A1 | `partA/correctness.jsonl` |
| A1d | Edge cases: all-masked rows, extreme scores | p.8 A1 — "selected all-masked or extreme-score edge cases" | `partA/edge_cases.json` |
| A2a | Exact blockwise online-softmax forward without the full score matrix | p.8 A2 | `attention.py::tiled_attention` |
| A2b | Verify across tile sizes and dtypes; numerical stability; intermediate storage | p.8 A2 | `partA/tile_sweep.jsonl`, `partA/intermediate_storage.json` |
| A2c | Forward/backward timing vs dense | p.9 A2 | `partA/bench.jsonl` |
| A2d | If backward uses autograd and stores intermediates, report it; do not call it FlashAttention | p.9 A2 | README + `partA/bench.jsonl` field `impl_note` |
| A3a | SDPA on identical tensors with dispatched/forced backend | p.9 A3 | `partA/sdpa_backends.json` |
| A3b | Forward latency, full fwd+bwd time, peak allocated **and reserved** memory, output/gradient agreement | p.9 A3 | `partA/bench.jsonl` |
| A3c | Note unsupported backends / OOM explicitly | p.9 A3 | `partA/sdpa_backends.json`, `partA/bench.jsonl` (`status`) |
| A-ev1 | Output and gradient error by dtype/length | p.10 Req. Evidence "Exact attention" | `tables/partA_errors.md`, `figures/A1_errors.png` |
| A-ev2 | Latency vs length; allocated-memory curves | p.10 | `figures/A2_latency_memory.png` |
| A-ev3 | Compact backend / unsupported-operation table, fwd+bwd distinguished from fwd-only | p.10 | `tables/partA_backends.md`, `tables/partA_bench.md` |

## 2. Part B — associative recall (p.7–8 "Part B", p.9 steps B1–B3)

**Fixed model** (p.7): decoder-only, 2 pre-norm blocks, hidden 128, 4 heads × 32, 4× MLP, learned token embeddings,
sinusoidal positions, vocab 256. Identical projections/normalisation/optimizer/budget across methods; only the attention
operator changes.

**Fixed training protocol** (p.7 table): AdamW peak LR 8e-4, wd 0.01; batch 32; 4,500 updates; 200 warm-up then linear
decay to 15 % of peak; global-norm clip 1.0; checkpoint evaluation at 500/1000/1500/2000/3000/4500; seeds 6304/6305/6306.

| # | Requirement | Source | Evidence |
|---|---|---|---|
| B0a | Use the supplied MQAR generator, T=256; verify its invariant checks before training | p.7 — "verify its invariant checks before training" | `partB/generator_checks.json` |
| B0b | Keep supplied disjoint train/dev/test streams; test = 1,024 frozen sequences per (K, regime) | p.7 | `data_manifest.json` (stream index ranges, file SHA-256) |
| B0c | Save source pos, query pos, answer ID, distance per query | p.7 | per-query test predictions `partB/runs/<run>/test_queries.npz` |
| B0d | Query-position classification, CE only at query positions, masked elsewhere | p.7 | `mqar_model.py`, unit test |
| B0e | Report chance 1/64 and 1/K random-choice baseline | p.7 | `tables/partB_accuracy.md` |
| B0f | Regimes near (<64), far ([128,250]), mixed ([1,250]) + bins [0,32),[32,64),[64,128),[128,256) | p.7–8 | `tables/partB_distance_bins.md` |
| B0g | Report 2(W−1)=126 architectural access limit, not as training failure | p.8 | `partB/reachability.json` (exact 2-layer reachability per architecture) |
| B0h | Use the known source position, never infer distance from query position | p.8 | evaluation reads `source_positions`/`distances` |
| B0i | Theoretical attention pair counts and state bytes at T=256 | p.8 | `partB/resources_theoretical.json` |
| B0j | Forward-only inference sweep T ∈ {256,1024,4096,8192}, fixed random embeddings, matched B,H,d; state when dense masks / linear prefix tensors are materialised | p.8 | `partB/inference_sweep.jsonl` (`impl` field says `dense_bool_mask` / `cumsum_prefix_tensor` / `chunked`) |
| B0k | Preserve learning curves and final checkpoint for every run | p.7 | `partB/runs/<run>/train_log.jsonl`, `dev_curve.jsonl`, `final.pt` |
| B1a | Dense causal, mixed regime, K=4,8,16 | p.9 B1 | runs `dense_mixed_K{4,8,16}_s*` |
| B1b | Dense K=16 near-only control | p.9 B1 | `dense_near_K16_s*` |
| B1c | Sliding window W=64, near-only, K=4,8,16 | p.9 B1 | `window_near_K{4,8,16}_s*` |
| B1d | Sliding window W=64, mixed, K=16 | p.9 B1 | `window_mixed_K16_s*` |
| B1e | Evaluate every model on the same near/far/mixed test sets | p.9 B1 | every run evaluated on all 9 (K, regime) test cells |
| B1f | Isolation control: learned dense model + W=64 mask at test time only vs separately trained window model | p.9 B1 | `partB/runs/<dense run>/posthoc_summary.json` + `posthoc_queries_window_test.npz`; `tables/partB_mask_controls.md` |
| B1g | Report any failure to learn | p.9 B1 | `did_not_learn` flag in `tables/partB_runs.md` |
| B2a | Causal ELU+1 linear attention, mixed, K=4,8,16 | p.9 B2 | `linear_mixed_K{4,8,16}_s*` |
| B2b | Mixed local/dilated, K=4 and 16: 2 heads W=64, 2 heads offsets {0,4,…,252}, causal, every block | p.9 B2 | `dilated_mixed_K{4,16}_s*` |
| B2c | Compare near/far accuracy, loss, runtime, candidate positions per query | p.9 B2 | `tables/partB_resources.md` |
| B2d | Dense boolean mask allowed for correctness, but not described as an efficient sparse kernel | p.9 B2 | README, `impl` labels |
| B3a | One intervention motivated by observed results, K=16, all 3 seeds, 4,500 updates, within 5 % of baseline trainable params | p.9 B3 | `partB/b3_selection.json`, runs `b3_*` |
| B3b | Same final-test sets; state a prediction **before** evaluation | p.9 B3 | `partB/b3_prediction.json` (written before its test eval runs; timestamped) |
| B3c | Report extra persistent state, attended positions / state dims, development-selection rule | p.9 B3 | `partB/b3_selection.json`, `resources_theoretical.json`. The seed-6304 run of the chosen candidate is **both the h_loc selection run and one of the three reported seeds** (selection uses development accuracy only; noted in `b3_selection.json` and the README) |
| B3d | If persistent compressed state: match total state bytes per layer (incl. local buffer) to the linear comparator; document adjustments | p.9 B3 | `resources_theoretical.json` (`state_bytes_per_layer`) |
| B-ev1 | Learning curves for every trained mechanism | p.10 | `figures/B1_learning_curves.png` |
| B-ev2 | near/far/mixed accuracy by number of pairs | p.10 | `tables/partB_accuracy.md`, `figures/B2_accuracy_by_K.png` |
| B-ev3 | Distance-by-load heatmap, identifying training K per model | p.10 | `figures/B3_distance_load_heatmap.png` |
| B-ev4 | Train-versus-test mask controls | p.10 | `tables/partB_mask_controls.md` |
| B-ev5 | Separate theoretical vs measured resource costs | p.10 | `tables/partB_resources.md` |
| B-w1 | Verify the dense gate and show training curves before interpreting others | p.10 Watch For | `tables/partB_runs.md` (dense rows first) |

## 3. Part C — pretrained KV memory (p.8 "Part C", p.9–10 steps C1–C5)

**Fixed setup**: `Qwen/Qwen2.5-1.5B-Instruct`, FP16, greedy, same prompt format for all policies; 180 frozen prompts
(2 lengths × 3 positions × 3 distractor counts × 10); evidence character spans are evaluation-only.
Budget = actual serialized bytes of the uniform INT4 channel-wise-K/token-wise-V cache, per case, at the point the
pre-question context cache is compressed. Groups of 64 elements, FP16 scale + FP16 offset (4 B), packed payload;
trailing L mod 64 tokens stay FP16.
M_b(L) = 2·nℓ·Hkv·dh·[⌊L/64⌋(64b/8 + 4) + 2(L mod 64)],  M16(L) = 4·nℓ·Hkv·dh·L  (p.8).

| # | Requirement | Source | Evidence |
|---|---|---|---|
| C0a | Use the supplied JSONL; do not regenerate or relabel prompts | p.8 Part C | `data_manifest.json` (SHA-256 of the file) |
| C0b | Record actual encoded lengths after tokenizer + chat template | p.8 | `partC/results.jsonl` (`n_context`, `n_suffix`; n_tokens = n_context + n_suffix); full encodings in `partC/prompts.jsonl.gz`, regenerated by `c_prep` and not committed |
| C0c | Fixed deterministic answer extractor | p.8 | `kv_eval.py::extract_code`, unit test |
| C0d | Importance policies never see the code or evidence coordinates | p.8 | scoring function signature takes only cache + suffix queries |
| C0e | Final-test prompts distinct from any dev prompts used to fix retention parameters | p.8 | no dev selection is performed (all parameters fixed a priori) — recorded in `partC/policy_config.json` |
| C0f | Shared decode-time component (question suffix + generated tokens) reported separately and included in total live cache memory | p.8 | per-prompt `bytes.shared_decode`, `bytes.total_live` |
| C0g | Count physical packing/padding, separately stored indices, FP16 residual in every method's total | p.8 | per-prompt `bytes.*` breakdown |
| C0h | Eviction: largest legal number of FP16 positions with bytes ≤ INT4 budget | p.8 | `budget.py`, unit test, `n_kept` per prompt |
| C0i | Same accounting for the hybrid (low-bit groups, metadata, indices, FP16) | p.8 | `budget.py::hybrid_plan` |
| C0j | Realized fraction of full FP16 bytes for every prompt | p.8 | per-prompt `frac_of_fp16` |
| C1a | Full-forward logits vs split prefill/decode logits | p.9 C1 | `partC/c1_validation.json` |
| C1b | 100 % retention reproduces ordinary generation within tolerance; all logits finite | p.9 C1 | `partC/c1_validation.json` |
| C1c | Cache editing preserves original absolute RoPE positions; consistent physical cache length when appending | p.9 C1 | unit test (edited cache == full forward with 4-D mask hiding evicted tokens) + real-model check in `c1_validation.json` |
| C1d | Full-cache retrieval accuracy on every prompt cell before interpreting compressed variants | p.9 C1 | `tables/partC_by_cell.md` (column `fp16_full`) |
| C2a | Sink+recent FP16 retention (locality baseline) | p.9 C2 | policy `evict_sink_recent` |
| C2b | Question-aware FP16 retention using attention from the final question suffix | p.9 C2 | policy `evict_question` |
| C2c | 8 sink + 64 recent safeguards in both; QA fills with highest-ranked, sink+recent with most recent | p.9 C2 | `policy_config.json`, unit test |
| C2d | Keep SDPA model for generation; compute masked FP32 attention from extracted query projections against cached (RoPE'd) keys | p.9 C2 | `kv_policies.py::question_scores`; validated against SDPA output in `c1_validation.json` |
| C2e | State whether retention is shared across heads/layers; count stored elements accordingly | p.9 C2 | `policy_config.json` (`shared_across_layers_and_heads: true`). **Deliberate simplification of SnapKV** (which selects per layer/head), documented in the README; the single int16 index list is counted **once** in the budget (`kv_budget.py`, unit test `test_hybrid_plan_fits_and_is_maximal`) |
| C3a | INT4, group 64: token-wise K & V vs channel-wise-K / token-wise-V | p.9 C3 | policies `int4_tokenwise`, `int4_kivi` |
| C3b | Same rounding rule, scale/offset convention, FP16 trailing-token rule; verify budget with actual packed bytes | p.9 C3 | `kv_quant.py`, per-prompt `packed_bytes_measured == formula` |
| C3c | Reconstruction error for K and V separately; teacher-forced logit divergence; free-running accuracy | p.9 C3 | per-prompt `recon_err_k`, `recon_err_v`, `tf_kl`, `correct` |
| C3d | Quantisation applies to prompt cache and consistently to subsequently generated entries | p.9 C3 | streaming re-quantisation when a 64-token group completes (`kv_quant.py::QuantStream`) |
| C4a | Hybrid: 8 sink + 64 recent FP16, extra question-aware FP16 positions, rest channel-K/token-V INT2 | p.9 C4 | policy `hybrid_int2` |
| C4b | Low-precision positions in complete 64-element groups; incomplete residual FP16 | p.9 C4 | `budget.py::hybrid_plan`, unit test |
| C4c | Include metadata, indices, padding, FP16 payload when choosing the number of FP16 positions; never exceed budget | p.9–10 C4 | unit test + per-prompt assertion |
| C4d | Report chosen precision allocation and extra selection/reordering cost | p.10 C4 | per-prompt `n_fp16_selected`, `n_fp16_residual`, `n_int2`, `timing.score_ms`, `timing.compress_ms` |
| C5a | Five compressed configs vs unchanged FP16 on identical prompts | p.10 C5 | `partC/results.jsonl` (6 rows per prompt) |
| C5b | Exact match, reference-answer NLL, post-prefill logit KL, evidence-token retention (eviction + hybrid FP16 set), realized packed bytes, scoring/preprocessing time, prefill time, decode time, peak allocated memory | p.10 C5 | per-prompt fields |
| C5c | Paired bootstrap over prompts, ≥ 2,000 resamples, for principal accuracy differences | p.10 C5 | `tables/partC_bootstrap.md` (10,000 resamples) |
| C5d | Independent packed encode/decode benchmark at batch 1 and 8, both lengths, ≥ 10 warmed synchronized reps: pack time, unpack/dequant time, serialized bytes, decode-step latency with unpacking vs FP16 at matched shapes | p.10 C5 | `partC/c5_codec_bench.jsonl` (launch 1: 4096 x batch 8 OOM in the direct batch-8 prefill, record kept; re-run in launch 2 with a replicated batch-1 prefill) |
| C5e | Aggregate accuracy over the full paired prompt set; per-cell (10 prompts) only descriptive | p.10 C5 | tables label cells "descriptive" |
| C5f | Distinguish packed storage from allocated GPU memory when dequantising before SDPA | p.10 C5 | `tables/partC_systems.md` |
| C-w1 | Eviction after full prefill does not reduce prefill peak memory; global token vs per-head selection | p.10 Watch For | prefill peak reported separately |
| C-w2 | SnapKV-inspired scoring is simplified; attribute accordingly | p.10 | README |
| C-w3 | FP16 reference wrong → keep in unconditional accuracy, also report accuracy conditional on reference correctness | p.10 | `tables/partC_main.md` (both columns) |
| C-ev1 | Single matched-INT4-budget table: 2 evictions, 2 INT4 layouts, hybrid, FP16: accuracy, answer likelihood, logit divergence, retained evidence, packed bytes | p.10 | `tables/partC_main.md` |
| C-ev2 | Breakdown by context length, evidence position, distractor count; paired CIs for principal differences | p.10 | `tables/partC_breakdown.md`, `tables/partC_bootstrap.md`, `figures/C1_accuracy_breakdown.png` |
| C-ev3 | Systems: prefill, scoring and decode times; calculated/serialized size vs allocated memory; codec + decode-step timing at batch 1/8, both lengths | p.10 | `tables/partC_systems.md`, `tables/partC_codec.md`, `figures/C2_codec.png` |
| C-diag | **Diagnostic, not a required condition** (added for launch 2, tunes nothing): support or refute the key-outlier explanation of the `int4_tokenwise` collapse. Per layer, per-channel max/mean abs of K and V, top/median channel ratio, INT4 token-wise vs channel-wise reconstruction error for K and V, on a fixed subset (case 00 of each of the 18 cells; rule in `config.C_OUTLIER_CASES`, fixed before running) | user request after launch 1 | `partC/kv_outlier_diagnostic.json`, `tables/partC_kv_outlier.md`, `figures/C4_kv_outlier_diagnostic.png` |
| C-ev4 | Small fixed set of aligned generations with evidence spans, FP16 selections and token-selection masks | p.10 | `tables/partC_qualitative.md`, `figures/C3_selection_masks.png` |

## 4. Research questions (p.11) — analysis outputs that feed them

| RQ | Needs | Evidence |
|---|---|---|
| RQ1 | fidelity, backward cost, memory vs L for dense/tiled/SDPA | Part A tables + figures |
| RQ2 | local / dilated / content-selected / linear vs distance and K; persists after controlling for training & selection | Part B accuracy, bins, heatmap, mask controls, post-hoc top-k diagnostic, reachability |
| RQ3 | eviction vs full-context quantization vs hybrid at matched bytes; K/V grouping effect; NLL and evidence retention beyond EM | Part C main + breakdown + bootstrap |
| RQ4 | prefill cost, importance-estimation cost, grouping, codec cost, decode overhead vs nominal ratios | Part C systems + codec; Part A/B measured vs theoretical |

## 5. Report / deliverables (p.15–16) relevant to code

* Machine-readable per-condition / per-example results, configs, example IDs, environment spec, README with
  reproduction + attribution; no raw datasets or large checkpoints committed (p.16 Deliverables). → `results/task2/`,
  `.gitignore` excludes `*.pt` and the training-stream cache.
* Every displayed number traces to a saved file or command (p.16 "Before You Submit").
* Qualitative examples: describe selection rule, matched IDs (p.16). → rules fixed in `config.py` before any run.
* **The report text is written by the student** (p.1 AI policy). Nothing in this repo is report prose.

## 6. Ambiguities and the interpretation chosen

1. **Training stream per seed.** Seed *s* uses generator indices `[(s−6304)·144000, (s−6303)·144000)` of the `train`
   split (32 × 4,500 = 144,000 sequences). The same stream is used by every architecture at that seed (matched),
   and different seeds see disjoint data. Seeds also set initialisation and batch order.
2. **Output space.** The head maps to the 256-token vocabulary (as an LM head would). Cross-entropy and argmax use
   only the 64 value logits (IDs 128–191), so the classifier's label space is exactly the 1/64-chance space the brief
   names.
3. **Evaluation grid.** Every trained model is evaluated on all 9 frozen test cells (K ∈ {4,8,16} × near/far/mixed,
   1,024 each). This covers "the same near, far, and mixed test sets" and the distance-by-load heatmap.
4. **Checkpoint evaluation.** At updates 500…4,500, accuracy is measured on the supplied development split only. The
   final checkpoint (4,500) is the one tested; there is no checkpoint selection.
5. **"Did not learn".** Defined in advance as final dev accuracy on the trained (K, regime) < 2 × (1/K random-choice
   baseline). It is only a flag: the run is kept and reported.
6. **Weight decay** 0.01 is applied to all parameters (literal reading of the table). Warm-up is linear from 0 to
   peak over 200 updates, then linear decay to 0.15 × peak at update 4,500.
7. **Window definition.** Query *i* attends to *j ∈ [i−63, i]*. The generator's "distance" is query − key position;
   the value token sits at key + 1. So every near-regime value is inside one window, and far values (≥ 127 tokens
   back) are outside the 126-token two-layer path limit.
8. **Dilated heads.** Heads 0–1 are local (offsets 0…63). Heads 2–3 attend to *i − o* for o ∈ {0,4,…,252} when
   *i − o ≥ 0*. This holds in both blocks. Per-query records allow an accuracy breakdown by (value-distance mod 4).
9. **Linear attention.** φ = ELU+1 on per-head q, k (dim 32), ε = 1e-6, FP32 state. Training uses the exact causal
   parallel form via cumulative sums, which materialises a T×32×32 prefix tensor per head; this is reported. A chunked
   form and the recurrent form are implemented for equivalence tests and for the inference sweep.
10. **Content-selected top-k (RQ2): post-hoc diagnostic only.** No trained top-k model is required. A **post-hoc** test-time top-k
    (k ∈ {8,16,32,64}, scores computed densely) on the trained dense models is added as a labelled diagnostic,
    next to the test-time-window control. It is stored in separate `posthoc_*` files, labelled "POST-HOC DIAGNOSTIC" in every table, and is not a required condition.
11. **B3 intervention (to confirm after B1/B2 results).** The default is a *state-matched hybrid*: in each block,
    h_loc heads use exact softmax over a short local window of w tokens and the other heads use ELU+1 linear
    attention. Its per-layer persistent state (linear S, z + local K/V buffer, FP32) is matched to the 4-head linear
    comparator (4·(32·32+32) = 4,224 values). That gives w = 16 for both h_loc = 1 and 2, i.e. 4,160 ≤ 4,224 values,
    with the 64-value slack documented. The parameter count is identical (same projections). Development rule:
    h_loc ∈ {1, 2} is chosen by mixed-regime dev accuracy at seed 6304, K=16, final checkpoint; ties go to fewer
    local heads. The prediction is written to file before test evaluation. This choice is motivated by Zoology/Based
    (linear attention lacks precise local token-shift and binding). It is **finalised only after inspecting the B1/B2
    training results**, which is why `b3_*` stages run in a second Kaggle launch.
12. **Part C prompt split.** The chat template is applied once to the whole user message. The "context" is every
    token before the token that starts `QUESTION_BEGIN`; the "suffix" is the rest (question line, `<|im_end|>`, the
    assistant header). Pipeline per policy:
    (i) FP16 prefill of the context, shared and timed once per prompt;
    (ii) question-aware policies run a *scoring pass*: the suffix runs against the full FP16 context cache, query
         projections are captured by hooks, and the cache is then cropped back to the context;
    (iii) the context cache is compressed;
    (iv) the suffix is run on the compressed cache with the original position IDs;
    (v) greedy decoding.
    "Post-prefill logit KL" is measured at the last suffix position (first answer token).
13. **Question-aware score.** FP32 softmax attention probabilities from every suffix query to every context key
    (causal row including suffix keys) are averaged over suffix queries, all 12 query heads and all 28 layers, then
    smoothed with a width-7 average pool (SnapKV default). One ranking is **shared across all layers and heads**. This is a deliberate simplification of SnapKV's per-layer/per-head selection (see README).
    indices are stored once as int16 (2 B each). Sink+recent needs no index list (8 B for two int32 boundaries
    counted).
14. **Reference answer / extractor.** The reference answer is the 5 gold code digit tokens. NLL is the mean over those
    tokens, teacher-forced. Teacher-forced KL is measured at the same positions. Greedy output is capped at 16 new
    tokens. Extractor: first standalone 5-digit run (`(?<!\d)\d{5}(?!\d)`); exact match against the code string.
15. **Quantiser.** Asymmetric: offset = group min (FP16), scale = (max−min)/(2^b−1) (FP16, with 0 replaced by 1),
    code = clamp(round_half_even((x−offset)/scale), 0, 2^b−1). The zero point is the FP16 float offset (no integer
    zero point). Codes are bit-packed little-endian, 2 per byte (INT4) or 4 per byte (INT2). Token-wise layout groups
    64 contiguous channels within one head and one token (d_h = 128 → 2 groups). Channel-wise-K groups 64
    consecutive tokens of one channel.
16. **Generated tokens.** For the two INT4 layouts, appended (suffix + generated) tokens join the FP16 residual. Each
    time the residual reaches 64 tokens that group is quantised (KIVI-style streaming). For eviction and the hybrid,
    appended tokens stay FP16 (no further eviction during the ≤ 16-token decode). Byte totals at the end of decoding
    are reported per prompt.
17. **Compute path.** Quantised entries are dequantised to FP16 for SDPA (a fake-quantised working cache). Bytes
    come from real packed buffers. Each prompt checks that `unpack(pack(x))` is bit-identical to the working cache.
18. **Part A.** Reference = dense FP32, plus FP64 dense at L ≤ 2048 to give the FP32 error floor. Tile sizes
    {32, 64, 128, 256} are used for verification; tile 128 for timing (fixed in advance). Infeasible
    configurations are attempted and recorded as `oom`, never silently dropped. "All-masked" edge case: an
    additional key-padding mask that removes every key from some rows; the convention is output 0 / zero gradient,
    applied identically to dense and tiled; SDPA's behaviour is recorded as-is.
19. **Part B inference sweep.** B = 8, H = 4, d = 32 at T ∈ {256, 1024, 4096, 8192}. Operators: dense SDPA causal,
    window (bool mask), dilated (bool mask), linear (cumsum prefix), linear (chunked, 64), and the B3 hybrid.
20. **Part C development prompts.** None are supplied, and none are needed: every retention parameter (8 sinks, 64
    recent, budget, group size, pooling width, aggregation) is fixed by the brief or above, before any run. Nothing is
    tuned on the 180 prompts.
21. **Qualitative selection rules (fixed now).**
    * Part C: case index `00` of each (length × position) cell at 8 distractors, i.e. 6 prompts.
    * Part B: the first 2 test sequences of `mixed`/K=16 for every K=16 model (`tables/partB_qualitative.md`).
