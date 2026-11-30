# ATML PA4 — Efficient LLM Inference

EE-5102 / CS-6304, Fall 2026. Code, configurations and saved results for all three tasks: **Task 1** (model compression), **Task 2** (attention and context memory) and **Task 3** (draft-model distillation for speculative decoding).

```
task1_compression/     Task 1: pruning (P1/P2/P3, 2:4) and weight quantization (Q1/Q2/Q3)
notebooks/kaggle_task1.ipynb   end-to-end Kaggle (T4) runner for Task 1
results/task1/         Task 1 outputs (per-condition JSON/JSONL, tables, figures)
task2_attention/       Task 2: exact/tiled/SDPA attention (A), MQAR with sparse/linear attention (B), KV-cache compression (C)
notebooks/kaggle_task2.ipynb   Kaggle (T4) runner for Task 2 (two launches)
results/task2/         Task 2 outputs
task3_speculative/     Task 3: exact speculative sampler, off/on-policy LoRA distillation, prefix banks, benchmarks
notebooks/kaggle_task3.ipynb   Kaggle (T4) runner for Task 3 (two launches)
results/task3/         Task 3 outputs (incl. the four final LoRA adapters, distill/*/adapter_final.pt)
TASK2_SPEC_CHECKLIST.md, TASK3_SPEC_CHECKLIST.md   every requirement with its PDF source and evidence file
report/                LaTeX source of the PDF report (NeurIPS 2025 style) and the scripts that build its numbers and figures
report/ATML_PA4_report.pdf   the compiled report
```

### Report

Every number in the report is a LaTeX macro generated from the saved files in `results/`, and every figure is redrawn from them:

```
python report/derive_diagnostics.py   # post-hoc aggregates -> report/derived/diagnostics.json
python report/make_numbers.py         # results/ -> report/numbers.tex and report/tables/*.tex
python report/make_figures.py         # results/ -> report/figures/*.pdf
python report/verify_numbers.py       # re-reads every source and checks every macro and table cell (expects 0 problems)
cd report && tectonic main.tex        # or upload the report/ folder to Overleaf
```

`report/NUMBER_SOURCES.md` lists the source file and field behind each macro.

**Not in this repository** (see `.gitignore`): the course handout `ATML_PA4.pdf`; model checkpoints other than the four final Task 3 adapters (merged FP16 drafts, intermediate adapters, `resume.pt` optimiser states); and verbatim dataset copies that the setup stages regenerate from the saved IDs: `results/task3/data/gsm8k_{train,test}.jsonl` and `results/task2/partC/prompts.jsonl.gz`. Without the latter, `analyze_task2.py` skips the Part C qualitative table and the C3 mask figure. The committed versions of both are the ones produced by the run. Every other Part C table reads only the committed per-prompt results, and the actual encoded lengths are kept there (`partC/results.jsonl`: `n_context`, `n_suffix`).

## Environment

* `transformers==4.57.1`, `huggingface_hub==0.36.2`, `datasets>=3,<5`, PyTorch with CUDA (developed against torch 2.x), `numpy`, `matplotlib`.
* Data comes from the course repository [`atml-pa4-datasets`](https://github.com/AbDu11aHHH/atml-pa4-datasets) (`python scripts/setup_data.py --public`). Its `data/local_source_revisions.json` pins the dataset and model commits. A copy is saved with the results.
* Reference seed: 6304. Model: `Qwen/Qwen2.5-1.5B` (base), FP16, SDPA attention. The exact commit comes from the revision lock.

## Reproducing Task 1

```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets.git
(cd atml-pa4-datasets && pip install -r requirements-public.txt && python scripts/setup_data.py --public)
pip install -r requirements.txt
python -m unittest task1_compression.tests.test_task1 -v                 # CPU unit tests
python -m task1_compression.run_task1 --smoke --out /tmp/smoke           # CPU end-to-end test, tiny random model
python -m task1_compression.run_task1 --data-root atml-pa4-datasets --out results/task1 --stages all   # GPU
```

On Kaggle, use `notebooks/kaggle_task1.ipynb` (T4, internet on, "Save & Run All"). Stages are resumable: re-running skips anything already saved.

| stage | what it does | main outputs |
|---|---|---|
| `baseline` | eligible-matrix and tied-weight checks, FP16 evaluation, latency, sparse-kernel probe | `baseline_checks.json`, `environment.json`, `manifest_ids.json`, `conditions/fp16/` |
| `fisher` | per-output-channel squared gradients of the calibration loss (dense model) | `sensitivity/fisher.pt` |
| `dense` | one block-by-block pass of the unchanged model: magnitude vs Wanda masks *in isolation* at 25/50/75%, isolated output errors, score quantiles, activation outliers, OWL ratios | `sensitivity/dense_analysis.json` |
| `p1`, `p2` | magnitude / Wanda, per-output-row, 25/50/75% | `conditions/p1_mag_s*/`, `conditions/p2_wanda_s*/` |
| `p3_probe` | isolated block-removal ΔNLL probe (prune one block at a time) | `sensitivity/p3_block_dnll.json` |
| `p3_select` | development-split grid: 3 sensitivity measures × 4 λ (+ uniform reference) at 50% and 75% | `selection/p3_selection.json` |
| `p3` | final non-uniform Wanda at 50% and 75%, matched to P2 zero counts | `conditions/p3_s50/`, `conditions/p3_s75/` |
| `nm` | Wanda 2:4 vs unstructured 50% | `conditions/p2_wanda_2of4/` |
| `q1`, `q2` | RTN and AWQ-style at INT8/4/3, AWQ fold check, INT2 AWQ sensitivity probe | `conditions/q1_rtn_int*/`, `conditions/q2_awq_int*/`, `sensitivity/awq_fold_check.json` |
| `q3_select`, `q3` | mixed precision, 2 sensitivity measures × {INT4, INT3} budgets, chosen on the dev split | `selection/q3_selection.json`, `conditions/q3_int4budget/`, `conditions/q3_int3budget/` |
| `analysis` | tables, paired bootstrap CIs, figures, qualitative cases | `tables/`, `figures/` |

Each `conditions/<name>/` folder contains `summary.json` (all metrics, storage, latency, compression cost, continuations), per-window NLL files for both perplexity suites, per-example HellaSwag log-likelihoods (`hellaswag_examples.jsonl`), per-sequence calibration/development NLL, per-projection non-zero counts and `compress_records.json` (per-layer/per-projection calibration errors, chosen AWQ α, packed bytes, timings).

## Task 1 implementation notes

**Evaluation.** Every window is scored independently: targets `token_ids[1:n+1]`, with the first token used only as context. The reported metrics are N, mean NLL and PPL = exp(mean NLL). HellaSwag follows the lm-evaluation-harness `hellaswag` formatting (`activity_label: ctx_a ctx_b.capitalize()`, `preprocess` removes `[title]`/bracket tags, the continuation is `" " + ending`, and the context/continuation split comes from `_encode_pair`). `acc` = argmax of the summed log-probability; `acc_norm` = argmax of the log-probability divided by the ending's character length. All 2,000 examples are used for FP16, the three 50% pruning methods and every INT4/INT3 Q1/Q2/Q3 variant. All other conditions use the first 512. Every summary also reports the first-512 numbers, so all conditions can be compared on that subset.

**Calibration runner (`layerwise.py`).** The 128 calibration sequences pass through the model one block at a time. Hooks collect, for each input site, the Gram matrix G = XᵀX (FP32), Σx² and Σ|x|. The output error of a projection for a weight change ΔW is computed exactly as tr(ΔW G ΔWᵀ). Pruning propagates the *compressed* block's outputs (sequential, as in Wanda). Quantization propagates the *full-precision* outputs (as in AWQ's scale search).

**Pruning.** Masks are per output row: the k lowest-scoring weights of each row are removed (stable sort). Magnitude scores |W|; Wanda scores |W|·‖X_j‖₂. Only the 7 eligible projections are touched. P3 uses the Transformer block as its allocation unit. The rule is s_ℓ = S + λ(1 − 2z_ℓ), where z_ℓ is the min–max normalised (log-)sensitivity. Allocations are clipped to [0.10, 0.85] and shifted by a common δ until the mean is exactly S. Largest-remainder rounding to integer zeros per projection then makes the total number of zeros *exactly* equal to P2's. There are three candidate sensitivity measures, all computed from calibration data: the OWL outlier ratio (M = 5), the Fisher-weighted Wanda pruning error Σᵢ Fᵢ[ΔW G ΔWᵀ]ᵢᵢ, and the isolated-block calibration ΔNLL. The (measure, λ) pair is chosen only by development-split NLL, and all candidates are kept in `p3_selection.json`.

**Quantization.** Asymmetric, groups of 128 input columns, scale (w_max − w_min)/(2^b − 1) stored as FP16, integer zero-point stored with b bits, round-half-to-even, no clipping search. Codes and zero-points are actually bit-packed, and the packed size is asserted equal to the byte formula. Evaluation uses de-quantized FP16 weights (fake quantization). AWQ-style scaling searches s = mean|x|^α / √(max·min) over α ∈ {0, 0.1, …, 1}; α = 0 is exactly RTN. The objective is the exact output MSE of the group's own linears on calibration inputs. All four inverse scalings are folded: qkv into `input_layernorm`, o_proj into `v_proj` rows with KV-group-shared scales because of GQA, gate/up into `post_attention_layernorm`, and down into `up_proj` rows. So no extra FP16 scale vectors are stored. Not reproduced from the published AWQ: the weight-clipping search, a loss on the full attention/MLP module output, and the fused W4A16 kernels. Q3 uses the projection as its unit and widths {2, 3, 4, 8} with the same quantizer. The bits are chosen by a multiple-choice knapsack (Lagrangian bisection plus greedy fill) under the exact packed-byte budget of Q2 INT4 / INT3. There are two candidate sensitivity tables (Fisher-weighted vs plain relative output error, from the uniform AWQ runs at 2/3/4/8 bits), and the choice between them is made on the development split.

**Storage vs execution.** The pruned-model storage model is 1 mask bit per eligible weight plus 16 bits per non-zero, byte-aligned per matrix. For 2:4 a compressed-format estimate is also given. Quantized storage is packed codes + FP16 scales + b-bit zero-points. Embeddings, norms and biases stay FP16, and the tied embedding/lm_head is counted once. Every condition still *runs* as dense FP16, so latency and GPU memory are measured, not inferred. The sparse-kernel probe records whether PyTorch 2:4 kernels run on the GPU; they are not expected to on a T4.

**Q2 peak-memory artefact.** The Q2 (AWQ-style) rows of `tables/resources.md` show a higher `eval_peak_allocated_MiB` (≈6,524–6,566 vs 4,148–4,190 MiB) and `compress_peak_MiB` (≈6,842–7,072 vs 4,466–4,696 MiB) than Q1/Q3. This is a measurement artefact, not a property of the method. `stage_q2` keeps the two FP32 fold-check logit tensors (`ref`, `new`: 4 × 512 × 151,936 × 4 B ≈ 1,187 MiB each) alive as local variables while it compresses and evaluates every Q2 condition. That adds ≈2,374 MiB, which matches the observed excess of ≈2,376 MiB. Weight memory (`weight_memory_MiB_allocated`, 2,944.4 MiB) is identical for Q1, Q2 and Q3; every condition runs as dense FP16. The saved numbers are reported as measured. Freeing `ref`/`new` before the Q2 runs would remove the artefact.

## Reproducing Task 2

Task 2 uses only files bundled in `atml-pa4-datasets` (`data/mqar/*`, `scripts/mqar_generator.py`, `data/kv_retrieval/*`). `setup_data.py --public` (Task 1) and `--prefix-banks` (Task 3) are **not** needed. The Part C model commit comes from `data/local_source_revisions.json`. The Kaggle notebook reuses the Task 1 lock (`results/task1/local_source_revisions.json`), so the `Qwen/Qwen2.5-1.5B-Instruct` revision is the same one.

```bash
python -m unittest task2_attention.tests.test_task2 -v                        # CPU unit tests
python -m task2_attention.run_task2 --smoke --out /tmp/t2smoke --stages all   # CPU end-to-end test, tiny random models
python -m task2_attention.run_task2 --data-root atml-pa4-datasets --out results/task2 --stages all1   # GPU, launch 1
# write results/task2/partB/b3_prediction.json (the stated B3 prediction), then:
python -m task2_attention.run_task2 --data-root atml-pa4-datasets --out results/task2 --stages all2   # GPU, launch 2
python -m task2_attention.analyze_task2 --out results/task2                    # tables/figures only (CPU)
```

On Kaggle, use `notebooks/kaggle_task2.ipynb` (T4, internet on). Set `LAUNCH = 1` for the first run. For the second run, set `LAUNCH = 2` and attach the first run's `results/` as an input. Stages are resumable at the finest saved unit (benchmark row, training run, prompt).

| stage | what it does | main outputs (under `results/task2/`) |
|---|---|---|
| `a_check` | causality probe, all-masked / extreme-score edge cases, tile-size sweep, output + gradient errors of dense / tiled / SDPA vs dense FP32 (plus FP64 floor), SDPA backend probe | `partA/*.json(l)` |
| `a_bench` | forward-only and forward+backward latency (3 warm-up + 10 CUDA-synchronized reps), peak allocated/reserved memory for dense, tiled and every SDPA backend; OOM/unsupported are recorded | `partA/bench.jsonl` |
| `b_data` | supplied-generator invariant checks (frozen test/dev reproduce exactly), 18 training streams | `partB/generator_checks.json`, `data_manifest.json` |
| `b_train` | 13 configurations x 3 seeds under the fixed protocol (resumable from the last checkpoint) | `partB/runs/<run>/` |
| `b_eval` | every model on all 9 frozen test cells (per-query predictions); dense models also with the W=64 mask at test time only (isolation control) and post-hoc top-k | `test_summary.json`, `test_queries.npz`, `posthoc_*` |
| `b_sweep` | theoretical pairs/state at T=256, exact 2-layer reachability, forward-only sweep T in {256, 1024, 4096, 8192} | `partB/resources_theoretical.json`, `reachability.json`, `inference_sweep.jsonl` |
| `c_prep` | chat-template encoding, context/question split, evidence-token map, per-case budgets and plans | `partC/prompts.jsonl.gz`, `prompt_template.json`, `policy_config.json` |
| `c1` | full forward vs split prefill/decode; 100 % retention vs `generate`; eviction vs 4-D-masked full forward; scoring path vs SDPA output; pack round trip | `partC/c1_validation.json` |
| `c_eval` | 180 prompts x {FP16, sink+recent, question-aware, INT4 token-wise, INT4 channel-K/token-V, hybrid INT2} (resumable per prompt) | `partC/results.jsonl`, `selections.jsonl`, `scores.jsonl` |
| `c5_bench` | packed-cache pack / unpack / decode-step timing at batch 1 and 8, both lengths. The cache is built by a batch-1 prefill and replicated (a direct batch-8 prefill of the 4096 case OOMs on a T4). A failed row is kept as a record and re-attempted on the next run | `partC/c5_codec_bench.jsonl` |
| `c_outlier` | **diagnostic only**: per-layer per-channel max/mean abs of K and V, top/median channel ratios, INT4 token-wise vs channel-wise reconstruction error, on a fixed subset (case 00 of each of the 18 cells) of the FP16 context cache | `partC/kv_outlier_diagnostic.json`, `tables/partC_kv_outlier.md`, `figures/C4_kv_outlier_diagnostic.png` |
| `b3_select`, `b3_train` | B3 development selection (seed 6304), 3-seed training and test evaluation | `partB/b3_selection.json`, `partB/runs/b3_*` |
| `analysis` | tables (csv + md), paired bootstrap CIs, figures, qualitative cases | `tables/`, `figures/` |

## Task 2 implementation notes

**Part A: dense attention.** `dense_attention` builds the explicit L x L scores in the input dtype, applies the causal mask, uses a max-subtracted softmax, then multiplies by V. Rows with no permitted key return 0.

**Part A: tiled attention.** `tiled_attention` is an exact blockwise forward with the online-softmax update. Its running max, normaliser and accumulator are FP32 (FP64 for FP64 inputs), and key tiles above the diagonal are skipped. **It is a pure-PyTorch numerical reference, not a fused kernel, and its backward is plain autograd.** Autograd stores every tile's intermediates, so this implementation's memory and time say nothing about an IO-aware FlashAttention kernel.

**Part A: reference and SDPA.** The FP32 reference is the dense formula evaluated in blocks of 1,024 query rows, which makes it feasible at every length. The unblocked dense implementation is still benchmarked as-is, OOM included. SDPA backends are probed by forcing each one in turn. The default dispatch is identified from profiler kernel names rather than assumed.

**Part B: model.** Every model has the same architecture: 2 pre-norm blocks, d=128, 4 x 32 heads, GELU MLP x4, learned embeddings + sinusoidal positions, and a 256-way head. The loss and the argmax use only the 64 value logits at the query positions. Only the attention operator changes:
* window W=64;
* local/dilated: heads 0-1 see the preceding 64 positions, heads 2-3 see offsets {0, 4, ..., 252};
* causal ELU+1 linear attention;
* the B3 hybrid.

**Part B: implementation limits.**
* Window and dilated attention run as **SDPA with an explicit dense boolean mask**. This is a correctness implementation: the measured time and memory are those of masked dense attention, not of a sparse kernel.
* Linear attention trains in the exact cumsum form, which **materialises the (B, H, T, d, d) prefix tensor**. A chunked form and the recurrent form are tested against it.

**Part B: data and checkpoints.** The training stream for seed *s* is a disjoint index range of the supplied generator's `train` split, shared by every architecture at that seed. Development accuracy is recorded at the checkpoint updates. The final checkpoint is the one tested; there is no checkpoint selection.

**Part B: B3 selection and seeds.** `h_loc` in {1, 2} (window w=16) is chosen by final development accuracy on K16/mixed at seed 6304 (ties go to fewer local heads). The chosen candidate's **seed-6304 run is both the selection run and one of the three reported seeds**; seeds 6305 and 6306 are trained afterwards. Only development accuracy enters the selection, so no test outcome informs it. The prediction (`partB/b3_prediction.json`) was written before any B3 run.

**Part B: post-hoc top-k.** Content-selected top-k exists **only as a post-hoc test-time diagnostic on the trained dense models**: every score is computed densely, then the top k enter the softmax. It is stored in separate `posthoc_*` files, labelled as a diagnostic in every table, and is not a required condition.

**Part C: per-prompt pipeline.**
1. Prefill the pre-question context in FP16.
2. Compress the context cache.
3. Run the identical question suffix on the compressed cache. It keeps the **original absolute rotary positions** (`position_ids`) and uses consistent physical cache slots (`cache_position`).
4. Greedy decoding.

**Part C: budget and quantiser.** The budget is the measured packed size of the uniform INT4 channel-wise-K / token-wise-V cache. The quantiser uses groups of 64 with an FP16 scale + FP16 offset and real bit-packing; the trailing L mod 64 tokens stay FP16. Eviction keeps the largest number of FP16 positions whose bytes fit.

**Part C: question-aware retention (a deliberate simplification of SnapKV).**
* Scoring: FP32 attention from the question-suffix queries to the cached keys. The queries are captured from the ordinary SDPA model by hooks and get RoPE at their true positions.
* Aggregation: the attention is averaged over queries, all heads and all layers, then average-pooled with width 7.
* Result: **one ranking shared by all layers and heads**. SnapKV instead selects per layer and per head.
* Budget effect: because the ranking is shared, the retained-position index list is stored once (int16). **Its bytes are counted once in the budget**, not per layer or head.

**Part C: hybrid.** The hybrid keeps 8 sink + 64 recent + question-ranked FP16 positions. The rest are stored in complete 64-token INT2 groups (channel-K / token-V). Metadata, indices and any FP16 residual are all counted.

**Part C: packed bytes vs GPU memory.** Quantised entries are dequantised to FP16 before ordinary SDPA, so the GPU working cache does not shrink. Packed bytes and allocated memory are therefore reported separately, and the standalone codec benchmark measures the pack/unpack cost.

**Not reproduced from the papers:**
* fused FlashAttention kernels;
* SnapKV's per-head selection and clustering;
* KIVI's fused low-bit attention kernels and its streaming residual-length tuning;
* H2O accumulated-attention eviction;
* Longformer global tokens;
* any sparse attention kernel.

## Reproducing Task 3

Task 3 needs the GSM8K train/test manifests and the short-form files from `atml-pa4-datasets`, plus the pinned model and GSM8K commits in `data/local_source_revisions.json` (the Kaggle notebook reuses the Task 1 lock). The GSM8K rows are read from the locked `openai/gsm8k` parquet files, so `setup_data.py --public` is not needed. `setup_data.py --prefix-banks` **cannot run under the pinned transformers 4.57.1**: its `model.generate(..., generator=...)` raises `ValueError`, reproduced in `checks/setup_data_prefix_banks.json`. `task3_speculative/banks.py` therefore reproduces that script's logic with this repo's own target sampler: the same prompts, seed formula (6304 + 10007·j [+123 for the draft]), 192-token cap, T = 1 / top-p = 1 and position rule. It also produces the exact-speculative and the trained-student banks.

```bash
python -m unittest task3_speculative.tests.test_task3 -v                          # CPU unit tests
python -m task3_speculative.run_task3 --smoke --out /tmp/t3smoke --stages all     # CPU end-to-end test, tiny random models
python -m task3_speculative.run_task3 --data-root atml-pa4-datasets --out results/task3 --stages all1   # GPU, launch 1
python -m task3_speculative.run_task3 --data-root atml-pa4-datasets --out results/task3 --stages all2   # GPU, launch 2
python -m task3_speculative.analyze_task3 results/task3                            # tables/figures only (CPU)
```

On Kaggle, use `notebooks/kaggle_task3.ipynb` (T4, internet on), staged by `notebooks/pre_upload_task3.py`. Set `LAUNCH = 1` for the first run. For the second run, set `LAUNCH = 2` and attach the first run's results as an input. Restored `.jsonl.gz` files that Kaggle unpacked are re-compressed automatically. Every stage resumes at its finest saved unit (benchmark row, bank prompt, optimizer update via `resume.pt`).

| stage | what it does | main outputs (under `results/task3/`) |
|---|---|---|
| `setup` | GSM8K materialisation at the locked revision, 800-prompt pool and 120 test prompts, chat template, tokenizer/template agreement, train/test disjointness, `setup_data` probe | `data/*`, `prompt_template.json`, `data_manifest.json`, `checks/tokenizer_agreement.json`, `checks/train_test_disjoint.json` |
| `sampler_check` | **full-size** Markov-toy χ² (3 symbols, order 2, 100,000 length-3 sequences per configuration): correct sampler at γ = 2, 4, plus negative controls (residual := p; no target rollback). Toy edge cases (variable γ, truncation, one-token and fully accepted rounds, EOS). Real-model split prefill, crop/re-feed, verification logits vs no-cache forward, left padding, two-token joint test | `checks/markov_chi2.json`, `checks/toy_edge_cases.json`, `checks/real_model_cache.json`, `checks/real_exactness.json` |
| `sampler_exact` | CPU only, added after launch 1 (run locally): deterministic enumeration of every sampler branch on the Markov toy (FP64, no random numbers; length 3 and 5, γ = 2, 4; residual := p control), and a **diagnostic-only** re-run of the γ = 4 χ² with 10 extra fixed seeds plus a pooled test | `checks/markov_exact_enumeration.json`, `checks/markov_chi2_extra_seeds.json` |
| `banks` | target and original-draft prefix banks (120 prompts, cap 192, 48 positions/prompt) | `banks/{teacher,original_draft}.jsonl.gz`, `banks/*_sequences.jsonl` |
| `costs` | isolated per-step draft / target / verification costs at context 128/256/512 (3 warm-up, 20 reps, median) | `spec/isolated_costs.json` |
| `spec_original` | original draft vs adjacent target-only, 120 prompts × γ {2,4} × 2 reps (EOS-aware, cap 64; counterbalanced order), plus the 24-prompt fixed-64 diagnostic (EOS ignored for timing only) | `spec/main_original.jsonl`, `spec/fixed64_original.jsonl`, `spec/rounds_*.jsonl` |
| `spec_bank` | exact-speculative bank (original draft, γ = 4) | `banks/exact_spec_original_gamma4.jsonl.gz` |
| `teacher_pool` | frozen teacher pool: 1 response per GSM8K prompt, 12 distinct samples per short-form prompt | `distill/teacher_pool.jsonl.gz`, `distill/teacher_pool_cost.json` |
| `dev_bank` | development teacher bank on 48 training-pool prompts (diagnostic dev forward KL) | `data/dev_bank.jsonl.gz`, `data/dev_bank_manifest.json` |
| `distill` | off-policy and on-policy forward-KL LoRA distillation × seeds 6304/6305, 40,000 teacher-scored tokens each (30k maths + 10k short), exactly 256 tokens per update | `distill/<run>/{presentations,train_log}.jsonl`, `train_summary.json`, `adapter_u*.pt`, `resume.pt` |
| `select` | fixed rule: the **final** checkpoint of every run; dev forward KL of the 25/50/75/100 % checkpoints logged as a diagnostic only | `distill/checkpoint_selection.json` |
| `merge` | merge into a fresh FP16 backbone; merged vs unmerged logits | `checks/merge_check.json` |
| `student_banks` | each trained student's own rollout bank (named producing checkpoint) | `banks/student_<run>.jsonl.gz` |
| `align` | forward/reverse KL, TV, greedy agreement and 1 − TV, for every draft on every bank (same prefix IDs and positions) | `align/metrics.jsonl` |
| `spec_distilled` | the speculative benchmark for each merged draft | `spec/main_<run>.jsonl`, `spec/fixed64_<run>.jsonl` |
| `unmerged` | one unmerged adapter (LoRA wrapper) timed separately | `spec/unmerged_timing.json`, `spec/fixed64_<run>_unmerged.jsonl` |
| `quality` | standalone accuracy of the target, original and merged drafts (T = 1, caps 512/32, 2 reps) | `quality/standalone.jsonl` |
| `analysis` | tables (csv + md), paired bootstrap CIs, consistency check, figures T1–T7, fixed-rule qualitative cases | `tables/`, `figures/` |

## Task 3 implementation notes

**Exact speculative sampler** (`spec_sampler.py`). Each model keeps a KV cache plus a list of emitted-but-uncached ("pending") tokens.
* **Proposal:** the draft samples g = min(γ, cap − emitted − 1) tokens and stops early at an EOS proposal.
* **Verification:** one target pass over [pending, d₁..d_g] gives p at every proposal plus one more position.
* **Acceptance:** d_i is accepted when u·q(d_i) < p(d_i), so with probability min(1, p/q). The first rejection samples from the normalised [p − q]₊. Full acceptance samples a bonus token from p.
* **Rollback:** `DynamicCache.crop` rolls both caches back to exactly the returned text. After every round, an assertion checks that cache + pending = prompt + output for both models.
* **One code path:** the Markov toy (`MarkovLM`) implements the same interface, so the χ² test exercises the production code path.
* **Probabilities and seeds:** all probabilities are FP32 softmax of the logits (T = 1, top-p = 1, full vocabulary). Sampling is inverse-CDF with one uniform per draw from a seeded `torch.Generator`.

**Distillation** (`distill.py`).
* **LoRA:** implemented in-repo, not with `peft`. r = 8, α = 16, dropout 0, on q/k/v/o. A is Kaiming-uniform from a CPU generator seeded by the training seed, and B = 0.
* **Precision:** FP32 adapters and AdamW state (LR 3e-4 constant, weight decay 0.01) over the frozen FP16 backbone, with FP16 autocast and dynamic GradScaler. Gradients are unscaled before global-norm clipping at 1.0.
* **Loss:** forward KL(p_T ‖ q) over the full 151,936-token vocabulary, summed over an update's supervised positions and divided by their number.
* **Updates:** every update has exactly 256 teacher-scored tokens, the last one 64, so 157 updates in total. A response that crosses an update boundary is split, and its remaining positions are re-scored by the student after the step.
* **Prompt schedule:**
  * Prompts come from per-category seeded permutations, which are cycled.
  * The next category is the one with the smaller completed fraction of its quota.
  * The response that would exceed a quota is truncated and flagged.
* **Responses:** on-policy responses are sampled from the current student at every presentation. Off-policy responses come from the frozen teacher pool; the v-th visit of a short-form prompt uses its sample v mod 12.
* **Resume:** a kill/resume test on CPU reproduces the uninterrupted adapters, logs and losses bit-for-bit.

**Timing** (`bench.py`). All runs are batch 1, and every timed part is bracketed by `torch.cuda.synchronize()`.
* A speculative run records prefill, draft proposal, target verification, acceptance/residual sampling, cache rollback/advance, and host overhead (the remainder).
* The target-only reference uses the same split-prefill layout and seeds.
* Peak allocated memory is reset per run.
* Model-projected speedup (from the isolated c and v_γ) and measured speedup are reported separately.
* Measured speedup is **per token**: speculative tokens/s divided by the tokens/s of the target-only run timed in the same block (same session, alternating order). Both modes sample the target distribution but emit different numbers of tokens under EOS, so a plain wall-time ratio is biased. It is kept only as the reference column `wall_ratio_unnormalised` (the definition was changed after launch 2). The original draft (launch 1) and the distilled drafts (launch 2) were timed in different sessions, so drafts are compared through these same-session speedups (`spec_bootstrap`, `amortized_cost`), never through raw tokens/s.

## Attribution

Algorithms follow Sun et al. 2024 (Wanda), Lin et al. 2024 (AWQ; scale parameterisation and fold locations follow the public `llm-awq` implementation), Yin et al. 2024 (OWL outlier ratio), Molchanov et al. 2019 / Dong et al. 2020 (gradient/Fisher sensitivity). HellaSwag formatting reproduces EleutherAI lm-evaluation-harness conventions. Task 2 follows Dao et al. 2022 (online-softmax tiling), Beltagy et al. 2020 (sliding-window/dilated attention), Katharopoulos et al. 2020 (ELU+1 linear attention), Arora et al. 2024 (MQAR; the course-supplied generator is used unchanged), Li et al. 2024 (SnapKV-inspired question scoring, simplified as described above) and Liu et al. 2024 (KIVI channel-K/token-V grouping). Task 3 follows Leviathan et al. 2023 (exact speculative sampling), Zhou et al. 2024 (DistillSpec) and Agarwal et al. 2024 (on-policy distillation); LoRA follows Hu et al. 2022 and is implemented in-repo; the prefix-bank prompts, seeds and position rule reproduce the course `scripts/setup_data.py`. The KV cache is edited through the public `transformers` 4.57.1 `DynamicCache` API. No external code was copied verbatim. Code was written with assistance from an LLM (Claude), as permitted by the course policy.
