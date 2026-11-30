"""Fixed settings for Task 1 (model compression).

Everything that defines a matched comparison lives here so that it cannot drift
between P1/P2/P3 or Q1/Q2/Q3. Change values only *before* looking at test results.
"""

SEED = 6304
MODEL_ID = "Qwen/Qwen2.5-1.5B"          # base checkpoint (NOT -Instruct)
ATTN_IMPL = "sdpa"

# Projections that may be compressed. Embeddings, norms, biases and lm_head stay FP16.
ELIGIBLE = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
# Which calibration "input site" feeds each projection (q/k/v share one input, gate/up share one).
SITE = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
        "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}
SITE_OWNER = {"attn_in": "q_proj", "o_in": "o_proj", "mlp_in": "gate_proj", "down_in": "down_proj"}

# ---------------- pruning ----------------
SPARSITIES = (0.25, 0.50, 0.75)          # P1 / P2
P3_SPARSITIES = (0.50, 0.75)
P3_SMIN, P3_SMAX = 0.10, 0.85            # per-block bounds required by the brief
P3_UNIT = "block"                        # allocation unit = full Transformer block
P3_SENSITIVITIES = ("owl", "fisher_err", "block_dnll")   # candidate probes (all kept/reported)
P3_LAMBDAS = (0.04, 0.08, 0.12, 0.16)    # allocation spread, chosen on the C4 dev split only
OWL_M = 5.0                              # OWL outlier threshold (paper default)
OWL_M_REPORT = (3.0, 5.0, 7.0, 10.0)     # extra thresholds saved for the RQ1 analysis

# ---------------- quantization ----------------
GROUP_SIZE = 128                         # groups along input columns
BITS = (8, 4, 3)                         # Q1 / Q2
MIXED_BITS = (2, 3, 4, 8)                # Q3 allowed widths
SCALE_BITS = 16                          # FP16 scale per group
# zero-point stored with the same bit width as the weights (an integer in [0, 2^b-1])
AWQ_ALPHA_GRID = tuple(round(0.1 * i, 1) for i in range(11))   # s = mean|x|^alpha, alpha in {0,...,1}
Q3_SENSITIVITIES = ("fisher_err", "rel_err")
Q3_UNIT = "projection"

# ---------------- evaluation ----------------
HS_FULL = 2000
HS_DIAG = 512                            # first 512 IDs = diagnostic subset
FULL_HS_CONDITIONS = {                   # conditions that get the full 2,000-example HellaSwag
    "fp16", "p1_mag_s50", "p2_wanda_s50", "p3_s50",
    "q1_rtn_int4", "q1_rtn_int3", "q2_awq_int4", "q2_awq_int3", "q3_int4budget", "q3_int3budget",
}
CHUNK = 8                                # sequences per forward chunk in the layer-wise runner
PREFILL_LENS = (512, 2048)
DECODE_TOKENS = 64
LATENCY_WARMUP = 2
LATENCY_REPS = 5
BOOTSTRAP_RESAMPLES = 10000
CONTINUATION_PROMPTS = (
    "The capital of France is",
    "In machine learning, overfitting happens when",
    "def fibonacci(n):",
)
CONTINUATION_TOKENS = 32
