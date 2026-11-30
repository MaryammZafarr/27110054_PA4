"""Fixed settings for Task 2 (attention and context memory).

Everything that defines a matched comparison lives here so that it cannot drift between methods.
Change values only *before* looking at test results. `run_task2.py --smoke` shrinks some sizes
(see `apply_smoke`) to exercise the pipeline on a CPU; the real run never calls it.
"""

SEED = 6304

# ============================================================ Part A: attention operators
A_B, A_H, A_DH = 2, 4, 64
A_LENGTHS = (256, 512, 1024, 2048, 4096, 8192)
A_DTYPES = ("float32", "float16")
A_TILE = 128                              # tile size used for timing (fixed in advance)
A_TILE_SWEEP = (32, 64, 128, 256)         # tile sizes for correctness verification
A_TILE_SWEEP_LENGTHS = (256, 1024, 4096)
A_FP64_MAX_L = 2048                       # FP64 dense reference (FP32 error floor) up to this length
A_WARMUP, A_REPS = 3, 10
A_CAUSAL_PROBE = (512, 200)               # (L, i0): perturb K/V at positions > i0
A_SDPA_BACKENDS = ("default", "math", "efficient", "flash", "cudnn")

# ============================================================ Part B: associative recall (MQAR)
T = 256
VOCAB = 256
D_MODEL, N_HEADS, HEAD_DIM, N_LAYERS, MLP_MULT = 128, 4, 32, 2, 4
VALUE_LO, VALUE_HI = 128, 192             # label space = 64 value IDs (chance 1/64)
WINDOW = 64                               # sliding window: j in [i-63, i]
DILATED_OFFSETS = tuple(range(0, 256, 4))  # {0, 4, ..., 252}: 64 positions
LINEAR_EPS = 1e-6
LINEAR_CHUNK = 64

B_SEEDS = (6304, 6305, 6306)
B_LR, B_WD = 8e-4, 0.01
B_BATCH, B_UPDATES = 32, 4500
B_WARMUP, B_FINAL_LR_FRAC = 200, 0.15
B_CLIP = 1.0
B_CKPT_STEPS = (500, 1000, 1500, 2000, 3000, 4500)
B_LOG_EVERY = 10
B_STREAM_LEN = B_BATCH * B_UPDATES        # 144,000 sequences: each used exactly once per run
B_KS = (4, 8, 16)
B_REGIMES = ("near", "far", "mixed")
B_DIST_BINS = ((0, 32), (32, 64), (64, 128), (128, 256))
B_TEST_PER_CELL = 1024
DID_NOT_LEARN_FACTOR = 2.0                # flag: final dev acc on trained cell < 2 x (1/K)

# required trained conditions: (attention, train regime, K)
B_RUNS = (
    [("dense", "mixed", k) for k in B_KS] + [("dense", "near", 16)] +
    [("window", "near", k) for k in B_KS] + [("window", "mixed", 16)] +
    [("linear", "mixed", k) for k in B_KS] +
    [("dilated", "mixed", k) for k in (4, 16)]
)
# post-hoc test-time diagnostics on the trained dense models (NOT required conditions)
B_POSTHOC_TOPK = (8, 16, 32, 64)

# Part B forward-only inference sweep (fixed random embeddings, matched B/H/d)
B_SWEEP_T = (256, 1024, 4096, 8192)
B_SWEEP_B = 8
B_SWEEP_OPS = ("dense_sdpa", "window_mask", "dilated_mask", "linear_cumsum", "linear_chunked", "b3_hybrid")

# B3 intervention: state-matched local-window + linear hybrid (finalised after B1/B2 results)
B3_K, B3_REGIME = 16, "mixed"
B3_LOCAL_HEAD_CHOICES = (1, 2)            # chosen on the development split (seed 6304)
B3_SELECT_SEED = 6304
B3_COMPARATOR = "linear"                  # state bytes matched to the 4-head ELU+1 linear model
B3_PARAM_TOL = 0.05

# ============================================================ Part C: pretrained KV memory
C_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
C_ATTN_IMPL = "sdpa"
C_GROUP = 64                              # elements per quantization group
C_META_BYTES = 4                          # FP16 scale + FP16 offset per group
C_SINK, C_RECENT = 8, 64
C_POOL = 7                                # SnapKV-style average pooling width of the question scores
C_INDEX_BYTES = 2                         # int16 position index, stored ONCE (ranking shared by layers/heads)
C_SINK_RECENT_INDEX_BYTES = 8             # two int32 boundaries describe the sink+recent set
C_MAX_NEW = 16
C_POLICIES = ("fp16_full", "evict_sink_recent", "evict_question", "int4_tokenwise", "int4_kivi", "hybrid_int2")
C_QUESTION_MARKER = "QUESTION_BEGIN"
C_CODEC_BATCHES = (1, 8)
C_CODEC_WARMUP, C_CODEC_REPS = 3, 10
C_CODEC_LAYOUTS = (("kivi", 4), ("tokenwise", 4), ("kivi", 2))
C_C1_CASES = ("KV-2048-start-0-00", "KV-2048-middle-0-00", "KV-2048-end-0-00",
              "KV-4096-start-0-00", "KV-4096-middle-0-00", "KV-4096-end-0-00")
# qualitative rule (fixed in advance): case 00 of each (length x position) cell at 8 distractors
C_QUALITATIVE = tuple(f"KV-{n}-{p}-8-00" for n in (2048, 4096) for p in ("start", "middle", "end"))
# K/V outlier diagnostic (launch 2; diagnostic only, tunes nothing). Rule fixed before running: case 00 of every
# (length x position x distractors) cell = 18 prompts, statistics of the FP16 pre-question context cache
C_OUTLIER_CASES = tuple(f"KV-{n}-{p}-{d}-00" for n in (2048, 4096) for p in ("start", "middle", "end")
                        for d in (0, 2, 8))
C_OUTLIER_BITS = 4

BOOTSTRAP_RESAMPLES = 10000


def apply_smoke():
    """Tiny sizes for the CPU end-to-end test. Numbers produced are meaningless."""
    g = globals()
    g.update(
        A_LENGTHS=(64, 128), A_TILE=32, A_TILE_SWEEP=(16, 32), A_TILE_SWEEP_LENGTHS=(64,), A_FP64_MAX_L=128,
        A_WARMUP=1, A_REPS=2, A_CAUSAL_PROBE=(96, 40),
        B_SEEDS=(6304, 6305), B_BATCH=8, B_UPDATES=30, B_WARMUP=5, B_CKPT_STEPS=(10, 20, 30), B_LOG_EVERY=5,
        B_TEST_PER_CELL=16, B_SWEEP_T=(256, 512), B_SWEEP_B=2,
        C_MAX_NEW=6, C_CODEC_WARMUP=1, C_CODEC_REPS=2, BOOTSTRAP_RESAMPLES=200,
    )
    g["B_STREAM_LEN"] = g["B_BATCH"] * g["B_UPDATES"]


def snapshot():
    """All upper-case settings, for saving next to the results."""
    return {k: v for k, v in globals().items() if k.isupper()}
