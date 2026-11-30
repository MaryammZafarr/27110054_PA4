"""Fixed settings for Task 3 (policy distillation and speculative decoding).

Everything that defines a matched comparison lives here so that it cannot drift between methods, drafts or
seeds. Values follow the table on p.13 of ATML_PA4.pdf; interpretations are tagged [I*] as in
TASK3_SPEC_CHECKLIST.md §9. `run_task3.py --smoke` shrinks sizes via `apply_smoke` for a CPU test only.
"""
import math

SEED = 6304

# ============================================================ models and prompt format
TARGET_ID = "Qwen/Qwen2.5-1.5B-Instruct"     # teacher and speculative target
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"      # original draft / student backbone
ATTN_IMPL = "sdpa"
EOS_IDS = (151645, 151643)                   # <|im_end|>, <|endoftext|> (checked against both tokenizers)
TEMPERATURE, TOP_P = 1.0, 1.0                # top-p = 1: the full distribution, no truncation
TOKENIZER_CHECK = ("Example 123", "Hello there", "A complicated example with 𝜋",
                   "Natalia sold clips to 48 of her friends in April.", "Return only the month.")

# ============================================================ distillation (p.13 table)
TRAIN_SEEDS = (6304, 6305)
METHODS = ("offpolicy", "onpolicy")
QUOTA = {"math": 30000, "short": 10000}      # teacher-scored response tokens per method per seed
CAP = {"math": 192, "short": 32}             # response caps for teacher pool and student rollouts
TOKENS_PER_UPDATE = 256                      # [I3] exactly 256 scored tokens per update (last one shorter)
LR, WEIGHT_DECAY, CLIP = 3e-4, 0.01, 1.0     # [I10] constant LR
ADAM_BETAS, ADAM_EPS = (0.9, 0.999), 1e-8
LORA_R, LORA_ALPHA, LORA_DROPOUT = 8, 16, 0.0
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
CKPT_EVERY = 16                              # resume checkpoint period (optimizer updates)
CANDIDATE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)  # saved intermediate checkpoints (dev forward KL logged, diagnostic only)
SELECTION_RULE = "final"                     # [I1] the final checkpoint (update n_updates) for every method/seed
POOL_BATCH = {"math": 16, "short": 32}       # batched teacher-pool generation (per-row seeded sampling)
POOL_SAMPLES = {"math": 1, "short": 12}      # [I4] distinct teacher samples per prompt in the off-policy pool

# ============================================================ development bank [I1]
DEV_N = {"math": 32, "short": 16}            # training-pool prompts (never test prompts)
DEV_BINS = ((1, 16, 8), (17, 32, 8), (33, 64, 16))

# ============================================================ held-out evaluation (p.13)
GAMMAS = (2, 4)
REPS = 2
SPEC_CAP = 64                                # primary EOS-aware speed benchmark
QUALITY_CAP = {"math": 512, "short": 32}     # standalone answer-quality evaluation
QUALITY_BATCH = {"math": 30, "short": 60}
FIXED64_N = 24                               # first 24 GSM8K test prompts in file order, EOS ignored (timing only)
FIXED64_CAP = 64
BENCH_WARMUP_PROMPTS, BENCH_WARMUP_CAP = 2, 16

# ============================================================ prefix banks (same rule as setup_data.py)
BANK_CAP = 192
BANK_BINS = ((1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16))
POSITION_BINS = ((1, 16), (17, 32), (33, 64), (65, 192))   # first three = short positions, last = long bank
BANK_SEED_OFFSET = {"teacher": 0, "original_draft": 123, "exact_spec_original_gamma4": 456,
                    "student_offpolicy_s6304": 789, "student_offpolicy_s6305": 790,
                    "student_onpolicy_s6304": 791, "student_onpolicy_s6305": 792}
BANK_SPEC_GAMMA = 4

# ============================================================ sampler validation
MARKOV_N = 100_000                           # sequences of length 3 per sampler configuration
MARKOV_LEN = 3
MARKOV_SYMBOLS = 3
MARKOV_GAMMAS = (2, 4)
MARKOV_FLOOR = 0.15                          # transition = (1 - floor) * Dirichlet + floor / 3  (min prob 0.05)
CHI2_ALPHA = 0.01
MARKOV_ENUM_LENGTHS = (3, 5)                 # deterministic enumeration; length 5 exercises gamma = 4 proposals
MARKOV_DIAG_SEEDS = tuple(range(9001, 9011))  # DIAGNOSTIC re-runs of the gamma = 4 chi-square (fixed after launch 1)
REAL_EXACT_N = 1000                          # real-model 2-token joint check: samples per prompt per sampler
REAL_EXACT_PROMPTS = 3
REAL_EXACT_TOPK = 8
MERGE_CHECK_PROMPTS = 8

# ============================================================ timing
COST_LENGTHS = (128, 256, 512)               # isolated decode cost at fixed context lengths
COST_WARMUP, COST_REPS = 3, 20
BOOTSTRAP_RESAMPLES = 10_000
OUTPUT_LENGTH_BINS = ((1, 8), (9, 32), (33, 63), (64, 64))


def n_updates(total=None):
    total = sum(QUOTA.values()) if total is None else total
    return math.ceil(total / TOKENS_PER_UPDATE)


def candidate_updates():
    n = n_updates()
    return tuple(sorted({math.ceil(n * f) for f in CANDIDATE_FRACTIONS}))


def run_names():
    return [f"{m}_s{s}" for m in METHODS for s in TRAIN_SEEDS]


def snapshot():
    g = globals()
    out = {k: g[k] for k in g if k.isupper()}
    out["n_updates"], out["candidate_updates"] = n_updates(), candidate_updates()
    return out


def apply_smoke():
    """Tiny sizes for the CPU smoke test only (never used by the real run)."""
    g = globals()
    g.update(QUOTA={"math": 240, "short": 80}, CAP={"math": 16, "short": 4}, TOKENS_PER_UPDATE=32, CKPT_EVERY=2,
             POOL_BATCH={"math": 4, "short": 8}, POOL_SAMPLES={"math": 1, "short": 3}, DEV_N={"math": 4, "short": 2}, SPEC_CAP=12, QUALITY_CAP={"math": 20, "short": 4},
             QUALITY_BATCH={"math": 3, "short": 6}, FIXED64_N=2, FIXED64_CAP=12, BENCH_WARMUP_PROMPTS=1,
             BENCH_WARMUP_CAP=4, BANK_CAP=40, MARKOV_N=20_000, MARKOV_ENUM_LENGTHS=(3,), MARKOV_DIAG_SEEDS=(9001, 9002),
             REAL_EXACT_N=200, REAL_EXACT_PROMPTS=1,
             MERGE_CHECK_PROMPTS=2, COST_LENGTHS=(16, 32), COST_WARMUP=1, COST_REPS=3, BOOTSTRAP_RESAMPLES=200,
             EOS_IDS=(0, 1))
