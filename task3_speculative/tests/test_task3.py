"""CPU unit tests for Task 3: sampler exactness (Markov toy and a tiny real transformer), cache rollback,
EOS/truncation paths, LoRA merging, the KL objective, update sizes, schedules, bank positions and scoring.

    python -m unittest task3_speculative.tests.test_task3
"""
import collections
import itertools
import random
import unittest

import torch
from scipy.stats import chisquare

from task3_speculative import config as C
from task3_speculative import checks, data, distill
from task3_speculative.bench import break_even_alpha, predicted_speedup
from task3_speculative.lm import (HFLM, add_lora, full_logits, generate_batch, generate_one, load_lora_state,
                                  lora_state, make_gen, merge_lora)
from task3_speculative.spec_sampler import MarkovLM, markov_joint, markov_tables, speculative_generate


def tiny(vocab, hidden, layers, seed, scale=3.0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
                      tie_word_embeddings=False, eos_token_id=0, pad_token_id=0)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(scale)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class EOS:
    """Temporarily set the EOS ids used by the samplers."""

    def __init__(self, ids):
        self.ids = ids

    def __enter__(self):
        self.old, C.EOS_IDS = C.EOS_IDS, self.ids

    def __exit__(self, *a):
        C.EOS_IDS = self.old


class TestMarkovExactness(unittest.TestCase):
    def test_correct_sampler_matches_joint_and_negative_controls_fail(self):
        T, D = markov_tables(1), markov_tables(2)
        exact = markov_joint(T, [0, 1], 3)
        n = 10000
        for resid, fault, should_reject in (("positive", None, False), ("p", None, True),
                                            ("positive", "no_target_rollback", True)):
            cnt, _ = checks._toy_counts(T, D, 2, n, 5, 3, residual=resid, fault=fault)
            r = checks.chi2_against_exact(cnt, exact, n)
            self.assertEqual(r["rejected_at_0.01"], should_reject, (resid, fault, r["p_value"]))

    def test_edge_cases(self):
        r = checks.toy_edge_cases(2000)
        self.assertTrue(r["pass"], [(c["check"], c["p_value"]) for c in r["checks"]])

    def test_exact_enumeration_matches_target_and_negative_differs(self):
        r = checks.markov_exact_enumeration(lengths=(3,))
        self.assertTrue(r["pass"])
        for run in r["runs"]:
            self.assertAlmostEqual(run["total_probability"], 1.0, places=12)
            if run["sampler"] == "correct":
                self.assertLess(run["max_abs_diff"], 1e-12)
            else:
                self.assertGreater(run["max_abs_diff"], 1e-3)

    def test_joint_sums_to_one_with_eos(self):
        T = markov_tables(3, k=4)
        self.assertAlmostEqual(sum(markov_joint(T, [0, 1], 4, eos=3).values()), 1.0, places=5)


class TestRealModelSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tiny(5, 16, 2, 0, scale=2.0)
        cls.d = tiny(5, 16, 1, 1, scale=6.0)                            # far from the target: frequent rejections

    def test_two_token_joint_on_tiny_transformer(self):
        """Exact joint of 2 sampled tokens (25 categories) vs the speculative sampler on HF models."""
        prompt = [2, 3, 4, 2]
        with EOS((-1,)):
            p1 = torch.softmax(full_logits(self.t, prompt, keep=1)[-1], -1)
            exact = {}
            for a in range(5):
                p2 = torch.softmax(full_logits(self.t, prompt + [a], keep=1)[-1], -1)
                for b in range(5):
                    exact[(a, b)] = float(p1[a] * p2[b])
            n, gen = 3000, make_gen(0, torch.device("cpu"))
            tl, dl = HFLM(self.t), HFLM(self.d)
            cnt = collections.Counter(tuple(speculative_generate(tl, dl, prompt, 3, 2, gen, keep_rounds=False)["tokens"])
                                      for _ in range(n))
        keys = [k for k in exact if exact[k] * n >= 5]
        rest = 1 - sum(exact[k] for k in keys)
        obs = [cnt[k] for k in keys] + [n - sum(cnt[k] for k in keys)]
        exp = [exact[k] * n for k in keys] + [rest * n]
        exp = [e * n / sum(exp) for e in exp]
        self.assertGreater(chisquare(obs, exp).pvalue, 0.01)

    def test_verification_logits_match_full_forward_after_rollbacks(self):
        diffs, hist = [], {"seq": [2, 3, 4, 1, 2]}

        def hook(tlm, n0, fed, lp):
            ref = full_logits(self.t, hist["seq"][:n0] + fed, keep=len(fed))
            diffs.append(float((ref - lp).abs().max()))
        with EOS((-1,)):
            r = speculative_generate(HFLM(self.t), HFLM(self.d), hist["seq"], 4, 30, make_gen(1, torch.device("cpu")),
                                     on_verify=hook, _history=hist)
        self.assertEqual(len(r["tokens"]), 30)
        self.assertGreater(r["stats"]["residual_samples"], 0)           # some rejections happened
        self.assertLess(max(diffs), 1e-4)

    def test_eos_stops_and_caps_hold(self):
        with EOS((0,)):
            for seed in range(20):
                r = speculative_generate(HFLM(self.t), HFLM(self.d), [2, 3], 4, 7, make_gen(seed, torch.device("cpu")))
                toks = r["tokens"]
                self.assertLessEqual(len(toks), 7)
                self.assertNotIn(0, toks[:-1])                           # nothing after EOS
                self.assertEqual(r["stats"]["termination"], "eos" if toks[-1] == 0 else "cap")
                if r["stats"]["termination"] == "cap":
                    self.assertEqual(len(toks), 7)

    def test_identical_draft_accepts_everything(self):
        with EOS((-1,)):
            r = speculative_generate(HFLM(self.t), HFLM(self.t), [2, 3], 4, 20, make_gen(3, torch.device("cpu")))
        self.assertEqual(r["stats"]["accepted"], r["stats"]["examined"])
        self.assertEqual(r["stats"]["residual_samples"], 0)

    def test_batched_sampler_equals_single(self):
        prompts = [[2, 3, 4, 1, 2, 3], [4, 1]]
        with EOS((-1,)):
            b = generate_batch(self.t, prompts, 6, [11, 12])
            s = [generate_one(HFLM(self.t), p, 6, make_gen(sd, torch.device("cpu"))) for p, sd in zip(prompts, (11, 12))]
        self.assertEqual([x["tokens"] for x in b], [x["tokens"] for x in s])


class TestLoRA(unittest.TestCase):
    def test_zero_init_is_identity_and_merge_matches(self):
        base = tiny(11, 32, 2, 4)
        ref = full_logits(base, [1, 2, 3, 4])
        m = tiny(11, 32, 2, 4)
        add_lora(m, 6304)
        self.assertTrue(torch.allclose(full_logits(m, [1, 2, 3, 4]), ref, atol=1e-6))
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n.endswith(".B"):
                    p.normal_(0, 0.05)
        st = lora_state(m)
        merged = tiny(11, 32, 2, 4)
        self.assertEqual(merge_lora(merged, st), 8)
        self.assertLess(float((full_logits(m, [1, 2, 3, 4]) - full_logits(merged, [1, 2, 3, 4])).abs().max()), 1e-4)
        m2 = tiny(11, 32, 2, 4)
        add_lora(m2, 0)
        load_lora_state(m2, st)
        self.assertTrue(torch.allclose(full_logits(m2, [1, 2, 3, 4]), full_logits(m, [1, 2, 3, 4])))

    def test_init_depends_only_on_seed(self):
        a, b = tiny(11, 32, 1, 4), tiny(11, 32, 1, 5)
        add_lora(a, 6304)
        add_lora(b, 6304)
        for (n1, p1), (n2, p2) in zip(lora_state(a).items(), lora_state(b).items()):
            self.assertTrue(torch.equal(p1, p2), n1)


class TestObjectiveAndSchedule(unittest.TestCase):
    def test_kl_rows(self):
        t = torch.log_softmax(torch.randn(3, 7), -1)
        s = torch.randn(3, 7)
        q = torch.log_softmax(s, -1)
        manual = (t.exp() * (t - q)).sum(-1)
        self.assertTrue(torch.allclose(distill.kl_rows(t, s), manual, atol=1e-6))
        self.assertTrue(torch.allclose(distill.kl_rows(t, t.clone()), torch.zeros(3), atol=1e-6))

    def test_update_sizes_cover_quota_exactly(self):
        total = sum(C.QUOTA.values())
        sizes = [distill.update_size(u, total) for u in range(C.n_updates(total))]
        self.assertEqual(sum(sizes), total)
        self.assertTrue(all(s == C.TOKENS_PER_UPDATE for s in sizes[:-1]))
        self.assertEqual(C.n_updates(40000), 157)
        self.assertEqual(sizes[-1], 40000 - 156 * 256 if total == 40000 else sizes[-1])

    def test_next_category(self):
        self.assertEqual(data.next_category({"math": 0, "short": 0}), "math")
        self.assertEqual(data.next_category({"math": 3000, "short": 0}), "short")
        self.assertEqual(data.next_category({"math": C.QUOTA["math"], "short": 5}), "short")
        self.assertIsNone(data.next_category(dict(C.QUOTA)))

    def test_bank_positions_follow_setup_data_rule(self):
        def reference(pid, which, seq_len):             # verbatim logic of scripts/setup_data.py
            rng = random.Random(f'PA4-banks-v1:6304:{pid}:{which}')
            positions = []
            for lo, hi, n in [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]:
                candidates = list(range(lo, min(hi, seq_len) + 1))
                positions.extend(sorted(rng.sample(candidates, min(n, len(candidates)))))
            return positions
        for pid, L in itertools.product(("GSM8K-0003", "SHORT-shifted-0007"), (3, 40, 192)):
            self.assertEqual(data.bank_positions(pid, "teacher", L), reference(pid, "teacher", L))


class TestScoringAndCostModel(unittest.TestCase):
    def test_math_extraction(self):
        self.assertEqual(data.extract_math("so 3 + 4 = 7. The answer is \\boxed{1,234}."), "1234")
        self.assertEqual(data.extract_math("She earns $18 per day... total 18.0"), "18")
        self.assertIsNone(data.extract_math("no number"))
        self.assertEqual(data.gsm8k_gold("blah\n#### 1,000"), "1000")

    def test_short_scoring(self):
        p = {"domain": "short", "family": 0, "answer": "May"}
        self.assertTrue(data.score(p, " May", "eos")["correct"])
        self.assertTrue(data.score(p, "May", "eos")["format_compliant"])
        self.assertFalse(data.score(p, "The month is May.", "eos")["format_compliant"])

    def test_speedup_model(self):
        self.assertAlmostEqual(predicted_speedup(0.0, 4, 0.0, 1.0), 1.0)
        be = break_even_alpha(2, 0.5, 1.2)
        self.assertAlmostEqual(1 + be + be ** 2, 2.2, places=6)
        self.assertIsNone(break_even_alpha(2, 2.0, 2.0))
        self.assertEqual(break_even_alpha(4, 0.0, 0.5), 0.0)


if __name__ == "__main__":
    unittest.main()
