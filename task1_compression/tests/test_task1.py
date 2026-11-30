"""CPU unit tests:  python -m unittest task1_compression.tests.test_task1 -v"""
import math
import unittest

import torch

from task1_compression import config as C
from task1_compression.layerwise import LayerwiseRunner, ref_energy, row_err
from task1_compression.modeling import Snapshot, check_eligible, eligible_linears, param_accounting
from task1_compression.pruning import (allocate_sparsity, exact_zero_counts, k_vector, nm_mask, rowwise_mask,
                                       uniform_zero_counts)
from task1_compression.quantization import _apply_folds, allocate_bits, make_quant_fn, quantize_groupwise
from task1_compression.storage import pack_bits, packed_serialized_bytes, quant_bytes, unpack_bits
from task1_compression.evaluation import encode_pair, hs_doc
from task1_compression.tests.smoke import CharTokenizer, make_model


class QuantizerTests(unittest.TestCase):
    def test_formula_and_levels(self):
        torch.manual_seed(0)
        w = torch.randn(16, 300)            # 300 -> 3 groups, last one padded
        for b in (2, 3, 4, 8):
            deq, q, s, z = quantize_groupwise(w, b, return_codes=True)
            self.assertEqual(q.shape, (16, 3, 128))
            self.assertLessEqual(int(q.max()), 2 ** b - 1)
            # every group has at most 2^b distinct values and error <= s/2 (+ fp16 scale rounding)
            g = torch.cat([w, w[:, -1:].expand(16, 84)], 1).view(16, 3, 128)
            dg = torch.cat([deq, deq[:, -1:].expand(16, 84)], 1).view(16, 3, 128)
            self.assertTrue(((g - dg).abs() <= s.float()[..., None] * 0.5 + 1e-3).all())
            self.assertTrue(len(torch.unique(dg[0, 0])) <= 2 ** b)
            # reconstruct the brief's formula directly
            sf = s.float()[..., None]
            recon = sf * (torch.clamp(torch.round(g / sf) + z.float()[..., None], 0, 2 ** b - 1) - z.float()[..., None])
            self.assertTrue(torch.allclose(recon[:, :, :].reshape(16, -1)[:, :300], deq, atol=1e-6))

    def test_packing_roundtrip_and_bytes(self):
        torch.manual_seed(1)
        for b in (2, 3, 4, 8):
            for shape in ((24, 256), (7, 300)):
                w = torch.randn(*shape)
                _, q, s, z = quantize_groupwise(w, b, return_codes=True)
                pk = pack_bits(q, b)
                self.assertTrue(torch.equal(unpack_bits(pk, b, q.numel()), q.reshape(-1).to(torch.int32)))
                self.assertEqual(packed_serialized_bytes(q, s, z, b)["total"], quant_bytes(*shape, b)["total"])
        # chunked packing gives identical streams
        codes = torch.randint(0, 8, (1000,), dtype=torch.uint8)
        self.assertTrue(torch.equal(pack_bits(codes, 3, chunk=64), pack_bits(codes, 3)))

    def test_qwen_budget_numbers(self):
        # 4-bit, g=128: 4 bits payload + (16 + 4)/128 bits metadata per weight
        b = quant_bytes(8960, 1536, 4)
        self.assertEqual(b["total"], 8960 * 1536 // 2 + 8960 * 12 * 2 + 8960 * 12 // 2)


class PruningTests(unittest.TestCase):
    def test_rowwise_exact(self):
        S = torch.rand(10, 50)
        k = k_vector(10, 123)
        m = rowwise_mask(S, k)
        self.assertEqual(int(m.sum()), 123)
        self.assertTrue(torch.equal(m.sum(1), k))
        # pruned entries are the lowest scores of each row
        for r in range(10):
            kept_min = S[r][~m[r]].min()
            if m[r].any():
                self.assertLessEqual(S[r][m[r]].max().item(), kept_min.item())

    def test_nm(self):
        S = torch.rand(6, 16)
        m = nm_mask(S, 2, 4)
        self.assertTrue((m.view(6, 4, 4).sum(-1) == 2).all())

    def test_allocation(self):
        sens = [1, 3, 10, 100, 2, 50, 7, 5]
        for target in (0.5, 0.75):
            for lam in (0.04, 0.16, 0.5):
                a = allocate_sparsity(sens, target, lam)
                self.assertAlmostEqual(sum(a) / len(a), target, places=6)
                self.assertTrue(all(C.P3_SMIN - 1e-9 <= x <= C.P3_SMAX + 1e-9 for x in a))
                self.assertLess(a[3], a[0])            # most sensitive block pruned least
        shapes = {(l, p): (64 if p != "down_proj" else 32, 32 if p != "down_proj" else 64)
                  for l in range(8) for p in C.ELIGIBLE}
        tgt = sum(uniform_zero_counts(shapes, 0.5).values())
        zc = exact_zero_counts(shapes, allocate_sparsity(sens, 0.5, 0.1), tgt)
        self.assertEqual(sum(zc.values()), tgt)

    def test_bit_knapsack(self):
        import random
        rng = random.Random(0)
        err = {u: {2: rng.random() * 10, 3: rng.random() * 3, 4: rng.random(), 8: rng.random() * 0.01} for u in range(30)}
        cost = {u: {b: (u + 1) * b * 10 for b in C.MIXED_BITS} for u in range(30)}
        budget = sum(cost[u][3] for u in cost)
        ch, tot, est = allocate_bits(err, cost, budget)
        self.assertLessEqual(tot, budget)
        self.assertEqual(tot, sum(cost[u][ch[u]] for u in ch))
        uniform3 = sum(err[u][3] for u in err)
        self.assertLessEqual(est, uniform3 + 1e-9)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = make_model()

    def test_eligible_and_tied(self):
        info = check_eligible(self.model)
        self.assertEqual(info["n_eligible_matrices"], 7 * 4)
        acct = param_accounting(self.model)
        self.assertTrue(acct["tied_embeddings"])
        manual = sum(p.numel() for p in self.model.parameters())   # parameters() de-duplicates ties
        self.assertEqual(acct["unique_params"], manual)
        self.assertNotIn("lm_head", " ".join(e.name for e in eligible_linears(self.model)))

    def test_runner_matches_model(self):
        ids = torch.randint(1, 500, (8, 64))
        r = LayerwiseRunner(self.model, ids, chunk=4)
        hs = self.model(ids, output_hidden_states=True, use_cache=False).hidden_states
        self.assertTrue(torch.allclose(r.inps, hs[0], atol=1e-5))
        x = r.inps
        for i, layer in enumerate(self.model.model.layers[:-1]):
            x = r.forward_block(layer, x)
            self.assertTrue(torch.allclose(x, hs[i + 1], atol=1e-4))

    def test_gram_error_identity(self):
        X = torch.randn(200, 32)
        W = torch.randn(16, 32)
        dW = torch.randn(16, 32) * 0.1
        G = X.t() @ X
        direct = ((X @ dW.t()) ** 2).sum()
        self.assertTrue(torch.allclose(row_err(dW, G).sum(), direct, rtol=1e-4))
        self.assertTrue(torch.allclose(ref_energy(W, G), ((X @ W.t()) ** 2).sum(), rtol=1e-4))

    def test_awq_fold_preserves_function(self):
        ids = torch.randint(1, 500, (8, 64))
        ref = self.model(ids, use_cache=False).logits
        snap = Snapshot(self.model)
        runner = LayerwiseRunner(self.model, ids, chunk=4)
        bm = {(e.layer, e.proj): 4 for e in eligible_linears(self.model)}
        recs = runner.run(make_quant_fn(bm, C.AWQ_ALPHA_GRID, quantize=False, model_cfg=self.model.config),
                          propagate="dense", block_error=False, verbose=False)
        new = self.model(ids, use_cache=False).logits
        self.assertTrue(torch.allclose(new, ref, atol=1e-4), (new - ref).abs().max())
        self.assertTrue(all(r["fold_check_rel"] < 1e-8 for r in recs))
        snap.restore(self.model)
        self.assertTrue(torch.allclose(self.model(ids, use_cache=False).logits, ref))

    def test_awq_never_worse_than_rtn_on_objective(self):
        ids = torch.randint(1, 500, (8, 64))
        runner = LayerwiseRunner(self.model, ids, chunk=4)
        bm = {(e.layer, e.proj): 3 for e in eligible_linears(self.model)}
        recs = runner.run(make_quant_fn(bm, C.AWQ_ALPHA_GRID, model_cfg=self.model.config, pack=True),
                          propagate="dense", verbose=False)
        for r in recs:
            for g in r["groups"].values():
                self.assertLessEqual(g["loss_best"], g["loss_rtn"] + 1e-9)


class HellaSwagFormatTests(unittest.TestCase):
    def test_doc(self):
        ex = {"activity_label": "Baking cookies", "ctx_a": "A woman stands.", "ctx_b": "she [title] mixes",
              "endings": ["adds flour.", "x [step] y", "c", "d"], "label": "1"}
        d = hs_doc(ex)
        self.assertEqual(d["query"], "Baking cookies: A woman stands. She. mixes")
        self.assertEqual(d["choices"][1], "x y")
        ctx, cont = encode_pair(CharTokenizer(), "abc ", "def")
        self.assertEqual(len(ctx), 3)
        self.assertEqual(len(cont), 4)


if __name__ == "__main__":
    unittest.main()
