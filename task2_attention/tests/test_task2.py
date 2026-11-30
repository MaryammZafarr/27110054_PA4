"""CPU unit tests for every core piece of Task 2.  python -m unittest task2_attention.tests.test_task2 -v"""
from __future__ import annotations

import unittest

import torch

from task2_attention import attention as A
from task2_attention import config as C
from task2_attention import kv_budget as KB
from task2_attention import kv_policies as KP
from task2_attention import kv_quant as KQ
from task2_attention.kv_eval import extract_code, teacher_forced


def qkv(B=2, H=3, L=67, d=16, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(B, H, L, d, generator=g, dtype=dtype) for _ in range(4)]


def ref_attention(q, k, v):
    L = q.shape[-2]
    s = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    s = s.masked_fill(~torch.ones(L, L, dtype=torch.bool).tril(), float("-inf"))
    return torch.softmax(s, -1) @ v


class PartA(unittest.TestCase):
    def test_dense_tiled_sdpa_match_reference(self):
        q, k, v, do = qkv()
        ref = ref_attention(q, k, v)
        torch.testing.assert_close(A.dense_attention(q, k, v), ref)
        torch.testing.assert_close(A.sdpa_attention(q, k, v), ref)
        for tile in (1, 7, 16, 64, 128):
            torch.testing.assert_close(A.tiled_attention(q, k, v, tile=tile), ref)

    def test_gradients_match(self):
        q, k, v, do = qkv(L=40)
        grads = {}
        for name, fn in (("ref", ref_attention), ("dense", A.dense_attention),
                         ("tiled", lambda a, b, c: A.tiled_attention(a, b, c, tile=16))):
            ts = [t.clone().requires_grad_(True) for t in (q, k, v)]
            fn(*ts).backward(do)
            grads[name] = [t.grad for t in ts]
        for name in ("dense", "tiled"):
            for a, b in zip(grads[name], grads["ref"]):
                torch.testing.assert_close(a, b)

    def test_blocked_reference_equals_dense(self):
        from task2_attention.partA import reference
        q, k, v, do = qkv(L=50, dtype=torch.float32)
        o, dq, dk, dv = reference(q, k, v, do, torch.float64, block=16)
        ts = [t.double().clone().requires_grad_(True) for t in (q, k, v)]
        ro = ref_attention(*ts)
        ro.backward(do.double())
        torch.testing.assert_close(o, ro.detach())
        for a, b in zip((dq, dk, dv), (t.grad for t in ts)):
            torch.testing.assert_close(a, b)

    def test_causality(self):
        q, k, v, _ = qkv(L=48)
        k2, v2 = k.clone(), v.clone()
        k2[..., 20:, :] += 3
        v2[..., 20:, :] -= 3
        for fn in (A.dense_attention, A.sdpa_attention, lambda a, b, c: A.tiled_attention(a, b, c, tile=8)):
            self.assertEqual(float((fn(q, k, v)[..., :20, :] - fn(q, k2, v2)[..., :20, :]).abs().max()), 0.0)

    def test_all_masked_rows_zero(self):
        q, k, v, do = qkv(L=32)
        km = torch.ones(2, 32, dtype=torch.bool)
        km[:, :5] = False
        for fn in (lambda a, b, c: A.dense_attention(a, b, c, key_mask=km),
                   lambda a, b, c: A.tiled_attention(a, b, c, tile=8, key_mask=km)):
            ts = [t.clone().requires_grad_(True) for t in (q, k, v)]
            o = fn(*ts)
            o.backward(do)
            self.assertEqual(float(o[..., :5, :].abs().max()), 0.0)
            self.assertTrue(all(torch.isfinite(t.grad).all() for t in ts))
        o1 = A.dense_attention(q, k, v, key_mask=km)
        o2 = A.tiled_attention(q, k, v, tile=8, key_mask=km)
        torch.testing.assert_close(o1, o2)

    def test_extreme_scores_stable(self):
        q, k, v, _ = qkv(L=32, dtype=torch.float32)
        q = q * 1000
        self.assertTrue(torch.isfinite(A.dense_attention(q, k, v)).all())
        self.assertTrue(torch.isfinite(A.tiled_attention(q, k, v, tile=8)).all())
        self.assertFalse(torch.isfinite(A.dense_attention(q, k, v, stable=False)).all())


class PartB(unittest.TestCase):
    def test_linear_forms_agree_and_causal(self):
        q, k, v, _ = qkv(B=2, H=2, L=70, d=8, dtype=torch.float32)
        a = A.linear_cumsum(q, k, v)
        torch.testing.assert_close(A.linear_chunked(q, k, v, chunk=16), a, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(A.linear_recurrent(q, k, v), a, rtol=1e-4, atol=1e-5)
        k2 = k.clone()
        k2[..., 30:, :] += 1
        self.assertEqual(float((A.linear_cumsum(q, k2, v)[..., :30, :] - a[..., :30, :]).abs().max()), 0.0)

    def test_masks(self):
        w = A.window_allowed(256, 64, "cpu")
        self.assertTrue(bool(w[100, 37]) and not bool(w[100, 36]) and not bool(w[100, 101]))
        self.assertEqual(int(w[255].sum()), 64)
        d = A.dilated_allowed(256, C.DILATED_OFFSETS, "cpu")
        self.assertEqual(int(d[255].sum()), 64)
        self.assertTrue(bool(d[255, 3]) and not bool(d[255, 2]) and not bool(d[255, 0]))
        self.assertEqual(int(d[10].sum()), 3)          # offsets 0, 4, 8
        m = A.head_masks("dilated", 256, "cpu")
        self.assertEqual(tuple(m.shape), (4, 256, 256))
        self.assertTrue(torch.equal(m[0], w) and torch.equal(m[2], d))

    def test_masked_sdpa_matches_explicit(self):
        q, k, v, _ = qkv(B=1, H=4, L=80, d=8, dtype=torch.float32)
        m = A.head_masks("dilated", 80, "cpu")
        s = (q @ k.transpose(-1, -2)) / 8 ** 0.5
        ref = torch.softmax(s.masked_fill(~m[None], float("-inf")), -1) @ v
        torch.testing.assert_close(A.masked_sdpa(q, k, v, m), ref, rtol=1e-5, atol=1e-5)

    def test_topk_full_equals_dense(self):
        q, k, v, _ = qkv(L=20, dtype=torch.float32)
        torch.testing.assert_close(A.topk_attention(q, k, v, 20), ref_attention(q, k, v), rtol=1e-5, atol=1e-5)
        out = A.topk_attention(q, k, v, 1)
        s = (q @ k.transpose(-1, -2)).masked_fill(~torch.ones(20, 20, dtype=torch.bool).tril(), float("-inf"))
        torch.testing.assert_close(out, torch.gather(v, 2, s.argmax(-1, keepdim=True).expand(-1, -1, -1, v.shape[-1])))

    def test_model_loss_uses_only_query_positions(self):
        from task2_attention.mqar_model import MQARModel, mqar_loss
        torch.manual_seed(0)
        m = MQARModel("dense")
        tok = torch.randint(2, 64, (3, 256))
        qpos = torch.tensor([[200, 210], [220, 230], [240, 250]])
        ans = torch.randint(128, 192, (3, 2))
        logits = m(tok)
        ql = m.query_logits(tok, qpos)
        torch.testing.assert_close(ql[1, 0], logits[1, 220, 128:192])
        emb = m.emb.weight
        loss, _ = mqar_loss(m, tok, qpos, ans)
        loss.backward()
        tok_after = set(tok[:, 251:].flatten().tolist()) - set(tok[:, :251].flatten().tolist())
        for t in tok_after:   # tokens only after every query cannot influence a causal loss
            self.assertEqual(float(emb.grad[t].abs().sum()), 0.0)

    def test_all_model_kinds_same_params(self):
        from task2_attention.mqar_model import MQARModel, n_params
        from task2_attention.run_task2 import b3_window
        base = n_params(MQARModel("linear"))
        for kind in ("dense", "window", "dilated"):
            self.assertEqual(n_params(MQARModel(kind)), base)
        for nl in C.B3_LOCAL_HEAD_CHOICES:
            w = b3_window(nl)
            self.assertEqual(w, 16)
            self.assertEqual(n_params(MQARModel("hybrid", nl, w)), base)
            state = nl * 2 * w * C.HEAD_DIM + (C.N_HEADS - nl) * A.linear_state_values()
            self.assertLessEqual(state, C.N_HEADS * A.linear_state_values())
            x = torch.randint(0, 256, (2, 256))
            self.assertEqual(tuple(MQARModel("hybrid", nl, w)(x).shape), (2, 256, 256))

    def test_lr_schedule(self):
        from task2_attention.mqar_train import lr_at
        self.assertAlmostEqual(lr_at(0), C.B_LR / C.B_WARMUP)
        self.assertAlmostEqual(lr_at(C.B_WARMUP - 1), C.B_LR)
        self.assertAlmostEqual(lr_at(C.B_UPDATES - 1), C.B_FINAL_LR_FRAC * C.B_LR)

    def test_reachability_window_limit(self):
        from task2_attention.partB import reachability, theoretical
        r = reachability("window", {})
        self.assertEqual(r["max_two_layer_span"], 2 * (C.WINDOW - 1))
        self.assertGreater(reachability("dilated", {})["max_two_layer_span"], 250)
        t = theoretical("window")
        self.assertEqual(t["softmax_pairs_per_layer"], 4 * (64 * 65 // 2 + (256 - 64) * 64))


class PartCQuant(unittest.TestCase):
    def test_pack_roundtrip(self):
        for bits in (2, 4, 8):
            c = torch.randint(0, 2 ** bits, (3, 5, 64), dtype=torch.uint8)
            p = KQ.pack(c, bits)
            self.assertEqual(p.shape[-1], 64 * bits // 8)
            self.assertTrue(torch.equal(KQ.unpack(p, bits), c))

    def test_quant_error_bound_and_layouts(self):
        g = torch.Generator().manual_seed(1)
        x = (torch.randn(1, 2, 150, 128, generator=g) * 3).half()
        for layout in ("tokenwise", "channel"):
            for bits in (2, 4):
                p = KQ.encode(x, layout, bits)
                y = KQ.decode(p)
                self.assertTrue(torch.equal(y, KQ.fake_quant(x, layout, bits)))
                self.assertTrue(torch.equal(y[:, :, 128:], x[:, :, 128:]))           # trailing 22 tokens FP16
                err = (y[:, :, :128].float() - x[:, :, :128].float()).abs()
                groups = KQ.to_groups(x[:, :, :128].float(), layout)
                step = (groups.amax(-1) - groups.amin(-1)) / (2 ** bits - 1)
                self.assertLessEqual(float(err.max()), float(step.max()) * 0.5 + 0.02)
        # channel groups hold 64 consecutive tokens of one channel; tokenwise groups 64 channels of one token
        x = torch.arange(128 * 128, dtype=torch.float32).reshape(1, 1, 128, 128)
        gc = KQ.to_groups(x, "channel")
        self.assertTrue(torch.equal(gc[0, 0, 0, 5], x[0, 0, :64, 5]))
        gt = KQ.to_groups(x, "tokenwise")
        self.assertTrue(torch.equal(gt[0, 0, 7, 1], x[0, 0, 7, 64:128]))
        self.assertTrue(torch.equal(KQ.from_groups(gc, "channel", (1, 1, 128, 128)), x))

    def test_packed_bytes_equal_formula(self):
        ch = KB.channels(2, 2, 128)
        for L in (64, 100, 128, 2049):
            keys = [torch.randn(1, 2, L, 128).half() for _ in range(2)]
            for bits, layouts in ((4, ("channel", "tokenwise")), (2, ("channel", "tokenwise"))):
                for kl in layouts:
                    n = sum(KQ.encode(k, kl, bits).nbytes() + KQ.encode(k, "tokenwise", bits).nbytes() for k in keys)
                    self.assertEqual(n, KB.quant_bytes(L, bits, ch))
            self.assertEqual(KB.fp16_bytes(L, ch), 4 * 2 * 2 * 128 * L)

    def test_eviction_plan_is_maximal(self):
        ch = KB.channels(28, 2, 128)
        for L in (1990, 2048, 4100):
            budget = KB.quant_bytes(L, 4, ch)
            for pol, per, fixed in (("evict_question", 2, 0), ("evict_sink_recent", 0, 8)):
                p = KB.evict_plan(budget, L, ch, pol)
                n = p["n_kept"]
                self.assertLessEqual(KB.fp16_bytes(n, ch) + n * per + fixed, budget)
                self.assertGreater(KB.fp16_bytes(n + 1, ch) + (n + 1) * per + fixed, budget)

    def test_hybrid_plan_fits_and_is_maximal(self):
        ch = KB.channels(28, 2, 128)
        for L in (1990, 2048, 4100):
            budget = KB.quant_bytes(L, 4, ch)
            p = KB.hybrid_plan(budget, L, ch)
            self.assertLessEqual(p["total_bytes"], budget)
            self.assertEqual(p["n_low"] % 64, 0)
            self.assertEqual(p["n_low"] + p["n_residual_fp16"] + p["n_selected_fp16"], L)
            for n_sel in range(p["n_selected_fp16"] + 1, L + 1):
                self.assertGreater(KB.hybrid_bytes(L, n_sel, ch)["total_bytes"], budget)
            # indices counted once (shared ranking), not per layer/head
            self.assertEqual(p["index_bytes"], 2 * (p["n_selected_fp16"] + p["n_residual_fp16"]))


class PartCCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from task2_attention.tests.smoke import make_kv_model
        cls.model, cls.tok = make_kv_model()
        cls.model = cls.model.float()     # FP32 so path equivalence is tested tightly
        g = torch.Generator().manual_seed(3)
        cls.ids = torch.randint(3, 500, (1, 150), generator=g)
        cls.L = 120

    def test_split_prefill_equals_full_forward(self):
        m, ids, L = self.model, self.ids, self.L
        full = m(ids).logits[0, L:]
        cache, _ = KP.prefill(m, ids[:, :L])
        lg = KP.forward_tokens(m, ids[:, L:], cache, L, logits_to_keep=0)[0]
        torch.testing.assert_close(lg, full, rtol=1e-4, atol=1e-4)

    def test_eviction_keeps_original_positions(self):
        m, ids, L = self.model, self.ids, self.L
        cache, _ = KP.prefill(m, ids[:, :L])
        keep = sorted(set(range(8)) | set(range(L - 20, L)) | set(range(10, L, 3)))
        kidx = torch.tensor(keep)
        ev = KP.cache_from_tensors([l.keys.index_select(2, kidx) for l in cache.layers],
                                   [l.values.index_select(2, kidx) for l in cache.layers])
        lg = KP.forward_tokens(m, ids[:, L:], ev, L, logits_to_keep=0)[0]
        Lt = ids.shape[1]
        mask = torch.ones(Lt, Lt, dtype=torch.bool).tril()
        hide = torch.ones(L, dtype=torch.bool)
        hide[kidx] = False
        mask[L:, :L] &= ~hide
        ref = m(ids, attention_mask=mask[None, None]).logits[0, L:]
        torch.testing.assert_close(lg, ref, rtol=1e-4, atol=1e-4)
        # appending one more token keeps the physical length consistent
        lg2 = KP.forward_tokens(m, ids[:, :1], ev, Lt)
        self.assertEqual(KP.cache_len(ev), len(keep) + (Lt - L) + 1)
        self.assertTrue(torch.isfinite(lg2).all())

    def test_question_scores_reproduce_sdpa(self):
        m, ids, L = self.model, self.ids, self.L
        cache, _ = KP.prefill(m, ids[:, :L])
        sc, raw, diag = KP.question_scores(m, cache, ids[:, L:], L, validate=True)
        self.assertLess(max(diag["manual_vs_sdpa_attn_output_rel_err_per_layer"]), 1e-4)
        self.assertEqual(KP.cache_len(cache), L)                      # scoring does not touch the cache
        self.assertEqual(tuple(sc.shape), (L,))
        sel = KP.question_selection(sc, L, 100)
        self.assertEqual(len(sel), 100)
        self.assertTrue(set(range(8)) <= set(sel) and set(range(L - 64, L)) <= set(sel))

    def test_policies_respect_budget(self):
        L = 1000
        m, ids = self.model.half(), torch.randint(3, 500, (1, L), generator=torch.Generator().manual_seed(4))
        try:
            cache, _ = KP.prefill(m, ids)
            nl, nkv, hd = 2, 2, 64
            ch = KB.channels(nl, nkv, hd)
            budget = KB.quant_bytes(L, 4, ch)
            sc = torch.rand(L)
            for p in C.C_POLICIES[1:]:
                c, info, stream = KP.apply_policy(p, cache, L, ch, budget, sc)
                self.assertLessEqual(info["compressed_bytes"], budget)
                if p == "int4_kivi":
                    self.assertEqual(info["compressed_bytes"], budget)
                if "pack_roundtrip_exact" in info:
                    self.assertTrue(info["pack_roundtrip_exact"])
            c, info, stream = KP.apply_policy("int4_kivi", cache, L, ch, budget)
            nq0 = stream.nq
            x = torch.randint(3, 500, (1, 64 - (L - nq0)))
            KP.forward_tokens(m, x, c, L)
            stream.update(c)
            self.assertEqual(stream.nq, nq0 + 64)
            self.assertEqual(stream.live_bytes(c), KB.quant_bytes(KP.cache_len(c), 4, ch))
        finally:
            self.model.float()

    def test_teacher_forced_shapes(self):
        m, ids, L = self.model, self.ids, self.L
        cache, lg = KP.prefill(m, ids[:, :L])
        lp = teacher_forced(m, cache, lg[0, -1], [5, 6, 7], L)
        self.assertEqual(tuple(lp.shape), (3, m.config.vocab_size))
        torch.testing.assert_close(lp.exp().sum(-1), torch.ones(3))

    def test_extract_code(self):
        self.assertEqual(extract_code("26836"), "26836")
        self.assertEqual(extract_code("The code is 12345."), "12345")
        self.assertIsNone(extract_code("123456"))
        self.assertIsNone(extract_code("1234"))
        self.assertEqual(extract_code("a 123456 b 54321"), "54321")

    def test_outlier_diagnostic_detects_channel_outlier(self):
        from task2_attention.kv_eval import kv_outlier_stats
        g = torch.Generator().manual_seed(0)
        k = torch.randn(1, 2, 150, 128, generator=g).half()
        k[:, 1, :, 5] += 60                      # one large-magnitude key channel, as in outlier-channel models
        v = torch.randn(1, 2, 150, 128, generator=g).half()
        (row,) = kv_outlier_stats(KP.cache_from_tensors([k], [v]), 4)
        self.assertEqual(row["k"]["top_channel"], 128 + 5)
        self.assertGreater(row["k"]["top_over_median_channel_max_abs"], 10)
        self.assertLess(row["v"]["top_over_median_channel_max_abs"], 3)
        self.assertGreater(row["k"]["rel_err_tokenwise"], 2 * row["k"]["rel_err_channelwise"])
        self.assertEqual(len(row["k"]["max_abs_per_channel"]), 256)


if __name__ == "__main__":
    unittest.main()
