import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.deps import sprint  # noqa: E402
from src.export import export_dir, gpt2_tensors  # noqa: E402
from src.model import GPT, GPTConfig  # noqa: E402

g4 = sprint("sprint-04-gpt2").gpt2  # YOUR Sprint 4 NumPy GPT-2

TINY = GPTConfig(vocab_size=64, n_ctx=16, n_embd=32, n_head=4, n_layer=2)


def tiny_trained_looking(seed: int = 0) -> GPT:
    """Random weights everywhere, biases and LayerNorms included, so a
    missed transpose or a swapped tensor can't hide behind zeros and ones."""
    torch.manual_seed(seed)
    m = GPT(TINY).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


def s4_config(cfg: GPTConfig):
    return g4.GPT2Config(vocab_size=cfg.vocab_size, n_ctx=cfg.n_ctx, n_embd=cfg.n_embd,
                         n_head=cfg.n_head, n_layer=cfg.n_layer)


class TestNamesAndShapes(unittest.TestCase):
    def setUp(self):
        self.m = tiny_trained_looking()
        self.t = gpt2_tensors(self.m)

    def test_exactly_sprint4s_names_and_shapes(self):
        want = g4.expected_shapes(s4_config(TINY))
        self.assertEqual(sorted(self.t), sorted(want))
        for name, shape in want.items():
            self.assertEqual(self.t[name].shape, shape, name)

    def test_float32_numpy(self):
        for name, a in self.t.items():
            self.assertIsInstance(a, np.ndarray, name)
            self.assertEqual(a.dtype, np.float32, name)

    def test_linear_weights_transposed(self):
        w = self.m.h[0].attn.c_attn.weight.detach().numpy()  # (3C, C) in torch
        np.testing.assert_array_equal(self.t["h.0.attn.c_attn.weight"], w.T)  # (C, 3C) for GPT-2
        w = self.m.h[1].mlp.c_proj.weight.detach().numpy()
        np.testing.assert_array_equal(self.t["h.1.mlp.c_proj.weight"], w.T)

    def test_embeddings_not_transposed(self):
        np.testing.assert_array_equal(self.t["wte.weight"], self.m.wte.weight.detach().numpy())
        np.testing.assert_array_equal(self.t["wpe.weight"], self.m.wpe.weight.detach().numpy())


class TestSprint4RunsIt(unittest.TestCase):
    """The acceptance test: your Sprint 4 NumPy code, given the exported
    tensors, computes the same logits as your PyTorch model."""

    def test_same_logits(self):
        m = tiny_trained_looking()
        ids = [3, 17, 42, 0, 63, 8, 8, 21, 5, 11]
        with torch.no_grad():
            want = m(torch.tensor([ids]))[0][0].numpy()
        got = g4.GPT2(s4_config(TINY), gpt2_tensors(m)).forward(ids)
        np.testing.assert_allclose(got, want, atol=2e-4, rtol=1e-4)

    def test_export_dir_loads_with_from_dir(self):
        m = tiny_trained_looking(seed=1)
        ids = [1, 2, 3, 4, 5]
        with tempfile.TemporaryDirectory() as d:
            export_dir(m, d)
            self.assertTrue(all(os.path.exists(os.path.join(d, f)) for f in
                                ("config.json", "model.safetensors", "vocab.json", "merges.txt")))
            got = g4.GPT2.from_dir(d).forward(ids)
        with torch.no_grad():
            want = m(torch.tensor([ids]))[0][0].numpy()
        np.testing.assert_allclose(got, want, atol=2e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
