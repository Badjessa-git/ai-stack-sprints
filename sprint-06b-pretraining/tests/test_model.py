import math
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPT, MLP, Block, CausalSelfAttention, GPTConfig  # noqa: E402

TINY = GPTConfig(vocab_size=64, n_ctx=16, n_embd=32, n_head=4, n_layer=2)


def tiny(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(TINY).eval()


class TestMLP(unittest.TestCase):
    def test_shape(self):
        torch.manual_seed(0)
        self.assertEqual(MLP(TINY)(torch.randn(2, 5, 32)).shape, (2, 5, 32))

    def test_matches_by_hand(self):
        torch.manual_seed(0)
        m = MLP(TINY)
        x = torch.randn(1, 3, 32)
        h = x @ m.c_fc.weight.T + m.c_fc.bias
        h = 0.5 * h * (1 + torch.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h**3)))
        want = h @ m.c_proj.weight.T + m.c_proj.bias
        torch.testing.assert_close(m(x), want, atol=1e-5, rtol=1e-5)


class TestAttention(unittest.TestCase):
    def test_shape(self):
        torch.manual_seed(0)
        self.assertEqual(CausalSelfAttention(TINY)(torch.randn(2, 7, 32)).shape, (2, 7, 32))

    def test_causal(self):
        """Changing position 5 must not change outputs 0..4."""
        torch.manual_seed(0)
        a = CausalSelfAttention(TINY)
        x = torch.randn(1, 8, 32)
        x2 = x.clone()
        x2[0, 5] += 1.0
        y, y2 = a(x), a(x2)
        torch.testing.assert_close(y[:, :5], y2[:, :5])
        self.assertFalse(torch.allclose(y[:, 5:], y2[:, 5:]))

    def test_first_position_attends_only_to_itself(self):
        """Position 0 sees only itself, so its output is c_proj(v_0)."""
        torch.manual_seed(0)
        a = CausalSelfAttention(TINY)
        x = torch.randn(1, 4, 32)
        v0 = (x[0, 0] @ a.c_attn.weight.T + a.c_attn.bias)[64:]
        want = v0 @ a.c_proj.weight.T + a.c_proj.bias
        torch.testing.assert_close(a(x)[0, 0], want, atol=1e-5, rtol=1e-5)

    def test_batch_rows_independent(self):
        torch.manual_seed(0)
        a = CausalSelfAttention(TINY)
        x = torch.randn(3, 6, 32)
        torch.testing.assert_close(a(x)[1:2], a(x[1:2]), atol=1e-6, rtol=1e-5)


class TestBlock(unittest.TestCase):
    def test_residuals(self):
        """With attn and mlp zeroed out, a block is the identity."""
        torch.manual_seed(0)
        b = Block(TINY)
        for lin in (b.attn.c_proj, b.mlp.c_proj):
            torch.nn.init.zeros_(lin.weight)
            torch.nn.init.zeros_(lin.bias)
        x = torch.randn(2, 5, 32)
        torch.testing.assert_close(b(x), x)


class TestGPT(unittest.TestCase):
    def test_logits_shape_and_no_loss(self):
        m = tiny()
        logits, loss = m(torch.randint(0, 64, (2, 10)))
        self.assertEqual(logits.shape, (2, 10, 64))
        self.assertIsNone(loss)

    def test_loss_at_init_is_uniform_guess(self):
        """Random init predicts ~uniformly: loss ~ ln(V) = ln(64) = 4.16."""
        m = tiny()
        x = torch.randint(0, 64, (4, 16))
        _, loss = m(x, torch.randint(0, 64, (4, 16)))
        self.assertEqual(loss.shape, ())
        self.assertAlmostEqual(loss.item(), math.log(64), delta=0.15)

    def test_loss_is_cross_entropy_of_logits(self):
        m = tiny()
        x, y = torch.randint(0, 64, (2, 6)), torch.randint(0, 64, (2, 6))
        logits, loss = m(x, y)
        want = -torch.log_softmax(logits, -1).gather(-1, y[..., None]).mean()
        torch.testing.assert_close(loss, want, atol=1e-5, rtol=1e-5)

    def test_causal_end_to_end(self):
        m = tiny()
        x = torch.randint(0, 64, (1, 12))
        x2 = x.clone()
        x2[0, 8] = (x2[0, 8] + 1) % 64
        torch.testing.assert_close(m(x)[0][:, :8], m(x2)[0][:, :8])

    def test_tied_output_layer(self):
        """The logits come from wte: changing wte changes every logit row."""
        m = tiny()
        x = torch.randint(0, 64, (1, 4))
        before = m(x)[0].clone()
        with torch.no_grad():
            m.wte.weight[7] += 1.0  # token 7's embedding AND its output row
        after = m(x)[0]
        self.assertFalse(torch.allclose(before[..., 7], after[..., 7]))

    def test_positions_matter(self):
        m = tiny()
        logits, _ = m(torch.tensor([[5, 5, 5, 5]]))
        self.assertFalse(torch.allclose(logits[0, 1], logits[0, 3]))

    def test_124M(self):
        """GPT-2 small has 124,439,808 parameters (wte counted once: it's tied)."""
        from src.model import CONFIGS

        with torch.device("meta"):  # no memory, no time: shapes only
            m = GPT(CONFIGS["124M"])
        self.assertEqual(m.n_params(), 124_439_808)


if __name__ == "__main__":
    unittest.main()
