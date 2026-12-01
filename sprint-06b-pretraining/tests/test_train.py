import copy
import math
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPT, GPTConfig  # noqa: E402
from src.train import TrainConfig, lr_at, make_optimizer, train_step  # noqa: E402

TINY = GPTConfig(vocab_size=64, n_ctx=16, n_embd=32, n_head=4, n_layer=2)
TC = TrainConfig(max_lr=1e-3, min_lr_frac=0.1, warmup_steps=10, total_steps=110)


class TestLR(unittest.TestCase):
    def test_warmup_is_linear(self):
        self.assertAlmostEqual(lr_at(0, TC), 1e-4)  # 1e-3 * 1/10
        self.assertAlmostEqual(lr_at(4, TC), 5e-4)  # 1e-3 * 5/10
        self.assertAlmostEqual(lr_at(9, TC), 1e-3)  # 1e-3 * 10/10: peak

    def test_cosine(self):
        self.assertAlmostEqual(lr_at(10, TC), 1e-3)  # progress 0: still the peak
        self.assertAlmostEqual(lr_at(60, TC), 5.5e-4)  # progress 0.5: halfway between 1e-3 and 1e-4
        want = 1e-4 + 0.5 * (1 + math.cos(math.pi * 0.25)) * 9e-4
        self.assertAlmostEqual(lr_at(35, TC), want)  # progress 0.25

    def test_after_the_end_stays_at_min(self):
        self.assertAlmostEqual(lr_at(110, TC), 1e-4)
        self.assertAlmostEqual(lr_at(10_000, TC), 1e-4)

    def test_never_increases_after_warmup(self):
        lrs = [lr_at(s, TC) for s in range(9, 200)]
        self.assertTrue(all(a >= b - 1e-15 for a, b in zip(lrs, lrs[1:])))


class TestTrainStep(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = GPT(TINY)
        self.opt = make_optimizer(self.model, TC)
        g = torch.Generator().manual_seed(1)
        self.x = torch.randint(0, 64, (4, 16), generator=g)
        self.y = torch.randint(0, 64, (4, 16), generator=g)

    def test_returns_loss_and_grad_norm(self):
        loss, norm = train_step(self.model, self.opt, [(self.x, self.y)], 1e-3, 1.0)
        self.assertIsInstance(loss, float)
        self.assertIsInstance(norm, float)
        self.assertAlmostEqual(loss, math.log(64), delta=0.15)
        self.assertGreater(norm, 0.0)

    def test_sets_the_learning_rate(self):
        train_step(self.model, self.opt, [(self.x, self.y)], 3e-4, 1.0)
        self.assertEqual([g["lr"] for g in self.opt.param_groups], [3e-4, 3e-4])

    def test_overfits_one_batch(self):
        """Same 64 tokens, 150 steps: a working step memorizes them."""
        for _ in range(150):
            loss, _ = train_step(self.model, self.opt, [(self.x, self.y)], 3e-3, 1.0)
        self.assertLess(loss, 0.5)

    def test_accumulation_equals_one_big_batch(self):
        """Two half batches must give the same update as the whole batch:
        each half's loss is divided by 2 before .backward()."""
        # Plain SGD, so the update IS the gradient (Adam would rescale it).
        m2 = copy.deepcopy(self.model)
        o1 = torch.optim.SGD(self.model.parameters(), lr=0.1)
        o2 = torch.optim.SGD(m2.parameters(), lr=0.1)
        l1, n1 = train_step(self.model, o1, [(self.x, self.y)], 0.1, 1e9)
        l2, n2 = train_step(m2, o2, [(self.x[:2], self.y[:2]), (self.x[2:], self.y[2:])], 0.1, 1e9)
        self.assertAlmostEqual(l1, l2, places=5)
        self.assertAlmostEqual(n1, n2, places=4)
        for a, b in zip(self.model.parameters(), m2.parameters()):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_clips_gradients(self):
        """With grad_clip tiny, the update is tiny too (norm is returned unclipped)."""
        before = [p.detach().clone() for p in self.model.parameters()]
        opt = torch.optim.SGD(self.model.parameters(), lr=1.0)
        _, norm = train_step(self.model, opt, [(self.x, self.y)], 1.0, 1e-6)
        self.assertGreater(norm, 1e-3)  # the real norm, before clipping
        moved = sum((p - b).pow(2).sum() for p, b in zip(self.model.parameters(), before)).sqrt()
        self.assertLess(moved.item(), 2e-6)  # SGD step of lr * clipped grad


if __name__ == "__main__":
    unittest.main()
