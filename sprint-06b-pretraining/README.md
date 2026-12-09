# Sprint 6.5: Pretraining GPT-2 from scratch (mini-sprint)

## Why this sprint

Sprint 4 ran OpenAI's GPT-2 in your code. This sprint trains your own:
the same 124M-parameter shape, started from **random weights**, taught
only by FineWeb-Edu. After about a week of training on this Mac it's
your model, run by your own Sprint 4–9 code, and you can race it against
OpenAI's GPT-2 on the same eval.

Two choices make it short:

- **PyTorch trains it.** Sprints 2 and 3 already built autograd by hand
  twice. Here you write the model and the training step, and PyTorch's
  autograd and the Mac's GPU do the backward pass ~20–50× faster than
  NumPy would. Once training ends, PyTorch is gone: `export.py` writes
  the weights in GPT-2's file format, and your Sprint 4 NumPy code runs them.
- **GPT-2's shape and tokenizer.** The model plugs straight into Sprints
  4–9 (KV cache, server, batching, quantization) and the playground,
  and the comparison with OpenAI's GPT-2 is like for like.

**Why FineWeb-Edu:** web pages kept only if a classifier rated them
educational. In the SmolLM2 ablations it led on knowledge and reasoning
benchmarks, and community 124M GPT-2 runs on it match or beat OpenAI's
GPT-2 small on HellaSwag. OpenAI's GPT-2 was trained on WebText, ~100B
tokens of Reddit-linked pages; this run gets ~2.5B tokens of better text.

Learning goals:

1. Write GPT-2 again, batched, in PyTorch, and prove it computes exactly
   what your NumPy Sprint 4 version does.
2. Explain gradient accumulation and why each micro-batch loss is divided.
3. Explain warmup + cosine decay, weight decay on matrices only, and
   gradient clipping, the standard GPT-2/3 recipe.
4. Run a multi-day job that survives Ctrl-C, crashes and reboots.

## The plan

You write 7 short functions; everything else is scaffold. `GUIDE.md` has
an input → output example for each. A step is done when its tests pass.

| Step | What | File | Tests |
|------|------|------|-------|
| 1 | `MLP.forward` | `src/model.py` | `TestMLP` |
| 2 | `CausalSelfAttention.forward` | `src/model.py` | `TestAttention` |
| 3 | `Block.forward`, `GPT.forward` | `src/model.py` | `TestBlock`, `TestGPT` |
| 4 | `lr_at` | `src/train.py` | `TestLR` |
| 5 | `train_step` | `src/train.py` | `TestTrainStep` |
| 6 | `gpt2_tensors` | `src/export.py` | `TestNamesAndShapes`, `TestSprint4RunsIt` |
| 7 | `make speed`, `make smoke`, then `make train` | | the run itself |

`TestSprint4RunsIt` is the acceptance test: your PyTorch model's weights,
exported, give the same logits in your Sprint 4 NumPy GPT-2.

## Run it

```bash
make setup     # PyTorch, tiktoken, pyarrow into the repo's .venv (once)
make test      # all three test files (tiny models, CPU, seconds)
make speed     # tokens/sec on this Mac, and days per 2.5B tokens
make data      # FineWeb-Edu: 4 shards, ~2.9B tokens (~8.6 GB download, ~1 min per shard here)
make smoke     # 2 minutes on a tiny model: data, eval, checkpoint, export all work
make train     # the long run (~1 week). Ctrl-C saves; run it again to resume.

make export    # export the latest checkpoint, mid-run is fine
make bpb       # your model vs OpenAI's GPT-2 in bits/byte, run by your Sprint 4 code
```

To chat with it in the playground once exported, see `../playground/README.md`.

**The run, by default:** 124M parameters, 1,024-token context, 524,288
tokens per optimizer step (64 micro-batches of 8 × 1,024), 4,769 steps
= 2.5B tokens, peak learning rate 6e-4 with 5% warmup and cosine decay,
bfloat16 autocast. `pretrain.py --help` lists the knobs.

## Results

| | |
|---|---|
| Training speed, 124M, M4 Pro GPU (`make speed`) | ~4,370 tokens/sec bf16, ~4,170 fp32 → 2.5B tokens in ~6.6 days |
| Your model, WikiText-103 bits/byte (`make bpb`) | **1.250** |
| OpenAI GPT-2 small, same eval | 1.103 (measured with your model, ~1.12 earlier) |
| Your best Sprint 3 model, same eval | 1.253 |
| Your model, FineWeb-Edu held-out `val.bin` (32,768 tokens) | **0.995** |
| OpenAI GPT-2 small, same eval | 0.991 |
| Final train / val loss | 3.2528 / 3.3090 (step 4,769) |

Run finished 2026-12-08: 4,769 steps, 2.5B tokens, ~6.6 days at ~4,400
tokens/sec on the M4 Pro. Measured 2026-12-09.

**What the two evals say:** on the kind of text it trained on, your model
matches OpenAI's GPT-2 (0.995 vs 0.991) on ~40× less data (2.5B tokens vs
~100B). On Wikipedia it's 13% worse (1.250 vs 1.103): GPT-2's WebText is
broader, FineWeb-Edu is educational web pages. Same architecture, same
size: the gap is the data, not the code. The FineWeb-Edu eval isn't a
`make` target yet; it's `bpb()` from `benchmarks/bpb.py` run on the first
32,768 ids of `data/fineweb-edu/val.bin`.

## Before writing the post

- **Scale.** OpenAI trained GPT-2 small on ~100B tokens; Chinchilla's rule
  of thumb (~20 tokens per parameter) says 2.5B is "compute-optimal" for
  124M, not "fully trained". Modern small models train far past that:
  SmolLM2-135M saw 2 trillion tokens.
- **What production does differently:** many GPUs (data parallel, sharded
  optimizer), flash attention kernels, torch.compile, data mixtures
  (web + code + math), and a learning-rate schedule chosen so training
  can be extended (warmup-stable-decay) instead of cosine.
- **Speed.** Karpathy's llm.c trained GPT-2 small on 10B tokens in about
  90 minutes on 8 A100s, so this Mac's week is roughly an hour or two of
  one modern datacenter GPU.

## What AI wrote

- All scaffold: `src/data.py`, `src/deps.py`, the `__init__` methods and
  weight init in `src/model.py`, `make_optimizer` and `TrainConfig` in
  `src/train.py`, `hf_config` and `export_dir` in `src/export.py`, all of
  `data/` and `benchmarks/`, the tests, the Makefile, this README,
  `GUIDE.md` and `POST.md`.
- You write: the four `forward` methods, `lr_at`, `train_step` and `gpt2_tensors`.

## Post status

Not started. Outline in `POST.md`.
