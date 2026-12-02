"""Trained PyTorch model -> a folder your Sprint 4 code loads.

The output folder looks exactly like Sprint 4's data/gpt2/:

    config.json  model.safetensors  vocab.json  merges.txt

so GPT2.from_dir (Sprint 4), the KV cache (Sprint 5), the server
(Sprint 6), batching (Sprint 7) and quantization (Sprint 9) all run your
model unchanged. PyTorch is only for training.

You write gpt2_tensors (tests/test_export.py). export_dir is scaffold.
"""

import json
import os
import shutil
from typing import Dict

import numpy as np

from .deps import gpt2_dir, sprint
from .model import GPT

# The four Linear layers per block. nn.Linear keeps (out, in); GPT-2's
# checkpoint keeps (in, out). These need a transpose; nothing else does.
LINEAR_WEIGHTS = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)


def gpt2_tensors(
    model: GPT,
) -> Dict[str, np.ndarray]:  # GPT-2 name -> float32 array, Sprint 4 shapes
    """Every parameter as GPT-2 names it, as float32 NumPy, in GPT-2's layout.

    model.state_dict() already uses GPT-2's names ("wte.weight",
    "h.0.attn.c_attn.weight", ...). For each (name, tensor):
      - tensor.detach().float().cpu().numpy()
      - names ending in one of LINEAR_WEIGHTS: transpose (.T), then
        np.ascontiguousarray so the bytes are written in the new order
      - everything else as is (embeddings, LayerNorms, biases)

    Example, n_embd 768:
      "h.0.attn.c_attn.weight": torch (2304, 768)  ->  numpy (768, 2304)
      "h.0.attn.c_attn.bias":   (2304,)            ->  (2304,)
      "wte.weight":             (50257, 768)       ->  (50257, 768)

    The result must have exactly the names and shapes of Sprint 4's
    expected_shapes(cfg)."""
    gpt_tensors = {}
    model_state = model.state_dict()
    for name, tensor in model_state.items():
        nparray = tensor.detach().float().cpu().numpy()
        if name.endswith(LINEAR_WEIGHTS):
            nparray = np.ascontiguousarray(nparray.T)
        gpt_tensors[name] = nparray
    return gpt_tensors


def hf_config(model: GPT) -> Dict[str, object]:
    """config.json in Hugging Face's GPT-2 format (what Sprint 4 reads)."""
    c = model.cfg
    return {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "activation_function": "gelu_new",
        "vocab_size": c.vocab_size,
        "n_positions": c.n_ctx,
        "n_ctx": c.n_ctx,
        "n_embd": c.n_embd,
        "n_head": c.n_head,
        "n_layer": c.n_layer,
        "layer_norm_epsilon": 1e-5,
        "bos_token_id": 50256,
        "eos_token_id": 50256,
    }


def export_dir(model: GPT, path: str) -> str:
    """Write config.json + model.safetensors (with Sprint 4's own writer)
    and copy GPT-2's tokenizer files next to them."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(hf_config(model), f, indent=2)
    sprint("sprint-04-gpt2").safetensors.save(
        os.path.join(path, "model.safetensors"), gpt2_tensors(model)
    )
    for name in ("vocab.json", "merges.txt"):
        shutil.copy(os.path.join(gpt2_dir(), name), os.path.join(path, name))
    return path
