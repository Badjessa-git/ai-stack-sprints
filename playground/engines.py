"""Engines for the playground. (AI-written tooling, not a sprint.)

Each engine has the same five things as Sprint 6's src/engine.py:
name, eot_id, encode, token_bytes, generate.

- fake, gpt2: Sprint 6's FakeEngine and GPT2Engine, unchanged.
- sprint3:    your best Sprint 3 model (rx4k-full, 1.253 bits/byte on
              WikiText-103), sampled with your Sprint 5 `sample`.
- mine:       your Sprint 6.5 model (GPT-2 shape, trained from scratch),
              from its latest export.
"""

import importlib.util
import os
import sys
from typing import Iterator, List

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_sprint6_deps():
    """Sprint 6's src/deps.py, which loads any sprint's src/ under its own
    name (so the many `src` packages don't clash)."""
    path = os.path.join(REPO, "sprint-06-inference-server", "src", "deps.py")
    spec = importlib.util.spec_from_file_location("playground_deps", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sprint = _load_sprint6_deps().sprint
s6 = sprint("sprint-06-inference-server")
FakeEngine = s6.engine.FakeEngine
GPT2Engine = s6.engine.GPT2Engine
CompletionRequest = s6.protocol.CompletionRequest

BEST_SPRINT3_RUN = "d512-n4-nodrop-rx4k-full-wiki103"


class Sprint3Engine:
    """Your Sprint 3 transformer behind the Sprint 6 server.

    It has no KV cache and sees only its last `block_size` (64) tokens:
    every step runs the full forward pass over that window. It also has no
    end-of-text token, so it stops at max_tokens or a stop string."""

    eot_id = -1  # never produced

    def __init__(self, run: str = BEST_SPRINT3_RUN, name: str = "sprint3-rx4k") -> None:
        root = os.path.join(REPO, "sprint-03-transformer")
        run_dir = os.path.join(root, "runs", "v3", run)
        # Sprint 3 imports itself as the top-level package `src`, so it
        # must be on sys.path; nothing else in the playground uses `src`.
        for p in (os.path.join(REPO, "sprint-01-bpe-tokenizer", "part3"),
                  os.path.join(root, "benchmarks"), root):
            if p not in sys.path:
                sys.path.insert(0, p)
        from test_models_v3 import load, read_run  # Sprint 3's own loader

        info = read_run(run_dir)
        self.model, _, _ = load(info)
        from regex_tokenizer import RegexBPETokenizer

        self.tok = RegexBPETokenizer.load(os.path.join(run_dir, "merges.json"))
        self.table = self.tok.token_bytes  # id -> bytes (a property)
        self.block_size = info["cfg"]["block_size"]
        self.name = name
        self._sample = sprint("sprint-05-kv-cache").sampling.sample

    def encode(self, text: str) -> List[int]:
        # The regex tokenizer puts a space at the START of the next word,
        # so a trailing space is a token the model rarely saw.
        return self.tok.encode(text.rstrip(" "))

    def token_bytes(self, i: int) -> bytes:
        return self.table[i]

    def generate(self, ids: List[int], req: CompletionRequest) -> Iterator[int]:
        rng = np.random.default_rng(req.seed)
        ids = list(ids)
        top_p = req.top_p if req.top_p < 1.0 else None
        for _ in range(req.max_tokens):
            logits = self.model(ids[-self.block_size:], training=False).data[-1]
            nxt = self._sample(logits, req.temperature, req.top_k, top_p, rng)
            ids.append(nxt)
            yield nxt


def context_limit(engine) -> int:
    """How many tokens the engine can attend to (0 = no limit).
    GPT-2 refuses prompts past 1,024 tokens, so the server trims long
    chats to fit; Sprint 3 slides its own 64-token window."""
    model = getattr(engine, "model", None)
    cfg = getattr(model, "cfg", None)
    return getattr(cfg, "n_ctx", 0) or 0


# Your Sprint 6.5 model, once `make export` has written its folder. It's
# GPT-2-shaped, so Sprint 6's GPT2Engine (your Sprint 4 + 5 code) runs it.
MINE_DIR = os.path.join(REPO, "sprint-06b-pretraining", "runs", "fineweb-124m", "export")


def MineEngine():
    if not os.path.exists(os.path.join(MINE_DIR, "model.safetensors")):
        raise SystemExit(f"no export at {MINE_DIR}: run `make export` in sprint-06b-pretraining/")
    engine = GPT2Engine(MINE_DIR)
    engine.name = "mine-124m"
    return engine


ENGINES = {
    "fake": lambda: FakeEngine(delay=0.02),
    "gpt2": GPT2Engine,
    "sprint3": Sprint3Engine,
    "mine": MineEngine,
}
