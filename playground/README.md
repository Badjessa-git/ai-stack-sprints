# Playground: chat with your own models in Open WebUI

Not a sprint: tooling for trying the models out. It serves several models
behind one OpenAI-compatible server and points
[Open WebUI](https://github.com/open-webui/open-webui) at it.

| Model id | What it is | Context |
|----------|------------|---------|
| `gpt2` | GPT-2 small, run by your Sprint 4 code with the Sprint 5 KV cache | 1,024 tokens |
| `sprint3-rx4k` | Your best Sprint 3 model, `d512-n4-nodrop-rx4k-full-wiki103` (1.253 bits/byte), sampled with your Sprint 5 `sample` | 64 tokens (sliding window) |
| `fake` | Sprint 6's fixed reply, for checking the plumbing | — |

## Run it

Two terminals, from this folder:

```bash
make serve     # the models on http://127.0.0.1:8001/v1
make webui     # Open WebUI on http://localhost:8080 (first run downloads it, ~minutes)
```

Open http://localhost:8080 and pick a model at the top. There's no login
(`WEBUI_AUTH=False`), and chats are saved in `playground/.open-webui/`
(gitignored).

The sampling settings (temperature, top_p, top_k, max tokens, seed) are under
**Chat Controls** (the sliders icon, top right) and go straight to your
Sprint 5 sampler.

Without the UI:

```bash
curl -s localhost:8001/v1/models
curl -s localhost:8001/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "gpt2", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 40}'
curl -s localhost:8001/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "sprint3-rx4k", "prompt": "The history of the Roman Empire", "max_tokens": 40}'
```

## What to expect: these are base models

Neither model was trained on conversations. The chat route turns the
messages into a plain transcript and stops when the model starts writing
the next "User:" line itself:

```
<system prompt, if any>

User: What is the capital of France?
Assistant:
```

So the replies are continuations, not answers. GPT-2 rambles in forum
style; the Sprint 3 model writes Wikipedia-sounding text, and forgets
anything older than its last 64 tokens. That gap is what instruction
tuning closes. A model trained on a chat template (special tokens like
`<|im_start|>`, stopping on `<|im_end|>`) is the planned Sprint 8 add-on
with SmolLM-135M-Instruct.

Open WebUI's background tasks (chat titles, tags, follow-up suggestions,
autocomplete) are turned off in the Makefile. A base model can't do them,
and each one would hold the server's lock and delay your next reply.

One request runs at a time (the server's lock), so two browser tabs wait
for each other. Sprint 7's batching is what fixes that.

## How it's built

- `engines.py`: loads the models. `gpt2` and `fake` are Sprint 6's own
  engines. `Sprint3Engine` wraps your Sprint 3 transformer and tokenizer
  (via Sprint 3's `test_models_v3.load`) in the same five-method engine
  interface.
- `server.py`: a subclass of your Sprint 6 `Handler`. It adds routing by
  the request's `"model"` field, `/v1/chat/completions` (OpenAI's
  `chat.completion` / `chat.completion.chunk` shapes), and trimming GPT-2
  prompts to fit 1,024 tokens. Generation, UTF-8 handling, stop strings and
  SSE are your Sprint 6 code (`run_completion`, `sse`, `chunk_body`, ...).

## What AI wrote

All of `playground/`: `engines.py`, `server.py`, the Makefile and this
README. No sprint code was changed.
