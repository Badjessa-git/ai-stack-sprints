#!/usr/bin/env python3
"""Several models behind one OpenAI-compatible server, with a chat route,
so Open WebUI can talk to them. (AI-written tooling, not a sprint.)

    python3 playground/server.py                       # gpt2 + sprint3-rx4k + fake on :8000
    python3 playground/server.py --models gpt2,sprint3

Routes:
    GET  /health
    GET  /v1/models              every loaded model
    POST /v1/completions         Sprint 6's route; "model" picks the engine
    POST /v1/chat/completions    what Open WebUI calls (see below)

It reuses your Sprint 6 code for everything that matters: run_completion
(UTF-8 across tokens, stop strings), completion_body, chunk_body, sse,
error_body, and the Handler's send_json. It adds only the routing and the
chat wrapping.

**Chat on a base model.** Neither GPT-2 nor the Sprint 3 model was trained
on conversations, so the messages become a plain transcript:

    <system message, if any>

    User: What is the capital of France?
    Assistant:

and generation stops at "\\nUser:", the point where a base model starts
writing the next turn itself. Real chat models use a trained template with
special tokens instead (that's the Sprint 8 Instruct add-on).
"""

import argparse
import json
import os
import sys
import threading
import time
import uuid
import warnings
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=RuntimeWarning)
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engines import ENGINES, CompletionRequest, context_limit, s6  # noqa: E402

Handler = s6.server.Handler
BadRequest = s6.protocol.BadRequest
completion_body = s6.protocol.completion_body
chunk_body = s6.protocol.chunk_body
error_body = s6.protocol.error_body
sse = s6.protocol.sse
run_completion = s6.streaming.run_completion

CHAT_STOP = "\nUser:"


# ---------- request parsing (lenient: Open WebUI sends many extras) ----------

def _number(payload: Dict[str, Any], key: str, default, lo, hi, kind=float):
    v = payload.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadRequest(f"{key} must be a number")
    v = kind(v)
    if not lo <= v <= hi:
        raise BadRequest(f"{key} must be in [{lo}, {hi}]")
    return v


def build_request(payload: Dict[str, Any], prompt: str, default_max: int,
                  extra_stop: Optional[str] = None) -> CompletionRequest:
    max_tokens = payload.get("max_tokens") or payload.get("max_completion_tokens") or default_max
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise BadRequest("max_tokens must be an int >= 1")
    top_k = payload.get("top_k")
    top_k = int(top_k) if isinstance(top_k, (int, float)) and not isinstance(top_k, bool) and top_k >= 1 else None
    top_p = _number(payload, "top_p", 1.0, 0.0, 1.0)
    stop = payload.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
        raise BadRequest("stop must be a string or a list of non-empty strings")
    if extra_stop and extra_stop not in stop:
        stop = stop + [extra_stop]
    seed = payload.get("seed")
    return CompletionRequest(
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=_number(payload, "temperature", 0.8, 0.0, 2.0),
        top_p=top_p if top_p > 0 else 1.0,
        top_k=top_k,
        stream=bool(payload.get("stream", False)),
        stop=stop,
        seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else None,
    )


def _text(content: Any) -> str:
    """A message's content: a string, or OpenAI's list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def chat_prompt(messages: List[Dict[str, Any]]) -> str:
    """Messages -> a plain transcript ending in "Assistant:"."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list")
    system, turns = [], []
    for m in messages:
        if not isinstance(m, dict):
            raise BadRequest("each message must be an object")
        role, text = m.get("role"), _text(m.get("content")).strip()
        if role == "system":
            system.append(text)
        elif role == "assistant":
            turns.append(f"Assistant: {text}")
        else:
            turns.append(f"User: {text}")
    head = "\n".join(system) + "\n\n" if system else ""
    return head + "\n".join(turns) + "\nAssistant:"


# ---------- response shapes for /v1/chat/completions ----------

def chat_body(cid, created, model, text, reason, n_prompt, n_out) -> Dict[str, Any]:
    return {
        "id": cid, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": reason}],
        "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out,
                  "total_tokens": n_prompt + n_out},
    }


def chat_chunk(cid, created, model, delta, reason=None) -> Dict[str, Any]:
    return {
        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
    }


# ---------- the handler ----------

class PlaygroundHandler(Handler):
    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            data = [{"id": name, "object": "model", "owned_by": "ai-stack-sprints"}
                    for name in self.server.engines]
            self.send_json(200, {"object": "list", "data": data})
        else:
            self.send_json(404, error_body(f"no route {self.path}"))

    def do_POST(self) -> None:
        chat = self.path == "/v1/chat/completions"
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self.send_json(404, error_body(f"no route {self.path}"))
            return
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                payload = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise BadRequest("body is not valid JSON")
            if not isinstance(payload, dict):
                raise BadRequest("body must be a JSON object")

            name = payload.get("model") or next(iter(self.server.engines))
            engine = self.server.engines.get(name)
            if engine is None:
                self.send_json(404, error_body(
                    f"unknown model {name!r}; have {list(self.server.engines)}", "not_found_error"))
                return

            if chat:
                req = build_request(payload, chat_prompt(payload.get("messages")), 200, CHAT_STOP)
            else:
                prompt = payload.get("prompt")
                if not isinstance(prompt, str) or not prompt:
                    raise BadRequest("prompt must be a non-empty string")
                req = build_request(payload, prompt, 16)
        except BadRequest as e:
            self.send_json(400, error_body(str(e)))
            return

        ids = engine.encode(req.prompt)
        limit = context_limit(engine)
        if limit:  # keep the newest tokens, leaving room for the reply
            req.max_tokens = min(req.max_tokens, limit // 2)
            ids = ids[-(limit - req.max_tokens):]

        cid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        with self.server.lock:
            if req.stream:
                self._stream_any(engine, req, ids, cid, created, chat)
            else:
                text, reason, n = self._collect(engine, req, ids)
                make = chat_body if chat else completion_body
                self.send_json(200, make(cid, created, engine.name, text, reason, len(ids), n))

    def _collect(self, engine, req, ids) -> Tuple[str, Optional[str], int]:
        parts, reason, n = [], None, 0
        for text, reason, n in run_completion(engine, req, ids):
            parts.append(text)
        return "".join(parts), reason, n

    def _stream_any(self, engine, req, ids, cid, created, chat) -> None:
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if chat:  # OpenAI's first chat chunk announces the role
                self.wfile.write(sse(chat_chunk(cid, created, engine.name, {"role": "assistant", "content": ""})))
            for text, reason, _ in run_completion(engine, req, ids):
                if not (text or reason):
                    continue
                if chat:
                    if text:
                        self.wfile.write(sse(chat_chunk(cid, created, engine.name, {"content": text})))
                    if reason:
                        self.wfile.write(sse(chat_chunk(cid, created, engine.name, {}, reason)))
                else:
                    self.wfile.write(sse(chunk_body(cid, created, engine.name, text, reason)))
                self.wfile.flush()
            self.wfile.write(sse("[DONE]"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return  # the client went away: stop generating


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--models", default="gpt2,sprint3,fake",
                    help=f"comma-separated, from {sorted(ENGINES)}")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    engines = {}
    for key in args.models.split(","):
        t = time.time()
        engine = ENGINES[key.strip()]()
        engines[engine.name] = engine
        print(f"loaded {engine.name} in {time.time() - t:.1f}s", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), PlaygroundHandler)
    server.daemon_threads = True
    server.engines = engines
    server.engine = next(iter(engines.values()))  # for any inherited code path
    server.lock = threading.Lock()
    server.verbose = args.verbose
    print(f"serving {', '.join(engines)} on http://{args.host}:{args.port}/v1  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
