"""The wire format: OpenAI's /v1/completions, the de-facto standard.

Any OpenAI-compatible client (the `openai` Python package, LangChain,
curl scripts) can talk to a server that speaks this. A request:

    POST /v1/completions
    {"prompt": "Once upon a time", "max_tokens": 40, "temperature": 0.8,
     "top_p": 0.9, "stream": false, "stop": ["\\n\\n"], "seed": 1}

A response (stream: false):

    {"id": "cmpl-...", "object": "text_completion", "created": 1732200000,
     "model": "gpt2",
     "choices": [{"text": " there was...", "index": 0,
                  "logprobs": null, "finish_reason": "length"}],
     "usage": {"prompt_tokens": 4, "completion_tokens": 40, "total_tokens": 44}}

finish_reason is "length" (hit max_tokens) or "stop" (a stop string, or
the model's end-of-text token).

Streaming (stream: true) sends Server-Sent Events instead: one
`data: <json>\\n\\n` line per piece of text, the same shape as above but
"object": "text_completion" with only the new text in choices[0].text,
then a final `data: [DONE]\\n\\n`.

Order of work: parse_request, completion_body, sse (tests/test_protocol.py)
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


class BadRequest(ValueError):
    """Anything wrong with the client's request: becomes an HTTP 400."""


@dataclass
class CompletionRequest:
    prompt: str
    max_tokens: int = 16
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: Optional[int] = None  # None = no top-k
    stream: bool = False
    stop: List[str] = field(default_factory=list)  # up to 4 strings; [] = none
    seed: Optional[int] = None  # None = random each time


def parse_request(
    body: bytes,  # the raw POST body, e.g. b'{"prompt": "hi", "max_tokens": 5}'
) -> CompletionRequest:
    """bytes -> CompletionRequest. Raise BadRequest (with a message a human
    can act on) for:

    - body that isn't valid JSON, or isn't a JSON object
    - missing "prompt", or a prompt that isn't a string
    - max_tokens not an int >= 1          (bool is an int in Python: reject it)
    - temperature not a number in [0, 2]
    - top_p not a number in (0, 1]
    - top_k not null or an int >= 1
    - stream not a bool
    - stop not null, a string, or a list of up to 4 non-empty strings
      (a single string becomes a one-item list; null becomes [])
    - seed not null or an int

    Unknown fields are ignored (clients send extras like "n" or "user")."""
    try:
        payload = json.loads(body)

        if not isinstance(payload, dict):
            raise BadRequest("Expected JSON")

        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise BadRequest("No prompt passed")

        max_tokens = payload.get("max_tokens", 16)
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
        ):
            raise BadRequest("Incorrect Value for max tokens")

        temperature = payload.get("temperature", 1.0)
        if (
            not isinstance(temperature, (int, float))
            or temperature < 0
            or temperature > 2
        ):
            raise BadRequest("temperature must be a number in [0, 2]")

        top_p = payload.get("top_p", 1.0)
        if not isinstance(top_p, float) or top_p <= 0 or top_p > 1.0:
            raise BadRequest("top_p must be a number in (0, 1])")

        top_k = payload.get("top_k")
        if top_k is not None and isinstance(top_k, int) and top_k < 1:
            raise BadRequest("top_k must be an int non null or int >= 1")

        stream = payload.get("stream", False)
        if not isinstance(stream, bool):
            raise BadRequest("stream must be a bool")

        stop = payload.get("stop", None)
        if stop is not None and not (isinstance(stop, str) or isinstance(stop, list)):
            raise BadRequest("stop must be a string or a list if non null")

        if stop is not None:
            if isinstance(stop, str):
                stop = [stop]
            elif not all(isinstance(x, str) and x for x in stop) or len(stop) > 4:
                raise BadRequest(
                    "stop as a list must be a list of non-empty str of length up to 4"
                )

        seed = payload.get("seed")
        if seed is not None and not isinstance(seed, int):
            raise BadRequest("seed must be an int if non-null")

        return CompletionRequest(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stream=stream,
            stop=[] if stop is None else stop,
            seed=seed,
        )
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise BadRequest("invalid body")


def completion_body(
    cid: str,  # "cmpl-" + a uuid hex
    created: int,  # unix seconds, int(time.time())
    model: str,  # engine.name, e.g. "gpt2"
    text: str,  # the whole completion
    finish_reason: str,  # "length" or "stop"
    prompt_tokens: int,
    completion_tokens: int,
) -> Dict[str, Any]:  # the JSON-ready dict shown in the module docstring
    """The non-streaming response dict (see the module docstring)."""
    return {
        "id": cid,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [
            {"text": text, "index": 0, "logprobs": None, "finish_reason": finish_reason}
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def chunk_body(
    cid: str,
    created: int,
    model: str,
    text: str,  # only the NEW text since the last chunk
    finish_reason: Optional[str] = None,  # None until the last chunk
) -> Dict[str, Any]:
    """One streaming event's dict: same shape, no "usage", only new text,
    finish_reason null until the last chunk."""
    return {
        "id": cid,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [
            {"text": text, "index": 0, "logprobs": None, "finish_reason": finish_reason}
        ],
    }


def sse(
    data: Union[Dict[str, Any], str],  # a chunk_body dict, or the string "[DONE]"
) -> bytes:  # b'data: {...}\n\n'
    """One Server-Sent Event as bytes: b"data: " + payload + b"\\n\\n".
    payload is json.dumps(data) for a dict, or the string itself
    (for "[DONE]"). Encode as UTF-8."""
    payload = data if isinstance(data, str) else json.dumps(data)
    return f"data: {payload}\n\n".encode("utf-8")


def error_body(message: str, kind: str = "invalid_request_error") -> Dict[str, Any]:
    return {"error": {"message": message, "type": kind}}
