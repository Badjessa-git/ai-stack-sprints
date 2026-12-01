# Sprint 06 guide: what each function takes and returns

The README explains *why* this sprint exists. This file explains *what each
function does*, with one input → output example per function, taken from
the tests. Work through it in the README's order.

## The big picture: one request

```
client                        your server
  │  POST /v1/completions         │
  │  {"prompt": "Hi", ...}  ────► │ parse_request(body)      bytes -> CompletionRequest
  │                               │ engine.encode(prompt)    "Hi" -> [72, 105]   (FakeEngine: one id per byte)
  │                               │ run_completion(...)      tokens -> text pieces
  │                               │
  │  stream: false                │
  │ ◄──── ONE JSON reply ──────── │ completion_body(...)     everything at once
  │                               │
  │  stream: true                 │
  │ ◄──── event ───────────────── │ sse(chunk_body(...))     "Hel"
  │ ◄──── event ───────────────── │ sse(chunk_body(...))     "lo"
  │ ◄──── data: [DONE] ────────── │ sse("[DONE]")            end of stream
```

`FakeEngine` (src/engine.py) is what the tests use. It "generates" the fixed
text `"Hello! Café 😀. The end."` one **byte** per token, then the end-of-text
token (id 256). So `é` arrives as 2 tokens and `😀` as 4. That's deliberate:
it forces you to handle half characters.

---

## Step 1: `parse_request(body)` — protocol.py

**In:** the raw POST body, as bytes. **Out:** a `CompletionRequest`, or raise `BadRequest`.

```python
parse_request(b'{"prompt": "hi"}')
# -> CompletionRequest(prompt="hi", max_tokens=16, temperature=1.0, top_p=1.0,
#                      top_k=None, stream=False, stop=[], seed=None)

parse_request(b'{"prompt": "x", "stop": "\\n\\n"}').stop    # -> ["\n\n"]   (a string becomes a list)
parse_request(b'{"prompt": "x", "stop": null}').stop        # -> []
parse_request(b'{"prompt": "x", "top_p": 3}')               # raises BadRequest("... top_p ...")
```

- **Missing fields get the defaults** shown above. Use `payload.get("max_tokens", 16)`.
- **"A number"** means int or float, but not bool. JSON `0` arrives as a Python `int`.
- **`True` is an int in Python.** Reject it explicitly wherever an int is expected.
- **"X not null or Y"** in the docstring means: raise unless X is `None` or Y.
  So for top_k: `top_k is not None and (not an int, or a bool, or < 1)`.
- **Every error message names its field.** A test checks that `"top_p"` is in the message.
- **Return a `CompletionRequest(...)`**, not `True`.

Rejected by the tests: `b"not json"`, `b"[1, 2]"` (not an object), no prompt,
`prompt=5`, `max_tokens` of `0`, `2.5` or `True`, temperature `-0.1`, `2.5` or
`"hot"`, top_p `0` or `1.5`, `top_k=0`, `stream="yes"`, `stop=[""]`, five stop
strings, `stop=5`, `seed="one"`.

---

## Step 2: the reply bodies — protocol.py

These three do no logic. They pack values into the exact shape OpenAI
clients expect.

### `completion_body(cid, created, model, text, finish_reason, prompt_tokens, completion_tokens)`

The whole answer at once (`stream: false`).

```python
completion_body("cmpl-1", 100, "gpt2", " hi", "length", 4, 2)
# ->
{
    "id": "cmpl-1",
    "object": "text_completion",          # always this string
    "created": 100,
    "model": "gpt2",
    "choices": [                          # a LIST holding one dict
        {"text": " hi", "index": 0, "logprobs": None, "finish_reason": "length"}
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
}
```

`text` and `finish_reason` go **inside** `choices[0]`, not at the top level.
Dictionary keys are **strings**: `"prompt_tokens": prompt_tokens`.

### `chunk_body(cid, created, model, text, finish_reason=None)`

One piece of a stream. It has the same shape, minus `"usage"` (the totals
aren't known yet). `text` holds only the new piece.

```python
chunk_body("cmpl-1", 100, "gpt2", "x")
# -> {"id": "cmpl-1", "object": "text_completion", "created": 100, "model": "gpt2",
#     "choices": [{"text": "x", "index": 0, "logprobs": None, "finish_reason": None}]}
```

Only the **last** chunk has a `finish_reason` (`"stop"` or `"length"`).

### `sse(data)`

Wraps one message in the Server-Sent Events format: `data: ` + payload + a
blank line, as bytes.

```python
sse("[DONE]")       # -> b"data: [DONE]\n\n"           (a string goes in as-is)
sse({"a": "é"})     # -> b'data: {"a": "\\u00e9"}\n\n'  (a dict goes through json.dumps)
```

The `\n\n` is how the client knows one event ended. A stream on the wire:

```
data: {"id": "cmpl-1", ..., "choices": [{"text": "Hel", ...}]}

data: {"id": "cmpl-1", ..., "choices": [{"text": "lo", ...}]}

data: [DONE]

```

---

## Step 3: `TextStream` — streaming.py

**Problem:** one character can span several tokens. Decoding each token on
its own prints `�`.

**Job:** take bytes in, return only the text that's complete, and hold back a
partial character until its last byte arrives.

```python
ts = TextStream()
ts.push(b"ab")                    # -> "ab"
emoji = "😀".encode()             # 4 bytes: f0 9f 98 80
ts.push(emoji[:1])                # -> ""        (holding 1 byte)
ts.push(emoji[1:3])               # -> ""        (holding 3 bytes)
ts.push(emoji[3:] + b"!")         # -> "😀!"     (complete now)

ts = TextStream()
ts.push("é".encode()[:1])         # -> ""
ts.flush()                        # -> "�"       (stream ended mid-character)
```

The `__init__` hint names `codecs.getincrementaldecoder("utf-8")(errors="replace")`.
Its `.decode(data)` does exactly the holding back, and `.decode(b"", final=True)`
is the flush.

---

## Step 4: `StopBuffer` — streaming.py

**Problem:** with `stop=["END"]`, the model may produce `"E"`, then `"N"`, then
`"D"` as separate tokens. If you send the `"E"` before you know it's part of a
stop string, you can't take it back.

**Job:** `push(text)` returns `(safe_text, stopped)`. Hold back any tail that
could still become a stop string.

```python
sb = StopBuffer(["END"])
sb.push("abcE")     # -> ("abc", False)   holding "E"   (could be the start of END)
sb.push("N")        # -> ("", False)      holding "EN"
sb.push("D!")       # -> ("", True)       found END: stop, never send it

sb = StopBuffer(["END"])
sb.push("xEN")      # -> ("x", False)     holding "EN"
sb.push("x")        # -> ("ENx", False)   false alarm: "ENx" can't become END, release it

StopBuffer(["\n\n"]).push("one\n\ntwo")   # -> ("one", True)   text before the stop only
StopBuffer(["b", "a"]).push("xxabc")      # -> ("xx", True)    the EARLIEST stop wins
StopBuffer([]).push("anything")           # -> ("anything", False)
```

**The rule for what to hold:** the longest tail of `held + text` that is a
*prefix* of some stop string. For `"abcE"` and `"END"`, the tail `"E"` is a
prefix of `"END"`, so hold it and release `"abc"`.

---

## Step 5: `run_completion(engine, req, prompt_ids)` — streaming.py

**Job:** tie it all together. Tokens go in; `(text, finish_reason, n_tokens)`
pieces come out. Both endpoints use it.

```
for each token from engine.generate(prompt_ids, req):
    n += 1
    token == engine.eot_id  -> yield (flushed text, "stop", n) and end
    bytes = engine.token_bytes(token)
    text  = text_stream.push(bytes)
    safe, stopped = stop_buffer.push(text)
    stopped -> yield (safe, "stop", n) and end
    safe    -> yield (safe, None, n)
ran out of tokens -> flush both, yield (rest, "length", n)
```

Examples (FakeEngine with the given reply):

```python
run(FakeEngine("Hi é"), max_tokens=100)
# pieces join to "Hi é"; last piece's finish_reason is "stop" (the eot token); all others None

run(FakeEngine("Hello"), max_tokens=3)
# joins to "Hel"; last piece is (..., "length", 3)

run(FakeEngine("aé"), max_tokens=2)            # 'a' + the first byte of é
# joins to "a�"                                (flush turns the half character into �)

run(FakeEngine("one\n\ntwo"), max_tokens=100, stop=["\n\n"])
# joins to "one"; last finish_reason "stop"

run(FakeEngine("abc"), max_tokens=100)
# last piece's n_tokens is 4                   (3 bytes + the eot token)
```

**The last thing yielded always has a finish_reason**, even if its text is `""`.

---

## Steps 6–8: the HTTP server — server.py

An HTTP response is just bytes: a status line, headers, a blank line, then
the body. `http.server` writes the first parts for you:

```python
self.send_response(200)                                  # "HTTP/1.0 200 OK"
self.send_header("Content-Type", "application/json")
self.send_header("Content-Length", str(len(body)))
self.end_headers()                                       # the blank line
self.wfile.write(body)                                   # the body, as bytes
```

### Step 6: `send_json(status, obj)` and `do_GET()`

`send_json` is the five lines above, with `body = json.dumps(obj).encode("utf-8")`.

| Request | Response |
|---|---|
| `GET /health` | `200 {"status": "ok"}` |
| `GET /v1/models` | `200 {"object": "list", "data": [{"id": "fake", "object": "model"}]}` (id = `self.server.engine.name`) |
| `GET /nope` | `404 {"error": {"message": ..., "type": ...}}` (use `error_body`) |

### Step 7: `do_POST()`, non-streaming

1. Path isn't `/v1/completions`: 404.
2. Read the body: `self.rfile.read(int(self.headers.get("Content-Length", 0)))`.
3. `parse_request`. On `BadRequest`, send `400 error_body(str(e))`.
4. `ids = engine.encode(req.prompt)`; `cid = "cmpl-" + uuid.uuid4().hex`; `created = int(time.time())`.
5. `with self.server.lock:`, then either `_stream(...)` or join every text piece from
   `run_completion` and send `200 completion_body(...)`.
   - `prompt_tokens = len(ids)`
   - `completion_tokens` = the last piece's `n_tokens`

What the tests expect (FakeEngine, prompt `"Hi"`):

```python
POST {"prompt": "Hi", "max_tokens": 100}                  # text = the whole reply, finish_reason "stop",
                                                           # prompt_tokens 2, completion_tokens len(reply bytes) + 1
POST {"prompt": "Hi", "max_tokens": 5}                     # text "Hello", finish_reason "length", completion_tokens 5
POST {"prompt": "Hi", "max_tokens": 100, "stop": ["😀"]}   # text "Hello! Café ", finish_reason "stop"
POST b"{oops"                             # 400, error.type "invalid_request_error"
```

### Step 8: `_stream(req, ids, cid, created)`

```python
self.send_response(200)
self.send_header("Content-Type", "text/event-stream")
self.send_header("Cache-Control", "no-cache")
self.end_headers()                        # NO Content-Length: the length isn't known yet
for text, finish, n in run_completion(...):
    if text or finish:                    # skip empty pieces unless they carry a finish_reason
        self.wfile.write(sse(chunk_body(cid, created, model, text, finish)))
        self.wfile.flush()                # send it NOW, not when the buffer fills
self.wfile.write(sse("[DONE]"))
```

Wrap the loop in `try/except (BrokenPipeError, ConnectionResetError)`. A
client that disconnects mid-stream is normal, not a crash.

What the tests check:
- The stream ends with `[DONE]`.
- There are more than 3 chunks (token by token, not all at once).
- The chunk texts join to the full reply.
- Only the last chunk has a `finish_reason`.
- Every chunk has the same `id`.
- The first token arrives before half the total time (flushing works).
- Streamed text == non-streamed text.

---

## Try it

```bash
make serve-fake          # no model needed
curl localhost:8000/health
curl localhost:8000/v1/completions -d '{"prompt": "hi", "max_tokens": 8}'
curl -N localhost:8000/v1/completions -d '{"prompt": "hi", "stream": true}'   # watch the events arrive
```
