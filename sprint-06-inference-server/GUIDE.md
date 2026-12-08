# Sprint 06 guide: an inference server, built from first principles

After Sprint 5 our GPT-2 writes about 50 tokens a second, but only from a Python prompt. In this sprint we put it behind HTTP, speaking the same `/v1/completions` API as OpenAI, so `curl`, the `openai` package or any later sprint can call it, and we stream the text out as it is generated. Most of the work is not HTTP: it is two bugs that streaming creates, half characters and stop strings split across tokens.

Every number in this guide comes from running the code (Python 3.12.13 from the repo's `.venv`, GPT-2 small from Sprint 4's download) on 2026-12-08, while a training run was using the same machine. The code under "The fix" passes all 38 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-read-and-check-the-request) · [Step 2](#step-2-the-reply-shapes) · [Step 3](#step-3-never-send-half-a-character) · [Step 4](#step-4-hold-back-what-might-become-a-stop-string) · [Step 5](#step-5-tokens-in-text-pieces-out) · [Step 6](#step-6-plain-http-responses) · [Step 7](#step-7-streaming-over-http) · [Step 8](#step-8-the-real-gpt-2-test) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **HTTP request / response** | Text sent over a network connection: a first line, header lines, a blank line, then an optional body. | `POST /v1/completions HTTP/1.1` |
| **status code** | The number on a response's first line saying how it went. | `200` OK, `400` bad request, `404` not found |
| **header** | One `Name: value` line of metadata before the body. | `Content-Type: application/json` |
| **Content-Length** | A header giving the body's size in bytes, so the reader knows where it ends. | `Content-Length: 16` |
| **endpoint** | One path the server answers. | `/v1/completions` |
| **JSON** | The text format for the bodies. `true`/`false`/`null` become Python `True`/`False`/`None`. | `{"prompt": "Hi", "stream": true}` |
| **OpenAI-compatible** | Accepts and returns the same JSON shapes as OpenAI's API, so their clients work unchanged. | |
| **token** | One unit the model produces. Here we treat it as a short run of **bytes**. | GPT-2 token 30325 = `b' \xf0\x9f\x98'` |
| **eot** | The end-of-text token: the model's way to say "I'm done". | GPT-2: 50256, FakeEngine: 256 |
| **UTF-8** | How text is stored as bytes: 1 byte for ASCII, 2–4 bytes for other characters. | `é` = `c3 a9`, `😀` = `f0 9f 98 80` |
| **lead / continuation byte** | The first byte of a UTF-8 character says how many bytes it has. The rest start with bits `10`. | `f0` = "4 bytes", `9f` = continuation |
| **replacement character** | `�` (U+FFFD): what a decoder prints for bytes that aren't a complete character. | `b'\xf0'.decode(errors="replace")` → `'�'` |
| **stop string** | Text that, once generated, ends the reply. It is not sent to the client. | `stop: ["\n\n"]` |
| **finish_reason** | Why a reply ended: `"stop"` (stop string or eot) or `"length"` (hit `max_tokens`). | |
| **SSE** | Server-Sent Events: a response that is a series of `data: ...` lines, each ended by a blank line. | `data: [DONE]` |
| **flush** | Push buffered output out now, instead of when the buffer fills. | `self.wfile.flush()` |
| **generator** | A function with `yield`. Its body runs only as the caller asks for the next value. | `for x in run_completion(...)` |
| **thread / lock** | A thread runs code alongside others. A lock lets only one thread at a time into a block. | `with self.server.lock:` |
| **TTFT** | Time to first token: how long until the client sees any text. | 0.02 s for one client on GPT-2 |
| **throughput** | Tokens produced per second, over all clients together. | 55 tokens/sec |

---

## The big picture

A completion request is a few lines of text over a socket. The answer is either one JSON body, or a stream of small JSON events:

```
client                          our server
  | POST /v1/completions           |
  | {"prompt": "Hi", ...}   -----> | parse_request         bytes -> CompletionRequest        Step 1
  |                                | engine.encode         "Hi" -> [72, 105]
  |                                | engine.generate       token ids, one at a time
  |                                |   TextStream          bytes -> whole characters         Step 3
  |                                |   StopBuffer          text -> text that can't be a stop Step 4
  |                                | run_completion        (text, finish_reason, n) pieces   Step 5
  |                                |
  | stream: false   <-- one body - | completion_body + send_json                    Steps 2, 6
  | stream: true    <-- data: {..."H"...}                                           Steps 2, 7
  |                 <-- data: {..."e"...}
  |                 <-- data: [DONE]
```

Why the middle two boxes exist, on real GPT-2 tokens:

```
"Café 😀"   ->  b'C' | b'af' | b'\xc3\xa9' | b' \xf0\x9f\x98' | b'\x80'
                                             ^ space + 3 of the emoji's 4 bytes
"one\n\ntwo" -> b'one' | b'\n' | b'\n' | b'two'
                         ^ stop=["\n\n"] is split across two tokens
```

Decode token by token and the client sees `�`. Check each token for `"\n\n"` and the first `"\n"` is already sent when the second one arrives.

The tests use `FakeEngine` (`src/engine.py`): it replies `"Hello! Café 😀. The end."` (23 characters, 27 bytes) one **byte** per token, then the eot token 256. So `é` takes 2 tokens and `😀` takes 4, every time.

| Step | Functions | Tests |
|---|---|---|
| 1 | `parse_request` | `TestParseRequest` |
| 2 | `completion_body`, `chunk_body`, `sse` | `TestBodies` |
| 3 | `TextStream` | `TestTextStream` |
| 4 | `StopBuffer` | `TestStopBuffer` |
| 5 | `run_completion` | `TestRunCompletion` |
| 6 | `send_json`, `do_GET`, `do_POST` | `TestRoutes`, `TestCompletions` |
| 7 | `_stream` | `TestStreaming`, `TestSlowEngine` |
| 8 | (nothing new: real GPT-2) | `tests/test_real_gpt2.py` |
| then | measure | `make load` |

---

## Step 1: read and check the request
### `parse_request`

> **The big idea:** the body comes from a stranger, so we check every field before it gets near the model, and turn every problem into one `BadRequest` that names the field.

**Before you start:** JSON and status code (see the [glossary](#glossary)).

#### The problem

The body is raw bytes: `b'{"prompt": "Hi", "max_tokens": 5}'`. It might not be JSON, might be a list, might miss the prompt, or might ask for `temperature: "hot"`. If a bad value reaches the model, the thread crashes and the client gets nothing useful. On the real engine, an empty prompt encodes to `[]` and `generate` fails with `IndexError: arrays used as indices must be of integer (or boolean) type`.

#### The obvious attempt

Load the JSON and pass it straight into the dataclass:

```python
# not-solution
def parse_request(body):
    return CompletionRequest(**json.loads(body))
```

Two tests error out:

```
test_all_fields:   TypeError: CompletionRequest.__init__() got an unexpected keyword argument 'user'
test_bad_requests: json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

Clients send extra fields (`"user"`, `"n"`), and a parse error must become a 400, not a crash. Worse, the bad values that *don't* crash go straight through: `{"prompt": "x", "temperature": "hot"}` gives `temperature='hot'`.

Even a careful `isinstance(max_tokens, int)` check has a hole. In Python, `bool` is a kind of `int`: `isinstance(True, int)` is `True` and `True + 1` is `2`. So `{"max_tokens": true}` passes and asks for 1 token.

#### The fix

```python
def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def parse_request(body):
    try:
        d = json.loads(body)
    except ValueError as e:
        raise BadRequest(f"body is not valid JSON: {e}")
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")

    prompt = d.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise BadRequest("prompt is required and must be a non-empty string")

    max_tokens = d.get("max_tokens", 16)
    if not _is_int(max_tokens) or max_tokens < 1:
        raise BadRequest("max_tokens must be an integer >= 1")

    temperature = d.get("temperature", 1.0)
    if not _is_number(temperature) or not 0 <= temperature <= 2:
        raise BadRequest("temperature must be a number in [0, 2]")

    top_p = d.get("top_p", 1.0)
    if not _is_number(top_p) or not 0 < top_p <= 1:
        raise BadRequest("top_p must be a number in (0, 1]")

    top_k = d.get("top_k")
    if top_k is not None and (not _is_int(top_k) or top_k < 1):
        raise BadRequest("top_k must be null or an integer >= 1")

    stream = d.get("stream", False)
    if not isinstance(stream, bool):
        raise BadRequest("stream must be true or false")

    stop = d.get("stop")
    if stop is None:
        stop = []
    elif isinstance(stop, str):
        stop = [stop]
    if (not isinstance(stop, list) or len(stop) > 4
            or not all(isinstance(s, str) and s for s in stop)):
        raise BadRequest("stop must be null, a string, or a list of up to 4 non-empty strings")

    seed = d.get("seed")
    if seed is not None and not _is_int(seed):
        raise BadRequest("seed must be null or an integer")

    return CompletionRequest(prompt, max_tokens, float(temperature), float(top_p),
                             top_k, stream, stop, seed)
```

1. **`except ValueError`** catches both broken JSON (`JSONDecodeError`) and bytes that aren't UTF-8 (`UnicodeDecodeError`): both are kinds of `ValueError`. `b'\xff'` becomes `BadRequest: body is not valid JSON: 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte`.
2. **`isinstance(d, dict)`.** `b"[1, 2]"` is valid JSON, but a list. Without this check, the next line fails with `AttributeError` on `.get`.
3. **`d.get(name, default)`** gives the documented default for a missing field and simply never looks at unknown ones. That is what lets `"user"` and `"n"` through harmlessly.
4. **`_is_int` / `_is_number`** reject `true` where a number is expected. They also matter for JSON's `0`, which arrives as a Python `int`, not a `float`: `top_p: 1` must be accepted. The range checks `0 <= t <= 2` also reject `NaN` (Python's `json` accepts it), because every comparison with `NaN` is `False`.
5. **Every message names its field**, because `test_message_names_the_field` checks that `"top_p"` is in the error, and because a client can only fix what it can see.

<details><summary>Going deeper</summary>

- **Why at most 4 stop strings, non-empty?** OpenAI's limit. An empty stop string would match at position 0 of any text and end every reply with nothing.
- **An empty prompt** is allowed by OpenAI, which adds a start token for you. Our GPT-2 engine doesn't, so we reject it.
</details>

> **Remember:** parse, then check each field's type and range, and raise one `BadRequest` that names the field. Remember that `True` is an `int` in Python and JSON `1` is an `int`, not a `float`.

#### Trace it

| body | result |
|---|---|
| `{"prompt":"x","stop":"END"}` | OK, `stop=['END']` |
| `{"prompt":"x","max_tokens":2.5}` | ? |
| `{"prompt":"x","top_p":1}` | ? |
| `{"prompt":"x","temperature":true}` | ? |
| `{"prompt":"x","top_k":"x"}` | ? |

<details><summary>Answers</summary>

- `max_tokens: 2.5` → `BadRequest: max_tokens must be an integer >= 1`.
- `top_p: 1` → OK, `top_p=1.0`.
- `temperature: true` → `BadRequest: temperature must be a number in [0, 2]`.
- `top_k: "x"` → `BadRequest: top_k must be null or an integer >= 1`.
</details>

#### Questions

1. Why check `isinstance(d, dict)` before anything else, when the next line would fail anyway?
   <details><summary>Answer</summary>It would fail with `AttributeError`, which isn't a `BadRequest`. The server only turns `BadRequest` into a 400. Anything else kills the handler and the client sees `RemoteDisconnected` (Step 6).</details>
2. A client sends `"stop": "\n"`. What does `req.stop` hold, and why convert it?
   <details><summary>Answer</summary>`["\n"]`. The API allows a string or a list. Converting once here means `StopBuffer` only ever sees a list.</details>
3. Would `if not top_k:` be a good test for "top_k is missing"?
   <details><summary>Answer</summary>No. It is also true for `0`, which should be rejected as invalid, not treated as "no top-k". Compare with `None` explicitly.</details>

#### Further reading

- [OpenAI API: Create completion](https://developers.openai.com/api/reference/resources/completions): every field we parse, its range and default, and "up to 4 sequences" for `stop`. ~10 min.
- [Python `json` module](https://docs.python.org/3/library/json.html): the JSON ↔ Python type table, and `json.loads` errors. ~10 min.

---

## Step 2: the reply shapes
### `completion_body` / `chunk_body` / `sse`

> **The big idea:** clients parse our output with fixed code, so the exact shape and the exact bytes are the contract.

**Before you start:** SSE (see the [glossary](#glossary)).

#### The problem

An OpenAI client reads `response["choices"][0]["text"]`. If `text` sits at the top level, or `choices` is a dict instead of a list, every client breaks. A stream has a second contract: how the client knows where one event ends.

#### The obvious attempt

Format the event with an f-string:

```python
# not-solution
def sse(data):
    return f"data: {data}\n\n".encode()

sse({"a": "é", "b": None})    # b"data: {'a': '\xc3\xa9', 'b': None}\n\n"
```

That inserts `str(dict)`, which is Python syntax, not JSON: single quotes and `None`. A client doing `json.loads` on it gets `JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)`.

#### The fix

```python
def chunk_body(cid, created, model, text, finish_reason=None):
    return {
        "id": cid,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"text": text, "index": 0, "logprobs": None,
                     "finish_reason": finish_reason}],
    }


def completion_body(cid, created, model, text, finish_reason, prompt_tokens, completion_tokens):
    body = chunk_body(cid, created, model, text, finish_reason)
    body["usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    return body


def sse(data):
    payload = data if isinstance(data, str) else json.dumps(data)
    return b"data: " + payload.encode("utf-8") + b"\n\n"
```

1. **`"choices"` is a list of one dict.** The API can return several alternatives per request (`n`). We always return one, at `index` 0.
2. **A chunk has no `"usage"`.** The totals aren't known until the end. Its `text` is only the new piece, and `finish_reason` is `None` until the last chunk.
3. **`completion_body` reuses `chunk_body`** and adds usage, so the two shapes cannot drift apart.
4. **`json.dumps`** writes real JSON. By default it escapes non-ASCII: `sse({"a": "é"})` is `b'data: {"a": "\\u00e9"}\n\n'`, pure ASCII on the wire, and `json.loads` turns it back into `é`.
5. **`b"\n\n"`** is the event's end. In SSE, a blank line means "this event is complete, deliver it". `"[DONE]"` is a plain string, not JSON, so it goes in as-is: `b"data: [DONE]\n\n"`.

A non-streaming reply on the wire, captured from our server:

```
HTTP/1.0 200 OK
Server: BaseHTTP/0.6 Python/3.12.13
Date: Tue, 08 Dec 2026 14:49:08 GMT
Content-Type: application/json
Content-Length: 283

{"id": "cmpl-...", "object": "text_completion", "created": 1796741348, "model": "fake",
 "choices": [{"text": "Hello", "index": 0, "logprobs": null, "finish_reason": "length"}],
 "usage": {"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7}}
```

> **Remember:** one dict shape for both modes; the stream drops `usage` and carries only new text. An SSE event is `data: ` + JSON + a blank line, and the stream ends with `data: [DONE]`.

#### Trace it

| call | result |
|---|---|
| `sse("[DONE]")` | `b"data: [DONE]\n\n"` (14 bytes) |
| `completion_body("c", 1, "gpt2", " hi", "length", 4, 2)["usage"]` | ? |
| `chunk_body("c", 1, "gpt2", "x")["choices"][0]["finish_reason"]` | ? |
| `json.loads(sse({"t": "é"})[6:-2])` | ? |

<details><summary>Answers</summary>

- `{"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}`.
- `None`.
- `{"t": "é"}`: slicing off `data: ` (6 bytes) and `\n\n` (2) leaves the JSON.
</details>

#### Questions

1. Why can't a streamed response carry `usage` in every chunk?
   <details><summary>Answer</summary>`completion_tokens` is only known at the end. (OpenAI can send one extra usage chunk before `[DONE]` if asked; we don't.)</details>
2. What would a client see if `sse` ended events with a single `\n`?
   <details><summary>Answer</summary>No event boundary: an SSE parser keeps adding `data:` lines to the same event until a blank line. `test_sse` also checks that the bytes end with `\n\n`.</details>

#### Further reading

- [MDN: Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events): the "Event stream format" section, with data-only examples. ~5 min.
- [HTML spec: Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html): 9.2.6 "Interpreting an event stream", the exact blank-line rule. ~10 min.

---

## Step 3: never send half a character
### `TextStream`

> **The big idea:** a token is bytes, not characters, so we hold back the start of a character until its last byte arrives.

**Before you start:** UTF-8, lead / continuation byte and replacement character (see the [glossary](#glossary)).

#### The problem

UTF-8 uses 1 to 4 bytes per character, and the first byte says how many:

```
byte   bits        meaning
0x41   0100 0001   'A': a whole 1-byte character
0xc3   1100 0011   lead: a 2-byte character starts here
0xa9   1010 1001   continuation (starts with 10)
0xe4   1110 0100   lead: 3 bytes
0xf0   1111 0000   lead: 4 bytes
```

GPT-2's tokenizer works on bytes, so it splits characters wherever its merges fall: `"Café 😀"` is `b'C' | b'af' | b'\xc3\xa9' | b' \xf0\x9f\x98' | b'\x80'`, and `" 你好"` is `b' ' | b'\xe4\xbd' | b'\xa0' | b'\xe5\xa5' | b'\xbd'`.

#### The obvious attempt

Decode each token on its own:

```python
# not-solution
class TextStream:
    def push(self, data):
        return data.decode("utf-8", errors="replace")
```

On FakeEngine's `"Café 😀"`, the client receives `['C', 'a', 'f', '�', '�', ' ', '�', '�', '�', '�']`. Each half character becomes its own `�`, and once sent it can't be fixed. `test_holds_half_a_character` fails with `AssertionError: '�' != ''`. Without `errors="replace"` it is worse: `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xf0 in position 0: unexpected end of data`.

#### The fix

Python already has a decoder that remembers an unfinished character between calls:

```python
class TextStream:
    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, data):
        return self.decoder.decode(data)

    def flush(self):
        return self.decoder.decode(b"", final=True)
```

Fed the GPT-2 tokens of `"Café 😀"`, it returns `['C', 'af', 'é', ' ', '😀']`: the 3 emoji bytes are held, and the space before them is released.

1. **`getincrementaldecoder("utf-8")`** returns a decoder *class*; the `(...)` makes one decoder. It keeps state, so each request needs its own `TextStream`, not a shared one.
2. **`decode(data)`** decodes every complete character and keeps any unfinished tail inside. Byte by byte on `"aé😀"` it returns `'a', '', 'é', '', '', '', '😀'`.
3. **`errors="replace"`** turns truly broken bytes into `�` instead of raising. A model can emit invalid byte sequences, and one bad token should not kill the request.
4. **`flush` with `final=True`** says "no more bytes are coming". A held half character can't be completed, so it becomes `�`: after `push(b'\xc3')`, `flush()` returns `'�'`. Without a flush, those bytes would silently vanish (Step 5).

<details><summary>Going deeper: the same thing by hand</summary>

Read the lead byte, and only decode up to the last character whose bytes have all arrived:

```python
# not-solution
def char_length(lead):
    if lead < 0x80: return 1           # 0xxxxxxx
    if lead >> 5 == 0b110: return 2    # 110xxxxx
    if lead >> 4 == 0b1110: return 3   # 1110xxxx
    if lead >> 3 == 0b11110: return 4  # 11110xxx
    return 1                           # stray continuation byte: decode() replaces it

class TextStreamByHand:
    def __init__(self):
        self.pending = b""

    def push(self, data):
        buf = self.pending + data
        i = 0
        while i < len(buf) and i + char_length(buf[i]) <= len(buf):
            i += char_length(buf[i])
        self.pending = buf[i:]
        return buf[:i].decode("utf-8", errors="replace")
```

On the GPT-2 tokens above plus `b'!'` it returns `['C', 'af', 'é', ' ', '😀', '!']`, the same as the codec.
</details>

> **Remember:** decode the stream, not each token: a stateful decoder holds an unfinished character until its last byte arrives. At the end, flush it so a cut-off character shows as `�` rather than disappearing.

#### Trace it

Push these GPT-2 tokens of `" 你好"` into one `TextStream`.

| push | returns |
|---|---|
| `b' '` | `' '` |
| `b'\xe4\xbd'` | ? |
| `b'\xa0'` | ? |
| `b'\xe5\xa5'` | ? |
| `b'\xbd'` | ? |

<details><summary>Answers</summary>

`''` (lead `e4` says 3 bytes, only 2 here), `'你'`, `''`, `'好'`.
</details>

#### Questions

1. How many bytes is `😀`, and how many tokens does FakeEngine spend on it?
   <details><summary>Answer</summary>4 bytes (`f0 9f 98 80`), so 4 tokens, one per byte.</details>
2. Why not keep one `TextStream` on the server and reuse it for every request?
   <details><summary>Answer</summary>It holds state. A request that ends mid-character (without a flush) would leave bytes that get glued to the next request's text.</details>

#### Further reading

- [UTF-8 (Wikipedia)](https://en.wikipedia.org/wiki/UTF-8): the "Description" table of byte layouts for 1 to 4 bytes. ~8 min.
- [Python Unicode HOWTO](https://docs.python.org/3/howto/unicode.html): bytes vs `str`, encodings, and `errors="replace"` producing U+FFFD. ~7 min for those sections.
- [Python `codecs`: incremental decoders](https://docs.python.org/3/library/codecs.html#codecs.getincrementaldecoder): what `final=True` promises. ~3 min.

---

## Step 4: hold back what might become a stop string
### `StopBuffer`

> **The big idea:** we can't un-send text, so any tail that could still grow into a stop string waits until we know.

**Before you start:** stop string (see the [glossary](#glossary)).

#### The problem

With `stop: ["\n\n"]`, GPT-2 produces `"one"`, `"\n"`, `"\n"`, `"two"` as four tokens. When the first `"\n"` arrives, it might be half a stop, or just a newline. The rule (OpenAI's) is that the stop string and everything after it never reach the client, so we can't send that `"\n"` yet.

#### The obvious attempt

Look for the stop string in each new piece of text:

```python
# not-solution
class StopBuffer:
    def __init__(self, stops):
        self.stops = list(stops)

    def push(self, text):
        hits = [text.find(s) for s in self.stops if s in text]
        if hits:
            return text[:min(hits)], True
        return text, False
```

No single token contains `"\n\n"`, so it never fires: the reply comes back `'one\n\ntwo'` and `test_stop_string_across_tokens` fails with `AssertionError: 'one\n\ntwo' != 'one'`. On the docstring example, `push("abcE")` sends the `E` that will turn out to start `END`: `('abcE', False) != ('abc', False)`.

#### The fix

Keep a small `held` string. Search `held + text`. If there is no stop, release everything except the longest tail that is the **start** of some stop string.

```
stops = ["END"]            held + text   found?   tail that starts "END"   send    held
push("abcE")               "abcE"        no       "E"                       "abc"   "E"
push("N")                  "EN"          no       "EN"                      ""      "EN"
push("D!")                 "END!"        at 0     -                         ""      stop
```

```python
class StopBuffer:
    def __init__(self, stops):
        self.stops = list(stops)
        self.longest = max((len(s) for s in self.stops), default=0)
        self.held = ""

    def push(self, text):
        buf = self.held + text
        hits = [i for i in (buf.find(s) for s in self.stops) if i != -1]
        if hits:
            self.held = ""
            return buf[:min(hits)], True
        keep = 0
        for n in range(min(len(buf), self.longest - 1), 0, -1):
            if any(s.startswith(buf[-n:]) for s in self.stops):
                keep = n
                break
        self.held = buf[len(buf) - keep:]
        return buf[:len(buf) - keep], False

    def flush(self):
        out, self.held = self.held, ""
        return out
```

1. **`buf = self.held + text`.** We search the held text and the new text together, so a stop split across pushes is found. Slice `buf`, not `text`, when cutting: with `"E"` held, `push("xEND")` must send `"Ex"`. Slicing `text[:2]` would send `"xE"`, the wrong characters.
2. **`min(hits)`: the earliest stop wins.** With stops `["b", "a"]`, `push("xxabc")` returns `("xx", True)`: `"a"` comes first in the text, even though `"b"` comes first in the list.
3. **The tail loop** tries the longest tail first, from `longest - 1` characters down to 1. A full-length tail would already have been a hit. It stops at the first tail that starts some stop string.
4. **False alarms are released.** With `"EN"` held, `push("x")` gives `"ENx"`: no tail of it starts `"END"`, so all of it goes out.
5. **`flush`** releases what's held when the reply ends without a stop: after `push("xE")`, `flush()` returns `"E"`. With no stops at all, `longest` is 0, the loop doesn't run, and text passes straight through.

> **Remember:** search `held + text`, cut at the earliest stop and drop the rest, and otherwise hold back only the longest tail that could still become a stop. Flush the held tail when the reply ends.

#### Trace it

`StopBuffer(["END", "STOP"])`:

| push | returns | held |
|---|---|---|
| `"aS"` | `("a", False)` | `"S"` |
| `"TE"` | ? | ? |
| `"N"` | ? | ? |
| `"!"` | ? | ? |

<details><summary>Answers</summary>

`"STE"`: no tail starts a stop except `"E"`, so `("ST", False)`, held `"E"`. Then `"EN"`: `("", False)`, held `"EN"`. Then `"EN!"`: `("EN!", False)`, held `""`.
</details>

#### Questions

1. With stops `["\n\n"]`, push `"one"`, then `"\n"`, then `"x"`. What comes out each time?
   <details><summary>Answer</summary>`"one"`, then `""` (holding `"\n"`), then `"\nx"` (false alarm released).</details>
2. Holding text delays it. What's the longest delay a stop list can cause?
   <details><summary>Answer</summary>`longest - 1` characters: a full-length match is a stop, so at most one character fewer is ever held.</details>
3. Why not just generate the whole reply, then cut at the stop string?
   <details><summary>Answer</summary>That works without streaming. With streaming, text is sent as it's made, and we also want generation to end as soon as the stop appears instead of running on to `max_tokens`.</details>

#### Further reading

- [OpenAI API: Create completion](https://developers.openai.com/api/reference/resources/completions): the `stop` field, "The returned text will not contain the stop sequence". ~2 min for that field.

---

## Step 5: tokens in, text pieces out
### `run_completion`

> **The big idea:** one generator chains engine → `TextStream` → `StopBuffer`, and its last piece always says why the reply ended.

**Before you start:** Steps 3 and 4, eot, finish_reason and generator (see the [glossary](#glossary)).

#### The problem

Both endpoints need the same thing: pieces of safe text, the reason the reply ended, and how many tokens were generated. There are three ways to end: the eot token, a stop string, or running out of `max_tokens` (the engine simply stops yielding).

#### The obvious attempt

Treat every token the same, and stop when the loop ends:

```python
# not-solution
def run_completion(engine, req, prompt_ids):
    text_stream, stop_buffer = TextStream(), StopBuffer(req.stop)
    n = 0
    for token in engine.generate(prompt_ids, req):
        n += 1
        safe, stopped = stop_buffer.push(text_stream.push(engine.token_bytes(token)))
        if stopped:
            yield safe, "stop", n
            return
        if safe:
            yield safe, None, n
    yield "", "length", n
```

FakeEngine's eot is 256, and `engine.token_bytes(256)` is `bytes([256])`: `ValueError: bytes must be in range(0, 256)`. The eot token is a signal, not text. And the final line forgets what the two buffers still hold: `FakeEngine("aé")` with `max_tokens=2` ends holding the first byte of `é`, so the reply is `"a"`, not the `"a�"` the test wants.

#### The fix

```python
def _drain(text_stream, stop_buffer):
    safe, stopped = stop_buffer.push(text_stream.flush())
    return safe if stopped else safe + stop_buffer.flush()


def run_completion(engine, req, prompt_ids):
    text_stream, stop_buffer = TextStream(), StopBuffer(req.stop)
    n = 0
    for token in engine.generate(prompt_ids, req):
        n += 1
        if token == engine.eot_id:
            yield _drain(text_stream, stop_buffer), "stop", n
            return
        text = text_stream.push(engine.token_bytes(token))
        safe, stopped = stop_buffer.push(text)
        if stopped:
            yield safe, "stop", n
            return
        if safe:
            yield safe, None, n
    yield _drain(text_stream, stop_buffer), "length", n
```

1. **`n += 1` before the eot check.** The eot token was generated, so it counts: `FakeEngine("abc")` reports 4 (3 bytes + eot), which is what `usage.completion_tokens` shows.
2. **The eot check comes before `token_bytes`.** It ends the reply with `"stop"` and is never decoded.
3. **`_drain` empties both buffers in order.** The decoder's leftover goes through the stop buffer (it might complete a stop), then the stop buffer releases its held tail. `FakeEngine("xE")` with `stop=["END"]` ends with `('E', 'stop', 3)`: without draining, the `E` would be lost.
4. **`if safe:`** skips empty pieces in the middle (a held half character). The final `yield` is always sent, even if its text is `""`, because the client needs the reason.
5. **`yield` makes this lazy.** The engine only makes the next token when the caller asks for the next piece. Step 7 relies on that: stop asking and the model stops.

On `FakeEngine("aé😀")`:

```
max_tokens=4:    ('a', None, 1)  ('é', None, 3)  ('�', 'length', 4)
max_tokens=100:  ('a', None, 1)  ('é', None, 3)  ('😀', None, 7)  ('', 'stop', 8)
```

> **Remember:** the eot token is counted but never decoded. Every way of ending drains the decoder, then the stop buffer, and the last piece always carries a finish_reason.

#### Trace it

`FakeEngine("Hi END")`, `stop=["END"]`, `max_tokens=100`. List the pieces.

<details><summary>Answer</summary>

`('H', None, 1)`, `('i', None, 2)`, `(' ', None, 3)`, `('', 'stop', 6)`. `E` and `EN` are held, `END` arrives on token 6, and nothing before it is left to send.
</details>

#### Questions

1. `FakeEngine("Hi")` with `stop=["Hi"]`: what is yielded?
   <details><summary>Answer</summary>One piece, `('', 'stop', 2)`. `H` is held, then `Hi` is a stop at position 0.</details>
2. Why does `max_tokens=5` on the full reply give `finish_reason` `"length"` even though the model wasn't finished?
   <details><summary>Answer</summary>The engine stopped yielding after 5 tokens, the loop ended without eot or stop, so we reached the last line: that is exactly what `"length"` means.</details>

#### Further reading

- [Python Functional HOWTO: Generators](https://docs.python.org/3/howto/functional.html#generators): how `yield` suspends a function until the next value is asked for. ~5 min.

---

## Step 6: plain HTTP responses
### `send_json` / `do_GET` / `do_POST`

> **The big idea:** an HTTP response is bytes we write ourselves, and every request, good or bad, must get exactly one complete response.

**Before you start:** HTTP request / response, header, Content-Length, thread / lock (see the [glossary](#glossary)).

#### The problem

`http.server` parses the request for us: `self.path`, `self.headers`, and `self.rfile` (the body, unread). We write the response to `self.wfile`: a status line, headers, a blank line, the body. The `/health` reply on the wire:

```
HTTP/1.0 200 OK                     <- send_response(200) (adds Server and Date)
Content-Type: application/json      <- send_header
Content-Length: 16                  <- send_header
                                    <- end_headers(): the blank line
{"status": "ok"}                    <- wfile.write(body)
```

#### The obvious attempt

Read the body with `self.rfile.read()`, "read everything". The client keeps the connection open, waiting for our answer, so "everything" never ends. The request hangs until the client gives up: `TimeoutError: timed out` after the 2 s we allowed it.

Second trap: let `BadRequest` escape `do_POST`. The handler thread dies without writing anything, and the client gets `RemoteDisconnected: Remote end closed connection without response` instead of a 400 it can read.

#### The fix

```python
# inside class Handler
def send_json(self, status, obj):
    body = json.dumps(obj).encode("utf-8")
    self.send_response(status)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

def do_GET(self):
    if self.path == "/health":
        self.send_json(200, {"status": "ok"})
    elif self.path == "/v1/models":
        self.send_json(200, {"object": "list",
                             "data": [{"id": self.server.engine.name, "object": "model"}]})
    else:
        self.send_json(404, error_body(f"no route for GET {self.path}", "not_found_error"))

def do_POST(self):
    if self.path != "/v1/completions":
        self.send_json(404, error_body(f"no route for POST {self.path}", "not_found_error"))
        return
    length = int(self.headers.get("Content-Length", 0))
    try:
        req = parse_request(self.rfile.read(length))
    except BadRequest as e:
        self.send_json(400, error_body(str(e)))
        return

    engine = self.server.engine
    ids = engine.encode(req.prompt)
    cid, created = "cmpl-" + uuid.uuid4().hex, int(time.time())
    with self.server.lock:
        if req.stream:
            self._stream(req, ids, cid, created)
            return
        pieces = list(run_completion(engine, req, ids))
    text = "".join(p for p, _, _ in pieces)
    _, finish_reason, n_tokens = pieces[-1]
    self.send_json(200, completion_body(cid, created, engine.name, text,
                                        finish_reason, len(ids), n_tokens))
```

1. **`Content-Length` both ways.** We read exactly that many request bytes, and we send it in every reply, so the client knows where our body ends. It must count **bytes** (`len(body)` after `.encode`), not characters.
2. **`return` after each error.** Without it the code goes on and writes a second response onto the same connection.
3. **`BadRequest` → 400 with `error_body`.** `{"oops` gets `{"error": {"message": "body is not valid JSON: ...", "type": "invalid_request_error"}}`, and `temperature: 9` gets a message that names `temperature`.
4. **`with self.server.lock:`** makes the model serve one request at a time. `ThreadingHTTPServer` runs each connection in its own thread, so without the lock four 10-token requests on the slow FakeEngine (10 ms per token) all finish in **0.123 s**, generating in parallel. With it they take **0.485 s**, finishing at 0.12, 0.24, 0.36 and 0.48 s. `test_concurrent_requests_all_succeed` checks for at least 0.35 s. On a real CPU model, parallel threads just share the same cores, and nobody gets faster (Sprint 7 fixes this with batching).
5. **`usage`** comes from the prompt ids and the last piece's count: prompt `"Hi"` is 2 FakeEngine tokens, and the full reply is 27 bytes + eot = 28.

> **Remember:** read exactly `Content-Length` bytes, write status, headers, blank line, body, and send exactly one response per request, a 400 for bad input. The lock keeps the model to one request at a time.

#### Trace it

FakeEngine, prompt `"Hi"`:

| request | status | `text` | `finish_reason` | `completion_tokens` |
|---|---|---|---|---|
| `max_tokens: 5` | 200 | `"Hello"` | `length` | 5 |
| `max_tokens: 100, stop: ["😀"]` | ? | ? | ? | ? |
| `max_tokens: 14` | ? | ? | ? | ? |
| `temperature: 9` | ? | | | |

<details><summary>Answers</summary>

- `stop: ["😀"]`: 200, `"Hello! Café "`, `stop`, 17 (the emoji's 4 bytes arrive on tokens 14–17).
- `max_tokens: 14`: 200, `"Hello! Café �"` (token 14 is the emoji's first byte, flushed as `�`), `length`, 14.
- `temperature: 9`: 400, `temperature must be a number in [0, 2]`.
</details>

#### Questions

1. Why `len(body)` after `.encode("utf-8")` and not `len(json.dumps(obj))`?
   <details><summary>Answer</summary>Content-Length counts bytes. A string with `é` has fewer characters than bytes, unless `json.dumps` escaped it. Measuring the bytes we actually write is always right.</details>
2. The lock makes the second client wait. Why is that still correct?
   <details><summary>Answer</summary>Every request still gets the right answer; it just waits its turn. Running both at once on the same CPU would not finish either sooner.</details>

#### Further reading

- [MDN: HTTP messages](https://developer.mozilla.org/en-US/docs/Web/HTTP/Messages): the start line, headers, empty line and body, with request and response examples. ~10 min.
- [Python `http.server`](https://docs.python.org/3/library/http.server.html): `rfile`, `wfile`, `send_response`, `end_headers`, and the production warning. ~10 min.
- [Python `threading`: Lock objects](https://docs.python.org/3/library/threading.html#lock-objects): `with lock:` as acquire / release. ~3 min.

---

## Step 7: streaming over HTTP
### `_stream`

> **The big idea:** send the headers first, then write and flush one SSE event per piece as soon as it exists.

**Before you start:** Steps 2 and 5, SSE, flush and TTFT (see the [glossary](#glossary)).

#### The problem

Streaming exists for TTFT. With FakeEngine at 10 ms per token, the 28-token reply takes 0.36 s. A reader should see `H` after about 10 ms, not after 0.36 s. But a normal response needs `Content-Length`, which we don't know until the end.

#### The obvious attempt

Generate everything, then send it as events:

```python
# not-solution
def _stream(self, req, ids, cid, created):
    pieces = list(run_completion(self.server.engine, req, ids))
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.end_headers()
    for text, finish_reason, _ in pieces:
        if text or finish_reason:
            self.wfile.write(sse(chunk_body(cid, created, "fake", text, finish_reason)))
    self.wfile.write(sse("[DONE]"))
```

The format is right, and the events are right. Timed from the moment the client sends the request:

```
                  headers arrive   first event   last event
correct _stream   0.009 s          0.021 s       0.358 s
this attempt      0.347 s          0.347 s       0.347 s
```

The client waits for the whole reply: that is not streaming.

#### The fix

```python
# inside class Handler
def _stream(self, req, ids, cid, created):
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Cache-Control", "no-cache")
    self.end_headers()
    model = self.server.engine.name
    try:
        for text, finish_reason, _ in run_completion(self.server.engine, req, ids):
            if text or finish_reason:
                self.wfile.write(sse(chunk_body(cid, created, model, text, finish_reason)))
                self.wfile.flush()
        self.wfile.write(sse("[DONE]"))
        self.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        pass
```

1. **No `Content-Length`.** Under HTTP/1.0, the body ends when we close the connection. `text/event-stream` tells the client to parse events as they come; `no-cache` tells proxies not to hold it.
2. **Iterate the generator, writing as we go.** Each piece goes out as soon as `run_completion` yields it, so the first event leaves after the first token.
3. **`if text or finish_reason`** skips empty middle pieces but keeps the last one. For the full FakeEngine reply that gives 23 text events (one per character), a final `""` event with `"stop"`, then `[DONE]`.
4. **`flush()`** pushes each event out now. Here `Handler.wbufsize` is 0 (unbuffered), so it changes nothing measurable, but with any buffered writer the first event would sit in the buffer. It costs nothing to say what we mean.
5. **A client that leaves** makes the next write raise `BrokenPipeError` or `ConnectionResetError`. We return quietly, and because `run_completion` is a generator, the model stops too. A client that hung up after 3 events of a 200-token request: the engine had made **5** tokens.

One streamed reply (`max_tokens: 14`), shortened:

```
HTTP/1.0 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache

data: {"id": "cmpl-...", ..., "choices": [{"text": "H", ..., "finish_reason": null}]}

data: {"id": "cmpl-...", ..., "choices": [{"text": "e", ..., "finish_reason": null}]}

   ... 10 more ...
data: {"id": "cmpl-...", ..., "choices": [{"text": "\ufffd", ..., "finish_reason": "length"}]}

data: [DONE]
```

> **Remember:** headers first, no Content-Length, then one flushed `data:` event per piece and `[DONE]`. Writing inside the generator loop is what gives a low TTFT and lets a disconnect stop the model.

#### Trace it

FakeEngine, full reply. Count the `data:` lines.

| request | text events | final event | `[DONE]` | total `data:` lines |
|---|---|---|---|---|
| `max_tokens: 100` | 23 | `""`, stop | 1 | 25 |
| `max_tokens: 14` | ? | ? | ? | ? |
| `max_tokens: 9, stop: ["!"]` | ? | ? | ? | ? |

<details><summary>Answers</summary>

- `max_tokens: 14`: 12 text events (`H` … `é`, space), final `"�"` with `length`, `[DONE]`: 14 lines.
- `max_tokens: 9, stop: ["!"]`: 5 text events (`H e l l o`), final `""` with `stop` (token 6 is `!`), `[DONE]`: 7 lines. The joined text `"Hello"` equals the non-streaming reply, which `test_stream_equals_non_stream` checks.
</details>

#### Questions

1. Why can't we send `Content-Length` for a stream?
   <details><summary>Answer</summary>It must be sent before the body, and the body's size depends on text that hasn't been generated yet.</details>
2. The client disconnects. Why does catching `BrokenPipeError` also stop the model?
   <details><summary>Answer</summary>We leave the `for` loop, so nobody asks `run_completion` for another piece. Its generator, and the engine's generator inside it, never resume, so no more tokens are computed.</details>
3. Where does the lock sit for a streaming request?
   <details><summary>Answer</summary>Around the whole `_stream` call in `do_POST`: the lock is held until the last event is written, so a long stream blocks everyone else.</details>

#### Further reading

- [MDN: Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events): the server-side example ending each event with `\n\n` and flushing. ~5 min.
- [vLLM: OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/): a production server speaking this same API, including extras like `top_k`. ~10 min.

---

## Step 8: the real GPT-2 test

> **The big idea:** nothing in Steps 1–7 knew about FakeEngine, so swapping in GPT-2 needs no new code.

`GPT2Engine` (scaffold) wires Sprint 4's tokenizer and model and Sprint 5's `generate` into the same five-part interface: `name`, `eot_id`, `encode`, `token_bytes`, `generate`.

| request | result |
|---|---|
| `{"prompt": "Albert Einstein was a", "max_tokens": 4, "temperature": 0}` | `" great scientist, but"` |
| `model` | `"gpt2"` |
| `usage` | 4 prompt + 4 completion = 8 |

**What it tells you:** the prompt is 4 real tokens (`Albert`, ` Einstein`, ` was`, ` a`), greedy decoding is repeatable, and the byte-level pipeline gives clean text with a real tokenizer. GPT-2 does split characters the way Step 3 assumed: `😀` arrives as `b' \xf0\x9f\x98'` then `b'\x80'`.

> **Remember:** the server only depends on the engine's five-part interface. FakeEngine tests the hard cases quickly, and GPT-2 proves the same code works on a real model.

#### Questions

1. Why is `temperature: 0` used in this test?
   <details><summary>Answer</summary>It means greedy decoding: always the most likely token. The output is the same every run, so the test can compare exact text.</details>
2. Why does FakeEngine use one byte per token when GPT-2 usually doesn't?
   <details><summary>Answer</summary>It is the worst case: every multi-byte character is split, every time, so the Step 3 and Step 4 bugs can't hide.</details>

---

## Running the benchmarks

`benchmarks/load_test.py` fires N streaming requests at once and reports TTFT, total latency and throughput. **A training run was using this machine**, so we did not run it on GPT-2. The GPT-2 numbers below are the README's recorded results ("Reference solution, dev Mac", 24 tokens per request):

| Clients | TTFT p50 | TTFT max | Latency max | Throughput |
|---|---|---|---|---|
| 1 | 0.02 s | 0.02 s | 0.45 s | 55 tokens/sec |
| 4 | 0.71 s | 1.44 s | 1.80 s | 55 tokens/sec |

The same test against the **fake** engine (20 ms per token, a sleep, so it barely uses the CPU), on an ephemeral port, this Mac, 2026-12-08, measured while another job was running:

```bash
python3 serve.py --fake --port 18765 &
python3 benchmarks/load_test.py --base http://127.0.0.1:18765 --clients 1 2 4 8 --max-tokens 24
```

```
clients  TTFT p50  TTFT max  latency p50  latency max  tokens/sec
      1     0.03s     0.03s        0.60s        0.60s        34.7
      2     0.31s     0.59s        0.86s        1.15s        36.5
      4     0.87s     1.74s        1.42s        2.28s        36.8
      8     2.04s     4.08s        2.61s        4.64s        36.2
```

- **TTFT p50 / max:** time until each client's first event, the median and the worst.
- **latency p50 / max:** time until each client's stream ended.
- **tokens/sec:** events received by all clients, divided by wall time.

**Fixed vs machine-dependent:** the *shape* is fixed by the lock: throughput stays flat, and TTFT max grows about linearly with the queue (the last of 8 clients waits for 7 full replies). The seconds depend on the engine and machine, so compare ratios.

**The counter undercounts.** It counts `data: {` events, not tokens. A character split over several tokens is one event, and the final empty event counts too: 24 fake tokens make 21 events, so 34.7 "tokens/sec" is really about 40.

**What this tells you:** the lock turns more clients into longer queues, not more work done. Every request reads all of GPT-2's weights once per token by itself. Sprint 7's batching makes them share that read.

#### Questions

1. With 8 clients, why is TTFT max (4.08 s) about 7 times one reply's latency (0.60 s)?
   <details><summary>Answer</summary>The last client in the queue waits for the 7 requests ahead of it to finish completely, since each holds the lock for its whole stream.</details>
2. Why does fake throughput stay near 36 tokens/sec even though the engine only sleeps?
   <details><summary>Answer</summary>The lock, not the CPU, is the limit: only one request sleeps-and-yields at a time. That is the same one-at-a-time cost GPT-2 pays.</details>

#### Further reading

- [Anyscale: continuous batching for LLM inference](https://www.anyscale.com/blog/continuous-batching-llm-inference): why inference is memory-bound and how batching shares one weight read across requests. ~15 min.

---

## Reference tables

### `parse_request`
| step | purpose | without it |
|---|---|---|
| `except ValueError` | bad JSON or bad UTF-8 → 400 | `JSONDecodeError` escapes, client gets `RemoteDisconnected` |
| `isinstance(d, dict)` | `[1, 2]` is JSON but not an object | `AttributeError` on `.get` |
| `d.get(name, default)` | defaults, ignore unknown fields | `TypeError: ... unexpected keyword argument 'user'` |
| `_is_int` / `_is_number` | reject `true`, accept JSON `1` as a number | `max_tokens: true` asks for 1 token |

### `sse` / bodies
| step | purpose | without it |
|---|---|---|
| `json.dumps` | real JSON | `str(dict)` → client `JSONDecodeError` |
| `b"\n\n"` | ends one event | events never delivered |

### `TextStream`
| step | purpose | without it |
|---|---|---|
| incremental decoder | holds an unfinished character | `'�'` per partial byte |
| `errors="replace"` | bad bytes don't crash | `UnicodeDecodeError` |
| `flush(final=True)` | cut-off character shows as `�` | bytes silently lost |

### `StopBuffer`
| step | purpose | without it |
|---|---|---|
| search `held + text` | find stops split across tokens | `'one\n\ntwo'` sent |
| hold longest stop-prefix tail | never send part of a stop | `('abcE', False)` |
| slice `buf`, not `text` | correct text before a stop | `"xE"` sent instead of `"Ex"` |
| `min(hits)` | earliest stop wins | text after a stop leaks |

### `run_completion`
| step | purpose | without it |
|---|---|---|
| eot check before decoding | eot is a signal | `ValueError: bytes must be in range(0, 256)` |
| `_drain` at every end | release held bytes and text | `"a"` instead of `"a�"` |
| final piece always yielded | client learns why | no `finish_reason` |

### `do_POST` / `_stream`
| step | purpose | without it |
|---|---|---|
| `rfile.read(length)` | read only the body | request hangs: `TimeoutError` |
| `except BadRequest` → 400 | readable error | `RemoteDisconnected` |
| `return` after errors | one response per request | a second response is written |
| `with lock` | one generation at a time | 4 requests in 0.123 s; test wants ≥ 0.35 s |
| write inside the loop | low TTFT | first event at 0.347 s instead of 0.021 s |
| catch `BrokenPipeError` | client leaving is normal | traceback per disconnect |

---

## Notes on the scaffold (for the maintainer)

- **`test_first_token_arrives_before_the_last` can't catch a buffered stream.** It starts its clock after `urlopen` returns, which is after the headers. The "generate everything, then send" `_stream` sends headers at 0.347 s and every event right after, so `first` (0.000015 s) is still under `total / 2` (0.00009 s). All 14 server tests pass with it. Starting `t0` before `urlopen` would catch it (0.347 s vs 0.021 s).
- **`test_concurrent_requests_all_succeed`** expects ≥ 0.35 s; locked 0.485 s, unlocked 0.123 s.
- **README vs Makefile:** the README's results say "24 tokens per request", but `make load` uses `load_test.py`'s default `--max-tokens 32`.
- **`load_test.py` reports events/sec as "tokens/sec".** On the fake engine, 24 tokens give 21 events (12.5% low). On GPT-2 the gap is smaller but the final empty event still counts.
- **`src/` differs from this guide in a few places** (not touched, all tests still pass):
  - `StopBuffer.push` returns `text[:i]` instead of `buf[:i]` on a hit: with `"E"` held, `push("xEND")` returns `('xE', True)`; it should be `('Ex', True)`. No test holds text before a mid-text stop.
  - `parse_request` rejects `top_p: 1` (int), and accepts `top_k: "x"`, `temperature: true`, `seed: true` and `temperature: NaN`. No test covers these.
  - `do_POST` has no `return` after the 404, so it goes on to parse and writes a second response; `test_wrong_path_is_404` only reads the first.
  - The id is `"cmpl-" + str(uuid4())` (with dashes); the docstring says hex. Tests only check the prefix.
- **Empty prompt:** the docstring only asks to reject non-strings, but `GPT2Engine.generate([])` fails with `IndexError: arrays used as indices must be of integer (or boolean) type`, so this guide rejects `""` too.
