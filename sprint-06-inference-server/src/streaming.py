"""Turning a stream of tokens into a stream of text. Two problems the
non-streaming version never had:

1. **Half characters.** A token is bytes, and one UTF-8 character can be
   split across two tokens ('é' is 2 bytes, '😀' is 4). Decoding each
   token on its own prints '�' garbage. TextStream holds back an
   incomplete character until its last byte arrives.

2. **Stop strings that span tokens.** With stop=["\\n\\n"], the model may
   produce "\\n" in one token and "\\n" in the next. By the time you know
   it's a stop, you've already sent the first "\\n" to the client. So
   StopBuffer holds back any tail of the text that could still turn into
   a stop string, and only releases it once it can't.

Then run_completion ties it together: tokens in, (text, finish_reason)
pieces out. Both the streaming and non-streaming endpoints use it.

Order of work: TextStream, StopBuffer, run_completion (tests/test_streaming.py)
"""

import codecs
import sys
from typing import Iterable, Iterator, List, Optional, Tuple

from .protocol import CompletionRequest


class TextStream:
    def __init__(self) -> None:
        """Hint: codecs.getincrementaldecoder("utf-8")(errors="replace")
        does exactly the holding back. Read its docs, then decide whether
        to use it or write the byte logic yourself (the leading byte tells
        you how many bytes the character has)."""
        self.cdc = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, data: bytes) -> str:  # one token's bytes -> the text now complete
        """Add a token's bytes; return the text that is now complete
        (possibly "")."""
        out = self.cdc.decode(data)
        return out

    def flush(self) -> str:
        """End of stream: return whatever is left (an incomplete character
        becomes '�')."""
        return self.cdc.decode(b"", final=True)


class StopBuffer:
    def __init__(self, stops: Iterable[str]) -> None:  # e.g. ["\n\n", "END"]
        self.stops = list(stops)
        self.held = ""
        self.stopped = False

    def push(self, text: str) -> Tuple[str, bool]:  # -> (safe_text, stopped)
        """Add text; return (safe_text, stopped).

        - If held + text contains a stop string: return everything before
          the EARLIEST stop occurrence, and stopped=True. The stop string
          itself is never returned (OpenAI's behaviour).
        - Otherwise: return everything except the longest tail that is a
          prefix of some stop string (keep that tail in self.held), and
          stopped=False.

        With stops=["END"]: push("abcE") -> ("abc", False), holding "E";
        push("N") -> ("", False), holding "EN"; push("D!") -> ("", True)."""
        if not self.stops:
            return (text, self.stopped)

        lowest_index = sys.maxsize
        buf = self.held + text
        for stop in self.stops:
            index = buf.find(stop)
            if index != -1 and index < lowest_index:
                lowest_index = index

        if lowest_index < sys.maxsize:
            self.stopped = True
            return (text[:lowest_index], self.stopped)

        self.held = ""
        for n in range(min(max(len(s) for s in self.stops) - 1, len(buf)), 0, -1):
            if any(s.startswith(buf[-n:]) for s in self.stops):
                self.held = buf[-n:]
                break

        return (buf[: len(buf) - len(self.held)], self.stopped)

    def flush(self) -> str:
        """End of stream without a stop: release what's held."""
        out, self.held = self.held, ""
        return out


def run_completion(
    engine: "FakeEngine | GPT2Engine",  # src/engine.py: encode, token_bytes, generate, eot_id
    req: CompletionRequest,
    prompt_ids: List[int],  # engine.encode(req.prompt)
) -> Iterator[Tuple[str, Optional[str], int]]:  # (text, finish_reason, n_tokens) pieces
    """Yield (text, finish_reason, n_tokens) pieces for one request.

    For each token from engine.generate(prompt_ids, req):
      - count it (n_tokens is the running total of tokens generated)
      - if it's engine.eot_id: stop, finish_reason "stop" (don't decode it)
      - otherwise push its bytes (engine.token_bytes) through a TextStream,
        then the text through a StopBuffer(req.stop); yield non-empty text
        with finish_reason None; if the StopBuffer says stopped, yield the
        final piece with finish_reason "stop" and end.
    If the tokens run out (max_tokens reached) without a stop: flush the
    TextStream and then the StopBuffer, and yield the remainder with
    finish_reason "length".

    The LAST thing yielded always has a finish_reason, even if its text is
    "" (the client needs to know why it ended)."""
    n_token = 0
    ts = TextStream()
    sb = StopBuffer(req.stop)
    for token in engine.generate(prompt_ids, req):
        n_token += 1
        if token == engine.eot_id:
            yield (sb.push(ts.flush())[0] + sb.flush(), "stop", n_token)
            return

        data = engine.token_bytes(token)
        text = ts.push(data)
        buffer, stopped = sb.push(text)

        if stopped:
            yield (buffer, "stop", n_token)
            return
        elif buffer:
            yield (buffer, None, n_token)

    yield (sb.push(ts.flush())[0] + sb.flush(), "length", n_token)
