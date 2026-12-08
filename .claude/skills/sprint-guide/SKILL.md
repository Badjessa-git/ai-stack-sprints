---
name: sprint-guide
description: Write or revise a sprint's GUIDE.md in ai-stack-sprints as first-principles teaching material for a beginner, with verified code, real numbers and checked links. Use for any task that creates, rewrites, reviews or extends a GUIDE.md in this repo, and for subagents given one sprint's guide.
---

# Sprint guide standard

Every `sprint-*/GUIDE.md` in this repo follows this standard. The pilots are `sprint-09-quantization/GUIDE.md` (the closest to target, read it first) `sprint-10-vector-search/GUIDE.md` (trimmed to budget) and `sprint-06-inference-server/GUIDE.md` (8 code-heavy steps).

## The reader
- Someone with no experience in the topic who knows basic Python.
- New to NumPy idioms: axis, keepdims, reshape vs transpose, broadcasting, dtypes, views. Weak on bit manipulation.
- The repo owner writes dev.to posts about learning each sprint. Their complaint about the old guides was "it doesn't tell me anything". They want to understand **why each step or change matters**.
- Systems sprints (server, LSM, retrieval): the reader's gaps are bytes vs str, `struct` formats, file offsets, buffering vs `fsync`, atomic rename, hashing, generators. Hex dumps and byte layouts are the pictures here.
- PyTorch sprints: the same reader is new to `view` vs `reshape` (contiguity), `nn.Linear`'s `(out, in)` weight layout, and gradients accumulating across `.backward()` calls. Teach these where they bite.
- Showing the real solution code is wanted. Explaining it is the point.

## Voice: first principles
- Start from the problem. Try the obvious approach, show it break **on real values** (run it), then fix it.
- Use "we". Plain words. No jokes. No analogy unless it clearly helps.
- **Prioritise.** Each step has 3–5 ideas that matter. Say those clearly. Trivia goes in a folded "Going deeper" block, or gets cut: dtype minutiae, platform quirks, memory layout, rounding modes.
- Define a term inline only if it's used once. Otherwise put it in the glossary and link "Before you start" to it.

## Layout
1. **Title + a 2–3 sentence intro:** what the sprint builds, and why anyone cares.
2. **Contents.**
3. **Glossary:** a table of term → one-line plain meaning (+ a tiny example). Only terms the guide actually uses.
4. **The big picture,** at most one screen:
   - the problem the sprint solves, with real stakes in numbers;
   - one ASCII picture;
   - the order of work: step → functions → tests.
5. **One section per step,** in test order (template below), unless a step's tests need later steps; then pick an order where each step can be checked when it's done, and say why.
6. **Running the benchmarks** (template below).
7. **Reference tables:** one per function, "step → purpose → what breaks without it". Keep each to the essential lines.
8. **Notes on the scaffold (for the maintainer):**
   - test quirks and thin margins;
   - README mismatches, benchmark counters that undercount, misleading warnings.

   Each note carries its measured number. **Never put these in the lesson body.**

## Step template
```
## Step N: <plain-words title>
### `function_a` / `function_b`

> **The big idea:** one sentence.

**Before you start:** 1–2 lines, linking to the glossary or a prior step.

#### The problem
Why this exists, with real numbers. An ASCII picture when anything is spatial.

#### The obvious attempt
A small, real example and its real wrong output, or the real test failure. 1–2 lines on why.

#### The fix
The real code (passes the tests), then 3–5 numbered notes on the lines that matter:
what each does, and what breaks without it (the real error or wrong value).

<details><summary>Going deeper</summary> optional extras </details>

> **Remember:** 1–3 sentences summarising the notes above. No new facts.

#### Trace it
A small fill-in table, with answers in <details>.

#### Questions
2–3 numbered questions, each followed by its answer in a <details> block.
(This replaces a separate "Check yourself".)

#### Further reading
2–3 links: what you get from each, and about how long it takes.
```

**Short steps:** a step with no new code (real-model tests, an integration run, reading a real training log) uses: big idea, results table, what it tells you, Remember, questions with answers.

**A step that explains lines defined in earlier steps** (e.g. why `+=`): full template, with the fix as a `# not-solution` excerpt so it isn't defined twice. Bugs that only show in training fit well as a loss-curve table in the short step.

**Code to read, not write** (AI-written scaffold the reader should understand, e.g. a v2 rewrite): show `# not-solution` excerpts with run evidence, full template otherwise.

**A step covering 4 or more functions:** split it into sub-steps, or give each function a short "fix + notes" block under one shared problem and obvious attempt.

## Running the benchmarks: template
- The command, and the real output from this machine (labelled with the machine and the date).
- What each column means.
- Which numbers are fixed (sizes, recall, bits/byte) and which depend on the machine (timings: compare ratios).
- Whether the counters include all the work. Say so if not.
- One "what this tells you" line per benchmark.
- On a busy machine, quote the README, session notes or the published post's output, named as the source. Check that they agree; if not, say which is current and note the mismatch.
- Questions with answers.

## Length budget
Measure "visible prose" as the words outside code blocks, tables, diagrams and `<details>`.
- Per step: **500–800 visible words.** Traces, questions and folded answers don't count toward that.
- Whole file: aim for **under about 7,500 words by `wc -w`** for a 4–6-step sprint; add about 1,000 per extra step. Code-heavy steps may run under 500 visible words. A small step (simple code) may sit under 500; don't pad. **If the two budgets clash, the total wins:** steps may drop to about 400 visible words rather than the file growing. If you're over, cut "Going deeper" first, then shorten the reference tables. Never cut the broken attempts or the "why".

## Pictures
- Use ASCII generously: matrices split into blocks, bit layouts, shapes before and after, graphs and layers, timelines, pipelines.
- Keep them small, labelled with real shapes and values, and **built from a real run**.
- Plain ASCII is preferred; box-drawing characters are allowed.

## Correctness (required)
- **Verify the guide's own text, not a separate solution file.** Run the bundled verifier from the repo root:

  ```bash
  .venv/bin/python .claude/skills/sprint-guide/verify_guide.py sprint-NN-name --module src.<module>
  ```

  It runs every test module. For a sprint with several src files, repeat `--module` (e.g. `--module src.kv_cache --module src.sampling`): each function goes to the module that already defines it. If a test needs a download or the network and can't run, say so in the report and verify what can run. The rules for code blocks:
  - A ` ```python ` block with a top-level `def` or `class` is solution code.
  - Start a block with `# inside class Foo` to add methods to `Foo`. Decorators (`@classmethod`, `@staticmethod`) work inside these blocks; this is also the pattern for `nn.Module.forward`.
  - Start a block with `# not-solution` for wrong variants and demos. **Never put a wrong `def` in an unmarked python block**, because the verifier would install it. It prints a WARNING when a name is defined in two blocks: treat that as an error.
  - Tests outside `tests/` (e.g. `part3/test_x.py` importing a top-level module): put that folder on `PYTHONPATH`, pass the module as `--module` and the test with `--tests`.
  - Code that only another script can check (a v1 → v2 rewrite of the same methods, tests that load files by path): start the block with `# not-solution (checked against <script>)` and run that check yourself.
  - If the verifier can't import the sprint (tests load `src` by file path, or `src` collides with another sprint's package), write a scratch harness that installs the guide's code on the tests' own objects, and say so. Solution code in `benchmarks/` (no tests) is checked by swapping it into the script and comparing the run's output with the owner's.
  - All solution blocks share one namespace, so cross-calls use the guide's own code.
- **If the tests can't catch a classic bug** (e.g. they only use all-ones weights), show it failing on the real model or real data instead, and note the test gap in the maintainer notes.
- **Wrong variants must actually fail.** Run each "obvious attempt" (and each "what breaks without it" entry) against the real tests or real inputs, and quote the real message or value.
- **Every number must come from a run:** shapes, bytes, errors, timings, and the numbers in traces, answers and diagrams. New answers are new claims, so run them too.
- **Monkeypatch where names are looked up:** the src module *and* every test module that imported the name. (The verifier does this.)
- **If a test class builds everything in `setUpClass`**, give the early steps a small standalone check in the guide, for example a hand-made input with known output.
- **If the test data is too easy to show a trade-off** (a dial that changes nothing), use the benchmark's data or a hand-made case to show it, and note the test issue in the maintainer notes.
- **Timings:** run them on an otherwise idle machine; re-run them if other experiments overlapped. If a long job (e.g. a training run) is using the machine, don't run heavy benchmarks: quote the sprint README's recorded numbers with their source, or label any timing you take "measured while another job was running". Never start training runs or large downloads. Short real-model forward passes (a few seconds) are fine.
- **Finished sprints (code already written):** the solution is in `src/`. The guide still teaches from first principles; check the guide's code with the verifier, not by copying `src/` blindly.
- **Crash-ordering bugs the tests miss:** show a crash-point table (crash before each step, reopen, count what survived).
- **Wrong variants can hang:** cap simulation loops (e.g. 200,000 steps), and run threaded or server variants in a subprocess with a timeout.
- **Latency numbers (time to first token etc.):** say where the clock starts (before the request, or after the headers arrive).
- **Warnings:** check suspicious platform warnings (e.g. NumPy matmul `RuntimeWarning`) against `np.isfinite` before calling them real or false.
- **Set `PYTHONDONTWRITEBYTECODE=1`** for every run that imports `src`, so no `__pycache__` lands in the sprint.
- **A benchmark that depends on another sprint still in progress:** run it from a scratch harness with a stand-in for the unfinished piece, and say so.
- **Server-dependent steps when the owner's ports are off-limits:** show a tiny fake server (`# not-solution`) on another port, run it in a subprocess with a timeout, and quote the real model's output from the README.
- **Scratch scripts** go in the session scratchpad. Never in the repo, and never in `src/`, not even temporarily.

## Links
- If WebFetch is rate-limited, `curl` + a grep for the cited point counts as checked; say so in the report.
- A pure trim doesn't need to re-fetch links that were checked before; any new link must be fetched.
- Fetch every link, and keep it only if it loads and covers the point. Never invent URLs.
- Prefer official docs (NumPy, Python), Wikipedia, the original papers (arXiv abstract pages), and well-known explainers.
- In the report, list links that were **used**, **checked but not used**, and **rejected** (failed or off-topic), with the reason.

## Boundaries (strict)
- Edit ONLY the target sprint's `GUIDE.md` (create it if missing).
- Never touch `src/`, `tests/`, README, the Makefile, `benchmarks/` or other files. The owner may have uncommitted work in `src/` and may be editing it right now.
- No git commands that change state.
- Report scaffold problems; don't fix them.
- **Bugs in the owner's finished `src/` that the tests miss:** never fix them. Prove each with a tiny run (input → wrong output), list them in the maintainer notes, and put them first in the report.

## Report back
- The section list, with visible words per step and `wc -w` for the whole file.
- The verifier command and its result: tests run, OK or failed.
- Links: used / checked but not used / rejected.
- Scaffold issues found.
- Anything in this standard that didn't fit the sprint (so the skill can be improved).
