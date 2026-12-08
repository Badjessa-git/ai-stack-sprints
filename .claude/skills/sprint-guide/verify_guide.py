#!/usr/bin/env python3
"""Run a sprint's real tests against the solution code printed in its GUIDE.md.

Nothing is written to the repo: the code blocks are exec'd in memory and
installed into the src module (and every test module that imported the
names), then the tests run.

    python3 verify_guide.py <sprint-dir> --module src.quant [--module src.other ...] [--tests tests.test_quant ...]

With several --module flags, each defined name goes to the module that already
has it (else the first --module), and every loaded src/test module that holds
the original object gets the guide's version too.

Which ```python blocks count as solution code:
  - first line "# inside class Foo"   -> methods, installed on src module's Foo
  - first line "# not-solution"       -> skipped (wrong variants, demos)
  - otherwise, a block with a top-level `def` or `class` -> module-level code
  - anything else (snippets, demos)   -> skipped
All module-level blocks share ONE namespace (seeded from the src module), so
a function that calls another solution function sees the guide's version.
"""
import argparse, glob, importlib, os, re, sys, unittest, warnings

ap = argparse.ArgumentParser()
ap.add_argument("sprint")
ap.add_argument("--module", required=True, action="append", help="e.g. src.quant (repeatable)")
ap.add_argument("--tests", nargs="*", help="test modules (default: every tests/test_*.py)")
ap.add_argument("--guide", default="GUIDE.md")
a = ap.parse_args()

sprint = os.path.abspath(os.path.expanduser(a.sprint))
os.chdir(sprint)
sys.dont_write_bytecode = True
sys.path[:0] = [sprint, os.path.join(sprint, "tests")]
warnings.filterwarnings("ignore", category=RuntimeWarning)

guide = open(a.guide, encoding="utf-8").read()
blocks = re.findall(r"```python\n(.*?)```", guide, re.S)

import types
mods = []
for name in a.module:
    try:
        mods.append(importlib.import_module(name))
    except SyntaxError as e:  # the owner is mid-edit: fall back to an empty module
        print(f"note: {name} does not import ({e.msg}, line {e.lineno}); using an empty stand-in")
        m = types.ModuleType(name)
        sys.modules[name] = m
        mods.append(m)
mod = mods[0]

ns = {}
for m in reversed(mods):  # the first --module wins on name clashes
    ns.update({k: v for k, v in vars(m).items() if not k.startswith("__")})
ns.setdefault("np", importlib.import_module("numpy"))
originals = dict(ns)
owner = {}
defined, methods, used = set(), set(), 0
for b in blocks:
    first = b.lstrip().splitlines()[0] if b.strip() else ""
    if first.startswith("# not-solution"):
        continue
    m = re.match(r"#\s*inside class (\w+)", first)
    if m:
        local = {}
        exec(b, ns, local)
        cls = ns[m.group(1)]
        for k, v in local.items():
            if (m.group(1), k) in methods:
                print(f"WARNING: {m.group(1)}.{k} is defined in more than one solution block; the last wins. Mark wrong variants '# not-solution'.")
            methods.add((m.group(1), k))
            setattr(cls, k, v)
        used += 1
    elif re.search(r"^(def|class) \w+", b, re.M):
        exec(b, ns)
        for k in re.findall(r"^(?:def|class) (\w+)", b, re.M):
            if k in defined:
                print(f"WARNING: {k} is defined in more than one solution block; the last wins. Mark wrong variants '# not-solution'.")
            target = next((x for x in mods if hasattr(x, k)), mod)
            setattr(target, k, ns[k]); defined.add(k); owner[k] = target.__name__
        used += 1
for c, k in sorted(methods):
    if k in defined:
        print(f"WARNING: {k} is a top-level def in one block and a {c} method in another; the top-level one is probably a wrong variant. Mark it '# not-solution'.")
print(f"solution blocks installed: {used} ({', '.join(f'{k}->{owner[k]}' for k in sorted(defined)) or 'methods only'})")
# swap every reference to a replaced original, under any name (also `import load as load_safetensors`)
by_id = {id(originals[k]): ns[k] for k in defined if k in originals}
def swap_by_identity(m):
    for attr, val in list(vars(m).items()):
        if id(val) in by_id and not attr.startswith("__"):
            setattr(m, attr, by_id[id(val)])
# other src modules that did `from src.x import name` keep the old object: swap it
for mname, m in list(sys.modules.items()):
    if mname.startswith("src.") and m not in mods:
        swap_by_identity(m)

names = a.tests or [f"tests.{os.path.basename(p)[:-3]}" for p in sorted(glob.glob("tests/test_*.py"))]
suite = unittest.TestSuite()
for n in names:
    try:
        t = importlib.import_module(n)
    except Exception as e:  # e.g. a real-model test whose download is missing
        print(f"skip {n}: {type(e).__name__}: {e}")
        continue
    swap_by_identity(t)  # tests that did `from src.x import name`
    for mname, m in list(sys.modules.items()):  # src modules first imported by this test
        if mname.startswith("src.") and m not in mods:
            swap_by_identity(m)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(t))
r = unittest.TextTestRunner(verbosity=1).run(suite)
print(f"skipped: {len(r.skipped)}" + ("" if not r.skipped else " (" + "; ".join(str(t.id()).rsplit('.',1)[-1] for t, _ in r.skipped) + ")"))
sys.exit(not r.wasSuccessful())
