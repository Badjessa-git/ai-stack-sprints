# Sprint 02 guide: a scalar autograd engine, built from first principles

Training a neural network means asking one question millions of times: "if I nudge this weight a little, how much does the error move?" In this sprint we build a small engine that answers it for every weight at once, using one backward sweep over a record of the arithmetic, and then use it to train a 337-weight network that separates two interleaved moon shapes with 100% accuracy. This algorithm (backpropagation) is what PyTorch runs, minus the tensors. The owner wrote up the sprint, and the three bugs it took, in [Rebuilding the AI Stack by Hand: A Scalar Autograd Engine](https://dev.to/badjessab/rebuilding-the-ai-stack-by-hand-a-scalar-autograd-engine-1b51).

Every number in this guide comes from running the code (Python 3.12 from the repo's `.venv`, pure standard library). The code under "The fix" passes all 38 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-a-number-that-remembers-where-it-came-from) · [Step 2](#step-2-a-local-rule-for-every-op) · [Step 3](#step-3-the-chain-rule-in-the-right-order) · [Step 4](#step-4-one-node-many-uses-why-) · [Step 5](#step-5-neurons-layers-and-an-mlp) · [Step 6](#step-6-training-on-moons) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **loss** | One number that scores how wrong the network is. Training makes it smaller. | mean of `(guess - answer)²` |
| **derivative** | "Nudge this input by a tiny amount: how much does the output move, per unit of nudge?" | `L = 3a`: nudge `a` by 0.001, `L` moves 0.003, derivative 3 |
| **gradient** (`.grad`) | The derivative of the final loss with respect to one value. Every node gets one. | `a.grad = 6`: nudging `a` up moves the loss up 6× as much |
| **`Value`** | Our graph node: one float (`data`), its gradient (`grad`), and a record of how it was made. | `Value(data=2.0, grad=0.0)` |
| **graph** | The record of a computation: nodes are Values, and each node points to the nodes it was computed from. | `c = a * b`: `c` points to `a` and `b` |
| **leaf** | A node nobody computed: an input, a weight, a constant. | `a = Value(2.0)` |
| **children** (`_prev`) | The nodes an op used to make its output. (In this code the arrows point from output back to inputs.) | `c._prev == {a, b}` |
| **local derivative** | How one op's output moves when one of its inputs moves, ignoring the rest of the graph. | for `c = a * b`: `b` with respect to `a` |
| **chain rule** | Derivatives along a path multiply: loss-per-output × output-per-input. | `dL/da = dL/dc × dc/da` |
| **closure** | A function that remembers the variables around it when it was made. Each op stores one as `_backward`. | |
| **forward pass / backward pass** | Compute the numbers (and build the graph) / walk the graph from the loss to fill in every `.grad`. | |
| **topological order** | An order of the nodes where every node comes after all the nodes it was computed from. | `a, b, c, d` for `c = a * b`, `d = c + a` |
| **fan-out** | One node used by more than one op (or twice by one op). | `a` in `d = a * b + a` |
| **accumulate** | Add each new contribution to `.grad` (`+=`) instead of replacing it (`=`). | |
| **numerical gradient** | Estimate a derivative by actually nudging: `(f(x + h) - f(x - h)) / 2h`. Slow, but a good referee. | `h = 1e-5` |
| **tanh / ReLU** | Squashing functions. `tanh` maps any number into (-1, 1); `relu(x) = max(0, x)`. | `tanh(1.0) = 0.7616`, `relu(-2) = 0` |
| **neuron / layer / MLP** | `tanh(w·x + b)` / a row of neurons reading the same inputs / layers stacked. | `MLP(2, [16, 16, 1])`: 337 weights |
| **parameter** | A weight or bias: a leaf that training changes. | |
| **learning rate** (`lr`) | How far each training step moves the weights along the gradient. | `p.data -= 0.1 * p.grad` |

---

## The big picture

A derivative is a measured nudge. Take the expression the tests use:

```
a = 2, b = -3, c = 10, f = -2
L = (a * b + c) * f  = -8.0

nudge a by 0.001  ->  L = -7.994      L moved +0.006   so  dL/da =  6
nudge b by 0.001  ->  L = -8.004      L moved -0.004   so  dL/db = -4
```

Training needs this number for every weight. Nudging works, but costs two forward passes per weight: for our 337-weight network that is 674 passes per training step. Backpropagation gets all 337 from **one forward pass and one backward pass**. It does it by recording the arithmetic as it happens, then walking the record backwards:

```
forward: compute numbers, build the graph        backward: push gradients from L to the leaves

 a=2  ─┐                                           a.grad = 6   b.grad = -4
       (*)─ e=-6 ─┐                                      ^          ^
 b=-3 ─┘          (+)─ d=4 ─┐                            e.grad = -2
 c=10 ────────────┘         (*)─ L=-8                    ^    c.grad = -2
 f=-2 ──────────────────────┘                            d.grad = -2   f.grad = 4
                                                         ^
                                                         L.grad = 1
```

Each op only knows its own small rule (for `*`: "my input's share is the other input times my gradient"). The chain rule glues the rules together, and the order of the walk makes sure each node has its full gradient before it passes it on.

| Step | Functions | Tests |
|---|---|---|
| 1 | `__add__`, `__radd__`, `__mul__`, `__rmul__` | `TestForward` (add, mul), `TestBackwardClosures` (add, radd, mul, rmul) |
| 2 | `__pow__`, `__neg__`, `__sub__`, `__rsub__`, `__truediv__`, `relu`, `tanh` | the rest of `TestForward` and `TestBackwardClosures` |
| 3 | `backward` | `TestBackward`: simple, chain rule, relu, pow, div, deep chain, numerical check |
| 4 | (the `+=` in every closure, the zeroing in `backward`) | `test_closure_accumulates`, `test_gradient_accumulation`, `test_diamond`, `test_backward_twice_resets_grads` |
| 5 | `Module`, `Neuron`, `Layer`, `MLP` | `tests/test_nn.py` |
| 6 | (nothing new: train on moons) | `make train` |

---

## Step 1: a number that remembers where it came from
### `__add__` / `__radd__` / `__mul__` / `__rmul__`

> **The big idea:** every op computes its result *and* leaves behind a small function that knows how to send gradient back to its inputs.

**Before you start:** derivative, local derivative and closure (see the [glossary](#glossary)).

#### The problem

`2.0 * 3.0` gives `6.0` and forgets everything else. To differentiate later we need the result to remember three things: which numbers made it, which op, and the local rule for that op. `Value.__init__` is already written and holds exactly that:

```
Value(data=6.0)
  .grad      = 0.0           filled in later by backward()
  ._prev     = {a, b}        the children: who made me
  ._op       = "*"           how (only for printing)
  ._backward = <closure>     how to push my grad to a and b
```

The local rules come straight from nudging:

```
c = a + b    nudge a by 0.001  ->  c moves 0.001          dc/da = 1
c = a * b    nudge a by 0.001  ->  c moves 0.001 * b      dc/da = b
```

So for `+`, each input gets the output's gradient unchanged. For `*`, each input gets the output's gradient times **the other input**.

#### The obvious attempt

Assume both sides are Values:

```python
# not-solution
def __add__(self, other):
    out = Value(self.data + other.data, (self, other), "+")
    ...
```

`Value(2.0) + 3` fails with `AttributeError: 'int' object has no attribute 'data'`. And `3 + Value(2.0)` fails before our code even runs: `TypeError: unsupported operand type(s) for +: 'int' and 'Value'`. Python first asks `int.__add__`, which doesn't know Values, and then looks for `Value.__radd__`, which doesn't exist yet. Training code is full of plain numbers (`out - y`, `loss * (1.0 / 200)`), so both must work.

#### The fix

```python
# inside class Value
def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), "+")

    def _backward():
        self.grad += out.grad
        other.grad += out.grad

    out._backward = _backward
    return out

def __radd__(self, other):  # other + self, when other is a plain number
    return self + other

def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), "*")

    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad

    out._backward = _backward
    return out

def __rmul__(self, other):  # other * self
    return self * other
```

1. **Coerce first.** A plain number becomes a leaf `Value`, so the rest of the op handles one case. The new leaf collects a gradient nobody reads, which is harmless.
2. **`(self, other)` as children.** This is the edge of the graph. Without it, `backward()` in Step 3 can't find the inputs, and their gradients stay 0.
3. **The closure reads `out.grad` when it runs, not when it is made.** At creation time `out.grad` is 0. By the time `backward()` calls `_backward`, `out.grad` holds the loss's derivative with respect to `out`, and the closure multiplies it by the local rule. That multiplication is the chain rule.
4. **`other.data` in the `*` rule.** `test_mul_closure` sets `c.grad = 2.0` on `c = 2 * 3` and expects `a.grad = 3 × 2 = 6`, `b.grad = 2 × 2 = 4`. The test uses 2.0, not 1.0, so a closure that forgets to multiply by `out.grad` is caught.
5. **`+=`, not `=`.** A node used twice must collect both shares. This is the whole of [Step 4](#step-4-one-node-many-uses-why-); for now read `+=` as "add my share".

`__radd__` and `__rmul__` can just swap the order because `+` and `*` don't care about order. `-` and `/` do (Step 2).

> **Remember:** an op returns a new node that records its children and a closure. The closure turns "my gradient" into "your share" with the local rule (`+`: pass it on; `*`: times the other input) and adds it to each child.

#### Trace it

Set `out.grad = 2.0`, call `out._backward()` once, starting from zero grads.

| expression | `out.data` | grad of first input | grad of second input |
|---|---|---|---|
| `Value(2.0) + Value(3.0)` | 5.0 | 2.0 | 2.0 |
| `Value(2.0) * Value(3.0)` | ? | ? | ? |
| `3 * Value(2.0)` | ? | (the leaf for 3) ? | ? |
| `Value(-4.0) * Value(0.5)` | ? | ? | ? |

<details><summary>Answers</summary>

- `2 * 3`: 6.0; `a.grad = 3 × 2 = 6.0`, `b.grad = 2 × 2 = 4.0`.
- `3 * Value(2.0)` goes through `__rmul__`, so it is `Value(2.0) * Value(3)`: out 6.0; the Value 2.0 gets 6.0, the leaf for 3 gets 4.0.
- `-4 * 0.5`: -2.0; first input gets `0.5 × 2 = 1.0`, second gets `-4 × 2 = -8.0`.
</details>

#### Questions

1. Why can't `_backward` compute `self.grad += other.data * out.grad` right away, inside `__mul__`?
   <details><summary>Answer</summary>At that moment `out.grad` is 0.0: nothing downstream has been computed yet, let alone differentiated. The closure waits until `backward()` has filled `out.grad`.</details>
2. In `c = a * b`, which input's *value* decides how much gradient `a` gets?
   <details><summary>Answer</summary>`b`'s. If `b` is 0, nudging `a` doesn't move `c` at all, so `a` gets nothing. If `b` is large, `a` has a large effect.</details>

#### Further reading

- [Python data model: emulating numeric types](https://docs.python.org/3/reference/datamodel.html#emulating-numeric-types): the exact rule for when Python calls `__radd__` instead of `__add__`. ~5 min.
- [Calculus on Computational Graphs: Backpropagation (Christopher Olah)](https://colah.github.io/posts/2015-08-Backprop/): derivatives on the edges of a graph, drawn out. ~15 min.

---

## Step 2: a local rule for every op
### `__pow__` / `__neg__` / `__sub__` / `__rsub__` / `__truediv__` / `relu` / `tanh`

> **The big idea:** each remaining op is the same four lines as `*`, with its own local derivative.

**Before you start:** [Step 1](#step-1-a-number-that-remembers-where-it-came-from).

#### The problem

A network needs more than `+` and `*`: squaring for the loss, subtraction for `guess - answer`, division for averages, and a squashing function. Each needs a forward value and a local derivative:

| op | forward | local derivative (input's share = this × `out.grad`) |
|---|---|---|
| `x ** k` | `x^k` | `k · x^(k-1)` |
| `-x` | `-x` | `-1` |
| `a - b` | `a - b` | `1` for `a`, `-1` for `b` |
| `a / b` | `a / b` | `1/b` for `a`, `-a/b²` for `b` |
| `relu(x)` | `max(0, x)` | `1` if `x > 0`, else `0` |
| `tanh(x)` | `t = tanh(x)` | `1 - t²` |

#### The obvious attempt

Build the new ops out of old ones, as micrograd does: `a - b = a + (-b)` and `a / b = a * b**-1`.

```python
# not-solution
def __sub__(self, other):
    return self + (-other)

def __truediv__(self, other):
    return self * other ** -1
```

The full `backward()` from Step 3 gets the right answers with these (`6 / 2` gives `a.grad = 0.5`, `b.grad = -1.5`). But three tests fail: `test_sub_closure`, `test_rsub_closure` and `test_div_closure`. Each calls the output's `_backward()` once and checks the inputs directly. Composed, `c = a / b` is a `*` node whose children are `a` and a hidden node `b**-1 = 0.5`. One `_backward()` call reaches `a` (grad 1.0) but stops at the hidden node, so `b.grad` is still 0.0, not the expected -3.0. The tests want every op to be one node with its own rule.

#### The fix

```python
# inside class Value
def __pow__(self, k):  # k is a plain int or float
    out = Value(self.data ** k, (self,), f"**{k}")

    def _backward():
        self.grad += k * self.data ** (k - 1) * out.grad

    out._backward = _backward
    return out

def __neg__(self):
    out = Value(-self.data, (self,), "neg")

    def _backward():
        self.grad += -out.grad

    out._backward = _backward
    return out
```

1. **The exponent is a plain number, not a child.** Only `self` goes in the children. `test_pow_closure`: `x = 3`, `y = x**2`, `y.grad = 2` gives `x.grad = 2 · 3 · 2 = 12.0`.

```python
# inside class Value
def __sub__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data - other.data, (self, other), "-")

    def _backward():
        self.grad += out.grad
        other.grad += -out.grad

    out._backward = _backward
    return out

def __rsub__(self, other):  # other - self
    return Value(other) - self

def __truediv__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data / other.data, (self, other), "/")

    def _backward():
        self.grad += out.grad / other.data
        other.grad += -self.data / other.data ** 2 * out.grad

    out._backward = _backward
    return out
```

2. **Order matters for `-` and `/`.** `5 - a` arrives as `a.__rsub__(5)`, with `self` being `a`. Wrapping the 5 and calling `Value(5) - a` keeps the operands in the right order, and gives `a` the `-1` share: `test_rsub_closure` expects -2.0 for an incoming 2.0.
3. **Division's second rule is negative.** Growing the denominator shrinks the result: for `6 / 2` with incoming 2.0, `b.grad = -6/4 × 2 = -3.0`.

```python
# inside class Value
def relu(self):
    out = Value(max(0.0, self.data), (self,), "relu")

    def _backward():
        self.grad += (self.data > 0) * out.grad

    out._backward = _backward
    return out

def tanh(self):
    t = math.tanh(self.data)
    out = Value(t, (self,), "tanh")

    def _backward():
        self.grad += (1 - t * t) * out.grad

    out._backward = _backward
    return out
```

4. **`relu` is a gate.** `(self.data > 0)` is `True` or `False`, which multiply as 1 or 0. A negative input gets nothing: `test_relu_closure_off` expects 0.0.
5. **`tanh` reuses its own output.** The derivative `1 - t²` needs only `t`, which the closure captured. At `x = 1.0`: `t = 0.7616`, `1 - t² = 0.4200`, times the incoming 2.0 is `0.8399`. Far from zero, `t` nears ±1 and the derivative nears 0: big inputs barely learn.

> **Remember:** every op has the same shape: coerce, compute, record the children, add `local derivative × out.grad` to each child. The tests check each op as a single node, so `-` and `/` get their own rules instead of being built from `+`, `*` and `**`.

#### Trace it

Incoming `out.grad = 1.0`, one `_backward()` call.

| expression | `out.data` | input grads |
|---|---|---|
| `Value(3.0) ** 2` | 9.0 | 6.0 |
| `Value(2.0) ** 3` | ? | ? |
| `Value(1.0) / Value(4.0)` | ? | ? , ? |
| `Value(0.5).tanh()` | ? | ? |
| `Value(-0.1).relu()` | ? | ? |

<details><summary>Answers</summary>

- `2 ** 3`: 8.0; `3 · 2² = 12.0`.
- `1 / 4`: 0.25; `a` gets `1/4 = 0.25`, `b` gets `-1/16 = -0.0625`.
- `tanh(0.5) = 0.4621`; `1 - 0.4621² = 0.7864`.
- `relu(-0.1) = 0.0`; grad 0.0.
</details>

#### Questions

1. What does `test_relu_closure_on` / `_off` check that `test_relu_forward` can't?
   <details><summary>Answer</summary>That the gate is wired. The forward test only checks `.data`, which passes even if `_backward` is the do-nothing default from `__init__`. The closure tests set `y.grad = 2.0` and check that `x.grad` becomes 2.0 (positive input) or stays 0.0 (negative).</details>
2. `test_numerical_gradient_check` builds `tanh(a*b + b**2)` at `a = 2, b = -3`. Why is it the gate the README calls "the real correctness gate"?
   <details><summary>Answer</summary>It doesn't trust any hand-derived answer: it compares our gradients with real nudges of size 1e-5. Ours give `a.grad = -0.029598`, `b.grad = -0.039464`; nudging gives -0.029598 and -0.039464. Any wrong local rule (in `*`, `**`, `+` or `tanh`) breaks the match.</details>

#### Further reading

- [CS231n: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/): the local gradients of add, multiply and max "gates", and why gradients add up at forks. ~20 min.
- [Finite difference (Wikipedia)](https://en.wikipedia.org/wiki/Finite_difference): why the central difference `(f(x+h) - f(x-h)) / 2h` is the accurate one. ~5 min.

---

## Step 3: the chain rule in the right order
### `backward`

> **The big idea:** a node may pass its gradient on only after every node that uses it has finished, so we sort the graph and walk it from the loss back.

**Before you start:** chain rule and topological order (see the [glossary](#glossary)).

#### The problem

Each closure turns `out.grad` into shares for the children. `backward()` must call them all, starting from the loss with `L.grad = 1.0` (nudging `L` moves `L` by exactly the nudge). The trap is **order**. A closure reads `out.grad` once, when it runs. If it runs before all of `out`'s users have added their shares, the missing part is never passed on.

Here `h` is used twice, once directly by `y` and once three ops away:

```
 a=2 ─┐                ┌─────────────────────────────────────┐
      (*)─ h=6 ────────┤                                     (+)─ y=78
 b=3 ─┘                └─(h*h)─ k=36 ─(*2)─ m=72 ────────────┘

 y = 2h² + h        dy/dh = 4h + 1 = 25        dy/da = 25 · b = 75      dy/db = 25 · a = 50
```

Nudging agrees: 75.000 and 50.000.

#### The obvious attempt

Walk outwards from the loss, level by level (breadth first), calling each node's `_backward` as we reach it:

```python
# not-solution
def backward(self):
    order, seen = [], {self}
    queue = deque([self])
    while queue:
        node = queue.popleft()
        order.append(node)
        for child in node._prev:
            if child not in seen:
                seen.add(child)
                queue.append(child)
    for node in order:
        node.grad = 0.0
    self.grad = 1.0
    for node in order:
        node._backward()
```

The order comes out `y, m, h, k, ...`. `h` is one step from `y`, so it fires when it holds only `y`'s share (1.0). It sends `a` and `b` their shares of that 1.0. Then `k` fires and adds 24 to `h.grad`, too late:

```
            a.grad   b.grad   h.grad
correct      75.0     50.0     25.0
level order   3.0      2.0     25.0     h ends right, but fired at 1.0
```

The worst part: **this version passes all 32 engine tests.** None of them uses a node along paths of different lengths. A real network does it constantly; Step 6 shows what it does to training.

#### The fix

Put every node *after* all the nodes it was computed from (a topological order), then walk that list in reverse. Reversed, every node comes after all of its users.

```python
# inside class Value
def backward(self):
    topo, visited = [], set()
    stack = [(self, False)]
    while stack:
        node, children_done = stack.pop()
        if children_done:
            topo.append(node)
        elif node not in visited:
            visited.add(node)
            stack.append((node, True))
            for child in node._prev:
                stack.append((child, False))
    for node in topo:
        node.grad = 0.0
    self.grad = 1.0
    for node in reversed(topo):
        node._backward()
```

1. **Append a node only after its children** (depth-first, "post-order"). The first time we pop a node we push a reminder `(node, True)` *under* its children. The reminder pops only after every child, and everything under them, is in `topo`. So `topo` lists each node after its inputs. On the graph above, `h` comes before `k`, `m` and `y`; reversed, `h` fires after all three.
2. **`reversed(topo)`.** Forgetting it walks from the leaves up: every closure runs while its `out.grad` is still 0. Five tests fail, for example `test_chain_rule_multi_level`: `expected grad -2.0, got 0.0`.
3. **`visited` stops repeat visits.** Each node goes into `topo` once, so each closure fires once. Without the check a node shared by many users is expanded again for each one, and the work grows fast. (For `y = y * 0.5 + y` repeated 20 times, where each level uses the previous value twice, a walk that checks `visited` only when appending, not before expanding, pops the stack 8,388,602 times for 61 nodes.)
4. **An explicit stack, not recursion.** The textbook version recurses: `build(child)` for each child. Python stops at 1,000 nested calls. A recursive sort works on the 100-deep `test_deep_chain`, then fails on a 1,000-deep chain with `RecursionError: maximum recursion depth exceeded`. The benchmark builds 20,000.
5. **Zero everything, then seed `self.grad = 1.0`.** Step 4 explains the zeroing.

On the big-picture graph this gives exactly the test's numbers: `L 1, d -2, f 4, e -2, c -2, a 6, b -4`.

> **Remember:** sort the nodes so each comes after its inputs (an iterative depth-first walk, each node once), then call the closures in reverse. A node then fires only after every user has added its share.

#### Trace it

`a = 2, b = 3`, `c = a * b`, `d = c + a` (`test_backward_simple`). Fill in the grads in the order the reversed walk sets them.

| node | `data` | `grad` |
|---|---|---|
| `d` | 8.0 | 1.0 |
| `c` | 6.0 | ? |
| `b` | 3.0 | ? |
| `a` | 2.0 | ? |

<details><summary>Answers</summary>

`d` fires first: `c` and `a` each get 1.0. Then `c` fires: `a += b × 1 = 3`, `b += a × 1 = 2`. Final: `c = 1.0`, `b = 2.0`, `a = 4.0`. `a` appears twice, so it collects 1 + 3.
</details>

#### Questions

1. Why is the gradient of the loss with respect to itself 1.0?
   <details><summary>Answer</summary>Nudge `L` by 0.001 and `L` moves by 0.001. The ratio is 1. Every other gradient is this 1.0 multiplied by local rules along the way.</details>
2. Level order gave `h.grad = 25`, the right value. Why are `a` and `b` still wrong?
   <details><summary>Answer</summary>`h`'s closure ran when `h.grad` was 1.0. The extra 24 arrived afterwards, and nothing calls `h._backward` again, so it never reaches `a` and `b`.</details>
3. Why does reverse mode beat nudging for training?
   <details><summary>Answer</summary>One backward pass fills in the gradient of every node. Nudging needs two forward passes per weight: 674 for our 337-weight network, every step.</details>

#### Further reading

- [Topological sorting (Wikipedia)](https://en.wikipedia.org/wiki/Topological_sorting): the "Depth-first search" section, the same post-order idea. ~8 min.
- [Automatic differentiation (Wikipedia)](https://en.wikipedia.org/wiki/Automatic_differentiation): forward vs reverse mode, and why reverse wins with many inputs and one output. ~15 min.

---

## Step 4: one node, many uses: why `+=`
### the `+=` in every closure, and the zeroing in `backward`

> **The big idea:** a node used in two places moves the loss through both, so its gradient is the sum of both shares.

**Before you start:** fan-out and accumulate (see the [glossary](#glossary)).

#### The problem

`y = x + x` with `x = 3`. Nudge `x` by 0.001 and `y` moves 0.002: `dy/dx = 2`. The single `+` node sends `x` a share of 1.0 twice, once for each slot. In the diamond test, `a` reaches `c` along two paths:

```
 a=2 ──┬──(+)── b=4 ──┬──(*)── c=16        both slots of + are a, both slots of * are b
       └───┘          └───┘
                                           dc/db = b + b = 8      dc/da = 8 + 8 = 16
```

Fan-out is everywhere in a network: every weight is used once per training example, every hidden value feeds every neuron of the next layer.

#### The obvious attempt

Write the closures with `=`, which reads like "set my gradient":

```python
# not-solution
def _backward():
    self.grad = out.grad
    other.grad = out.grad
```

With `=` in `+` and `*`:

| case | correct | with `=` |
|---|---|---|
| `x + x`, `x.grad` | 2.0 | 1.0 |
| diamond, `a.grad` | 16.0 | 4.0 |
| `test_backward_simple`, `a.grad` | 4.0 | 3.0 |
| 100-deep chain `y = y + x`, `x.grad` | 101.0 | 1.0 |

Five tests fail: `test_closure_accumulates`, `test_backward_simple`, `test_gradient_accumulation`, `test_diamond`, `test_deep_chain`. Each later share overwrites the earlier ones, so the last use wins. In `test_backward_simple` the `*` closure wrote 3.0 over the `+` closure's 1.0.

#### The fix

There is no new code: the closures in Steps 1 and 2 already use `+=`, and `backward()` already zeroes. The lines that matter:

```python
# not-solution
# from __add__ (Step 1): add my share, keep the others
self.grad += out.grad
other.grad += out.grad

# from backward (Step 3): start every sweep from zero
for node in topo:
    node.grad = 0.0
self.grad = 1.0
```

1. **`+=` sums the paths.** That is the multivariable chain rule: the total effect of a nudge is the sum of its effects along every path. In `x + x` the two shares of 1.0 add to 2.0.
2. **`+=` needs a clean start.** Accumulating means `grad` must be 0 before the first share. If `backward()` skips the zeroing, calling it twice on `c = a * b` gives `b.grad = 2.0`, then `4.0`, then `6.0`: `test_backward_twice_resets_grads` fails with "second backward() must recompute, not pile onto old grads".
3. **Zero after sorting, before seeding.** The zero loop covers every node in the graph, including the weights. Seeding `self.grad = 1.0` must come after it, or the seed is wiped.
4. **The training loop zeroes too.** `mlp.zero_grad()` before `loss.backward()` does the same for the parameters. Our `backward()` already zeroes everything it reaches, so here it is a belt-and-braces line; in PyTorch it is required, because `.backward()` there accumulates into `.grad` across calls on purpose.

> **Remember:** a node's gradient is the sum of the shares from every use, so closures add (`+=`). Adding is only correct from zero, so every sweep zeroes the whole graph before it seeds the loss with 1.0.

#### Trace it

All grads start at 0. Call `backward()` on the output.

| graph | `x.grad` with `+=` | with `=` |
|---|---|---|
| `y = x + x` (x = 3) | 2.0 | 1.0 |
| `y = x * x` (x = 3) | ? | ? |
| `y = (x + 1) * x` (x = 3) | ? | ? |

<details><summary>Answers</summary>

- `x * x`: shares `3 + 3 = 6.0`; with `=`, the second write wins: 3.0.
- `(x + 1) * x`: the `*` sends `x` (its right slot) `4 × 1 = 4`, and `h = x + 1` gets `3`, which `+` passes to `x`: total 7.0 (`dy/dx = 2x + 1 = 7`). With `=`, `x` keeps whichever share was written last: 3.0 if `h` fires after the `*` (it does: `h` is upstream).
</details>

#### Questions

1. `test_closure_accumulates` calls `c._backward()` twice on `c = a + b` with `c.grad = 1.0` and expects `a.grad = 2.0`. What is it checking, without any graph walk?
   <details><summary>Answer</summary>That the closure adds rather than overwrites. With `=` the second call writes 1.0 again.</details>
2. If `+=` is right, why does `backward()` need to zero at all?
   <details><summary>Answer</summary>Because `+=` adds to whatever is there. After one training step every weight holds last step's gradient; without zeroing, the next step's update uses the sum of both.</details>

#### Further reading

- [Backpropagation calculus (3Blue1Brown)](https://www.3blue1brown.com/lessons/backpropagation-calculus): where the sum over paths comes from when a neuron feeds several others. ~10 min.
- [A Gentle Introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html): the same graph and `.grad` in PyTorch. ~15 min.

---

## Step 5: neurons, layers and an MLP
### `Module` / `Neuron` / `Layer` / `MLP`

> **The big idea:** a network is ordinary `Value` arithmetic, so calling it builds the graph and `loss.backward()` trains it.

**Before you start:** neuron, layer, MLP and parameter (see the [glossary](#glossary)).

#### The problem

A neuron with `n_in` inputs has `n_in` weights and a bias, and computes `tanh(w₁x₁ + ... + wₙxₙ + b)`. A layer is a row of neurons reading the same inputs; an MLP chains layers. The test counts:

```
MLP(2, [4, 4, 1])
 inputs (2) -> layer 1: 4 neurons × (2 w + 1 b) = 12
            -> layer 2: 4 neurons × (4 w + 1 b) = 20
            -> layer 3: 1 neuron  × (4 w + 1 b) =  5       total 37

MLP(2, [16, 16, 1]) for moons: 48 + 272 + 17 = 337
```

Each weight must be its **own** `Value`, because each needs its own gradient.

#### The obvious attempt

Make the weights with list multiplication:

```python
# not-solution
self.w = [Value(random.uniform(-1, 1))] * n_in
```

`*` on a list copies the *reference*: all `n_in` slots point at one `Value` (3 entries, 1 distinct object for `n_in = 3`). The count tests still pass, since `len(parameters())` is still 4 for `Neuron(3)`. But each neuron now has one weight shared by all its inputs. It collects the gradient of all of them, then gets nudged once per list entry. This was one of the owner's real bugs. On moons it caps what the network can learn (Step 6).

#### The fix

```python
import random
from src.engine import Value


class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    def __init__(self, n_in, nonlin=True):
        self.b = Value(random.uniform(-1, 1))
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.nonlin = nonlin

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, n_in, n_out, **kwargs):
        self.neurons = [Neuron(n_in, **kwargs) for _ in range(n_out)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    def __init__(self, n_in, n_outs):
        sizes = [n_in] + n_outs
        self.layers = [Layer(sizes[i], sizes[i + 1]) for i in range(len(n_outs))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer([x] if isinstance(x, Value) else x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
```

1. **A list comprehension makes a fresh `Value` per weight.** 337 parameters, 337 distinct objects.
2. **`sum(..., self.b)` starts the sum at the bias.** `sum` normally starts at the integer 0; starting at a `Value` means every `+` is a `Value` op and lands in the graph. `wi * xi` works whether `xi` is a float (the input) or a `Value` (a previous layer's output), thanks to Step 1's coercion.
3. **A single output comes back as a `Value`, not a list.** The spec asks for it so `mlp(x) - y` works directly. `MLP.__call__` wraps a lone `Value` back into a list if another layer follows.
4. **`sizes = [n_in] + n_outs`** pairs each layer's input size with its output size: `[2, 16, 16, 1]` gives layers (2→16), (16→16), (16→1).
5. **`parameters()` flattens; `zero_grad()` walks it.** The training loop nudges exactly this list: `p.data -= lr * p.grad`.

`test_training_loss_decreases` trains `MLP(2, [4, 1])` on six points for 100 steps; the loss falls from 0.1111 to 0.0021.

> **Remember:** a neuron is `tanh(w·x + b)` written with `Value` ops, layers and MLPs are lists of them, and `parameters()` hands every weight to the training loop. Each weight must be a separate object.

#### Trace it

| model | parameters |
|---|---|
| `Neuron(3)` | 4 |
| `Layer(2, 3)` | ? |
| `MLP(3, [5, 1])` | ? |
| `MLP(2, [16, 16, 1])` | ? |

<details><summary>Answers</summary>

`Layer(2, 3)`: 3 × 3 = 9. `MLP(3, [5, 1])`: 5 × 4 + 1 × 6 = 26. `MLP(2, [16, 16, 1])`: 337.
</details>

#### Questions

1. Why do the hidden layers need `tanh` at all?
   <details><summary>Answer</summary>Without it every layer is `w·x + b`, and a stack of those is still one `w·x + b`: a straight line. Two moons can't be split by a straight line.</details>
2. A forward pass on one input builds about 1,000 nodes for `MLP(2, [16, 16, 1])`. Which of them are leaves?
   <details><summary>Answer</summary>369 of its 1,010 nodes: the 337 parameters plus 32 Values made by coercion, because each of the 16 first-layer neurons wraps both float inputs itself. Everything else is an op output.</details>

#### Further reading

- [micrograd (Karpathy, GitHub)](https://github.com/karpathy/micrograd): the reference engine and `nn.py` this sprint mirrors; read after your tests pass. ~10 min.
- [The spelled-out intro to neural networks and backpropagation (Karpathy, YouTube)](https://www.youtube.com/watch?v=VMj-3S1tku0): builds the same engine live. ~2.5 h.

---

## Step 6: training on moons

> **The big idea:** with correct gradients, plain "step against the gradient" fits 200 points in 50 steps, and each classic bug leaves its own fingerprint in the loss curve.

`benchmarks/train.py` builds `MLP(2, [16, 16, 1])` with `random.seed(0)`, and for 50 steps: forward all 200 points, take the mean squared error, `zero_grad()`, `backward()`, `p.data -= 0.1 * p.grad`.

We ran the guide's code, then the same run with each classic bug put back in (one run each):

| version | loss step 0 | step 10 | step 20 | step 49 | accuracy step 49 |
|---|---|---|---|---|---|
| correct | 2.3830 | 0.1309 | 0.0836 | **0.0433** | **1.000** |
| level-order walk (Step 3) | 2.3830 | 0.1812 | 0.1177 | 0.0649 | 0.995 |
| no zeroing: `zero_grad()` skipped, weights not zeroed (Step 4) | 2.3830 | 0.5102 | 0.4449 | 0.0688 | 0.980 |
| `=` instead of `+=` (Step 4) | 2.3830 | 2.3348 | 2.2564 | 1.8663 | 0.330 |
| shared weights, `[Value(...)] * n_in` (Step 5) | 1.0332 | 2.0000 | 2.0000 | 2.0000 | 0.500 |

The data is 100 points of each class, labels -1 and +1. A loss of 2.3830 at step 0 means the untrained outputs are mostly on the wrong side (accuracy 0.295).

**What it tells you:**

- The correct engine reproduces the owner's post exactly: 2.3830 → 0.0433, 100% accuracy.
- **`=` barely trains.** Each weight is used by all 200 examples, and with `=` only the share of the use that fired last survives: the update follows about one example out of 200.
- **A wrong walk order and missing zeroing still train, just worse.** That is the danger: the loss falls, so nothing looks broken. Each step moves along a gradient that is missing pieces (level order) or polluted with old steps (no zeroing; note the bump to 0.5102 at step 10).
- **Shared weights fail completely.** Every output ends near +0.9999 for all 200 points: half are wrong by 2, so the mean squared error is exactly 2.0. The shared weights grew to 6.26, pushing `tanh` to ±1, where its derivative is almost 0, so learning stops.

> **Remember:** correct gradients make the loss fall fast and keep falling. Several bugs still lower the loss, so "it trains" is not proof; the numerical check, and tests that reuse nodes along different paths, are.

#### Questions

1. Why does the "no zeroing" run fall fast, stall, then recover?
   <details><summary>Answer</summary>Each update uses the sum of every gradient so far, so early directions keep pushing long after they stopped being right. The loss falls from 2.38 to 0.51 by step 10, then moves slowly (0.4449 at step 20) while the old pushes are outweighed, and only reaches 0.0688 by step 49.</details>
2. All 6 nn tests pass with the shared-weights bug. Why didn't `test_training_loss_decreases` catch it?
   <details><summary>Answer</summary>It only asks that the loss go down at all, on six easy points. The shared network still lowers the loss a little there. Moons needs every weight free, and exposes it.</details>
3. How would you catch the shared-weights bug with one line?
   <details><summary>Answer</summary>Count distinct objects: `len({id(p) for p in mlp.parameters()})`. With the bug it is 66 for `MLP(2, [16, 16, 1])` instead of 337.</details>

---

## Running the benchmarks

Both scripts run whatever is in `src/`. The numbers below are from an Apple M4 Pro on 2026-12-08, with the machine otherwise idle.

### `make benchmark`

```
== graph-size sweep: y = x; repeat N: y = y * w + b ==
       N  forward (s)  backward (s)        dy/dx
     100        0.000         0.000         1.11
    1000        0.001         0.000         2.72
    5000        0.008         0.002          148
   20000        0.051         0.009      4.8e+08

== MLP(2,[16,16,1]) micro-benchmark: one forward+backward pass ==
1.85 ms per pass
```

That run used this guide's code. The owner's `src/` gave 0.042 s / 0.016 s at N = 20,000 and 2.11–2.83 ms per MLP pass over three runs; the post reports 2.88 ms.

- **N:** how many `y = y * w + b` steps the chain has. Each adds 2 nodes, so N = 20,000 is a 40,003-node graph, 20,000 levels deep.
- **forward / backward (s):** building the graph, then `backward()`. **Machine-dependent**: compare ratios. Both grow about linearly with N. Here backward is the cheaper of the two.
- **dy/dx:** fixed. Each step multiplies by `w = 1.001`, so `dy/dx = 1.001^N`: 1.11, 2.72, 148 and 4.8e+08 (we checked: 480340920.918 from `backward()` against 480340920.918 from the formula). This column is a correctness check at a depth recursion could not reach.
- **ms per pass:** one input through the 337-weight network and back, about 1,000 nodes. Includes `zero_grad()`. Machine-dependent.

**What this tells you:** the engine scales linearly with graph size, and the iterative sort handles 20,000 levels.

### `make train`

The owner's `src/` (it prints the same curve as the guide's code):

```
step   0  loss 2.3830  acc 0.295
step  10  loss 0.1309  acc 0.980
step  20  loss 0.0836  acc 0.990
step  30  loss 0.0630  acc 0.995
step  40  loss 0.0508  acc 1.000
step  49  loss 0.0433  acc 1.000
done in 78.1s
```

The guide's code took 71.2 s for the same 50 steps. Loss and accuracy are fixed (`random.seed(0)`); the time is machine-dependent. Each step builds and differentiates a graph of about 200 × 1,000 nodes in pure Python, which is why 50 steps on 200 points take about a minute.

**What this tells you:** the scalar engine is correct and slow. PyTorch runs the same reverse sweep over whole tensors in compiled code, paying the Python cost once per tensor instead of once per number.

#### Questions

1. The sweep's backward time is lower than its forward time. Would you expect that to hold for the MLP?
   <details><summary>Answer</summary>Not necessarily; it depends on the per-node work. In the sweep, forward allocates 2 new Values per step while backward runs 2 small closures, so backward is cheaper (0.009 vs 0.051 s at N = 20,000). Measure, don't assume.</details>
2. Why is the `dy/dx` column worth keeping in a speed benchmark?
   <details><summary>Answer</summary>A fast wrong answer is worthless. The column checks the gradient against `1.001^N` at every size, including depths no unit test reaches.</details>

---

## Reference tables

"Without it" comes from running each failure.

### The ops (`__add__` … `tanh`)

| Step | Purpose | Without it |
|---|---|---|
| coerce `other` to `Value` | plain numbers work | `Value(2.0) + 3`: `AttributeError: 'int' object has no attribute 'data'` |
| `__radd__`, `__rmul__`, `__rsub__` | number on the left | `3 + Value(2.0)`: `TypeError: unsupported operand type(s)` |
| children `(self, other)` | `backward()` can find the inputs | inputs never reached, grads stay 0 |
| local rule × `out.grad` | the chain rule | the closure tests use `out.grad = 2.0` to catch a missing factor |
| one node per op (`-`, `/`) | inputs reachable in one `_backward()` | composed: `test_sub_closure`, `test_rsub_closure`, `test_div_closure` fail |
| `+=` | sum shares from every use | `x + x` gives 1.0, diamond 4.0 not 16.0; 5 tests fail |

### `backward`

| Step | Purpose | Without it |
|---|---|---|
| post-order (append after children) | each node after its inputs | level order: `a.grad` 3.0 instead of 75.0, all 32 engine tests still pass |
| `reversed(topo)` | users fire before the nodes they use | 5 tests fail, e.g. `expected grad -2.0, got 0.0` |
| `visited` before expanding | each node expanded once | repeat expansion: 8,388,602 pops for a 61-node graph |
| explicit stack | depth beyond 1,000 | recursion: `RecursionError` at a 1,000-deep chain |
| zero every node, then `self.grad = 1.0` | fresh sweep each call | `b.grad` 2.0, 4.0, 6.0 on repeated calls |

### `Module` / `Neuron` / `Layer` / `MLP`

| Step | Purpose | Without it |
|---|---|---|
| fresh `Value` per weight | 337 independent weights | `[Value(...)] * n_in`: 66 distinct, moons stuck at loss 2.0 |
| `sum(..., self.b)` | the sum is a graph of `Value` ops | n/a |
| single output as `Value` | `mlp(x) - y` works | always a list: `test_mlp_forward_shapes` fails, two more tests raise `TypeError: unsupported operand type(s) for -: 'list' and 'float'` (and `**`) |
| `parameters()` flattens | the training loop can nudge every weight | weights left out never learn |

---

## Notes on the scaffold (for the maintainer)

- **Bug in the owner's `src/engine.py` the tests miss: `backward()` re-expands nodes it has already visited.** The `visited` check guards only the append to `topo`, not the push of children, so a node shared by k users has its whole subgraph walked k times. Gradients stay correct, but the work grows exponentially on graphs where a value is reused at every level. `y = y * 0.5 + y` repeated 20 times (61 nodes): 8,388,602 stack pops, `backward()` 0.53 s; at 24 levels, 8.26 s (both measured while another of our test jobs was running). This guide's version takes under 0.0001 s at either size. On one `MLP(2, [16, 16, 1])` pass it is 6,820 pops for 1,010 nodes. Moving the `visited` check before the expansion fixes it. Residual connections (Sprint 3) have exactly this shape.
- **The tests can't tell a wrong walk order from a right one.** A level-order (breadth-first) walk and a pre-order walk both pass all 32 engine tests. On the Step 3 graph (a = 2, b = 3, `y = 2h² + h`) level order gives `a.grad = 3.0` instead of 75.0 every time; pre-order on `y = 2*h*h + h` gives 3.0, 39.0 or 75.0 depending on set iteration order (96 / 43 / 61 of 200 runs). A test with a node reached along paths of different lengths would catch it; this was the owner's "plateau" bug in the post.
- **No test catches a recursive topological sort.** `test_deep_chain` is 100 deep; recursion only fails from 1,000. Only `bench.py` (20,000) catches it.
- **The nn tests pass with shared weights** (`[Value(...)] * n_in`): the counts use `len()`, and `test_training_loss_decreases` only asks for any decrease. On moons the bug gives 66 distinct parameters out of 337 and a loss stuck at 2.0. Counting `len({id(p) for p in params})` would catch it.
- **The closure tests require `-`, `/` and `5 - a` to be single nodes.** Composing them (`a + (-b)`, `a * b**-1`, as micrograd does) gives correct gradients through `backward()` but fails `test_sub_closure`, `test_rsub_closure` and `test_div_closure`. The README doesn't say this.
- **README test count is stale:** it says 16 engine + 6 nn = 22 tests; the suite has 32 engine (8 forward, 14 closure, 10 backward) + 6 nn = 38.
- **`train.py` takes about a minute** (78.1 s here), and the README doesn't warn about it. The Makefile also has `test-backward` / `test-forward` targets that the README doesn't list.
