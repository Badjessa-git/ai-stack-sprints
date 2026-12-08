# Sprint 3.5 guide: tensor autograd, built from first principles

Sprint 2's `Value` does backprop one number at a time. In this sprint we build `Tensor`, which does the same thing one NumPy array at a time: every op computes its result, remembers its inputs, and leaves a closure that sends gradient back. Sprint 3's models trained on an engine like this that was handed to you; after this sprint, every line under those models is yours.

Every number in this guide comes from running the code (NumPy 2.5.5 from the repo's `.venv`, Python 3.12, Apple M4 Pro). The code under "The fix" passes all 33 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-undo-broadcasting) · [Step 2](#step-2-walk-the-graph-backwards) · [Step 3](#step-3-elementwise-ops) · [Step 4](#step-4-sum-and-its-axes) · [Step 5](#step-5-reshape-and-transpose) · [Step 6](#step-6-matrix-multiply) · [Step 7](#step-7-softmax-and-cross-entropy-as-single-ops) · [Step 8](#step-8-attention-and-an-mlp-end-to-end) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **Tensor** | Here: a NumPy array (`.data`) plus an array of gradients of the same shape (`.grad`), plus a link to the op that made it. | `Tensor(np.ones((2, 3)))` |
| **gradient** | How much the final scalar (the loss) changes when one input number is nudged. One per input number. | `L = sum(x*x)` → `dL/dx = 2x` |
| **graph, node, leaf** | Every Tensor is a node. `_prev` holds the nodes it was made from. A leaf has no `_prev`: an input, a weight, or a plain number we wrapped. | `c = a * b`: `c._prev = (a, b)` |
| **closure (`_backward`)** | A small function an op creates and stores on its output. It remembers the op's inputs and adds this op's share of the gradient into their `.grad`. | `out._backward = _backward` |
| **upstream gradient** | `out.grad`: the gradient that has already arrived at an op's output. Every `_backward` multiplies by it (the chain rule). | |
| **chain rule** | If `L` depends on `x` through `y`, then `dL/dx = dL/dy · dy/dx`. | |
| **topological order** | A list of nodes where each node comes after everything it was made from. Reversed, it puts each output before its inputs. | `[a, b, c]` for `c = f(b)`, `b = g(a)` |
| **axis** | One dimension of an array, counted from 0. Negative counts from the end. | `(4, 2, 3)`: axis 0 has size 4, axis -1 size 3 |
| **keepdims** | Keep a summed axis as size 1 instead of dropping it. | `(2, 3).sum(axis=1)` → `(2,)`; with keepdims → `(2, 1)` |
| **broadcasting** | NumPy's rule for combining shapes: line them up from the right; missing axes count as size 1; a size-1 axis is reused along the other shape. | `(2, 3) + (3,)` → `(2, 3)` |
| **unbroadcast** | Sum a gradient over the axes that broadcasting added or stretched, so it gets back to the input's shape. | `(2, 3)` → `(3,)`: sum axis 0 |
| **reshape vs transpose** | `reshape` re-reads the same numbers in row order under a new shape. `transpose` reorders the axes, so the numbers move. | `[[0,1,2],[3,4,5]]`: `.T` → `[[0,3],[1,4],[2,5]]`; `.reshape(3,2)` → `[[0,1],[2,3],[4,5]]` |
| **permutation / inverse** | The `axes` tuple given to `transpose`, and the tuple that puts the axes back. `np.argsort(axes)` is the inverse. | `(1, 2, 0)` ↔ `(2, 0, 1)` |
| **batched matmul** | `@` on arrays with more than 2 axes: the last two are the matrices, the axes before them are a batch and broadcast. | `(4, 2, 3) @ (3, 5)` → `(4, 2, 5)` |
| **swap the last two axes** | The batched transpose: `np.swapaxes(x, -1, -2)`. Not `.T`, which reverses *every* axis. | `(4, 3, 5)` → `(4, 5, 3)`; `.T` gives `(5, 3, 4)` |
| **logits** | Raw scores before softmax, one per class. | `[2.0, 1.0, 0.1]` |
| **softmax** | `exp(x) / sum(exp(x))` along one axis: turns logits into probabilities that sum to 1. | `[1, 2]` → `[0.2689, 0.7311]` |
| **cross-entropy** | `-ln p(correct class)`, averaged over rows. Lower is better. | p = 0.659 → 0.417 |
| **one-hot** | A row of zeros with a 1 at the target class. | class 0 of 3 → `[1, 0, 0]` |
| **fused op** | One op with its own hand-derived backward, in place of a chain of smaller ops. | `softmax` as one node, not exp → sum → divide |
| **gradient check** | Measure each gradient by nudging the input by ±1e-6 and rerunning the forward pass, then compare it with the backward pass. The tests do this. | `(f(x+ε) − f(x−ε)) / 2ε` |

---

## The big picture

`Value` from Sprint 2 holds one float. One attention step at the benchmark's largest size has an input `x` of shape (16, 128, 512): **1,048,576 numbers**, before any weights. A `Value` per number means a Python object and a closure per number, per op. A `Tensor` holds that whole array in one object, and each op is one NumPy call. Our finished engine does the forward and backward pass of that attention step in about **50 ms**.

The algorithm doesn't change. What changes is that gradients are now arrays, and their **shapes** have to come out right:

```
forward  (shapes)                        backward  (gradient shapes)

x (4,2,3) --+                            x.grad (4,2,3) <- dC @ Wᵀ
            @ --> C (4,2,5) --+          W.grad (3,5)   <- sum over batch of xᵀ @ dC   (4,3,5) -> (3,5)
W (3,5) ----+                 + --> y    dC (4,2,5)     <- dy
                       b (5,) +          b.grad (5,)    <- dy summed over axes 0,1    (4,2,5) -> (5,)
```

Two ideas are new compared with Sprint 2: **un-broadcasting** (`b` was reused 8 times, so its gradient is a sum of 8 pieces) and **matmul gradients** (`dA = dC @ Bᵀ`, `dB = Aᵀ @ dC`). Everything else is Sprint 2 with arrays.

`__add__` is already written in `src/tensor.py` as the worked example. Read it first: every binary op copies its shape.

| Step | Functions | Tests |
|---|---|---|
| 1 | `unbroadcast` | `TestUnbroadcast` |
| 2 | `backward` | `TestBackward` (after Steps 3–4: its tests use `*` and `sum`) |
| 3 | `__mul__`, `__pow__`, `exp`, `log`, `tanh`, `relu` | `TestElementwise` (`test_add_broadcast` also needs Step 4) |
| 4 | `sum` | `TestReductions` |
| 5 | `reshape`, `transpose` | `TestShape` |
| 6 | `__matmul__` | `TestMatmul` |
| 7 | `softmax`, `cross_entropy` | `TestSoftmaxCrossEntropy` |
| 8 | (nothing new) | `TestAcceptance` |
| then | measure | `make benchmark` |

The README lists `backward` as step 8 and says to port it first. We put `unbroadcast` first because it's a pure function you can test on its own, and `backward` second because even `+` needs both.

---

## Step 1: undo broadcasting
### `unbroadcast`

> **The big idea:** an input that broadcasting reused N times gets N gradient contributions, so its gradient is their sum.

**Before you start:** axis, keepdims and broadcasting (see the [glossary](#glossary)).

#### The problem

A layer adds a bias to every row: `x` is (2, 3), `b` is (3,).

```
x               b                x + b
[[0 1 2]   +   [10 20 30]   =   [[10 21 32]
 [3 4 5]]                        [13 24 35]]
                                  ^ b[0] used here, and here (2 times)
```

NumPy treats `b` as if it were copied into both rows. Nudge `b[0]` by ε and **both** `out[0, 0]` and `out[1, 0]` move by ε. So `b[0]`'s gradient is `out.grad[0, 0] + out.grad[1, 0]`: the upstream gradient, summed over the axis `b` was stretched along. In `__add__`, `out.grad` has the output's shape (2, 3), but `b.grad` must have `b`'s shape (3,).

#### The obvious attempt

Copy Sprint 2: `other.grad += out.grad`. On real arrays:

```python
# not-solution
bg = np.zeros(3)
bg += np.ones((2, 3))     # b.grad += out.grad
```

```
ValueError: non-broadcastable output operand with shape (3,) doesn't match the broadcast shape (2,3)
```

A (2, 1) column bias fails the same way: `non-broadcastable output operand with shape (2,1) doesn't match the broadcast shape (2,3)`. Writing `bg = bg + out.grad` instead "works", and silently turns `b.grad` into shape (2, 3). The error is the lucky case.

The sneaky case is summing the **wrong** axes. A tempting shortcut is "a bias is a row, so sum axis 0, then reshape". With `x` (3, 3) and a column bias `b` (3, 1), the shapes still line up and nothing raises:

```
gradient check of ((x + b) ** 2).sum(), b's gradient:
measured (nudging b):        [-6.3244  -3.878    3.3426]
sum over axis 1 (right):     [-6.3244  -3.878    3.3426]
sum over axis 0, reshape:    [-0.6255  -3.1361  -3.0982]    wrong, no error
```

#### The fix

Broadcasting does two things to an input's shape, so we undo both, in this order:

```
input (2, 1)  --broadcast to-->  (4, 2, 3)
   1. add missing axes on the LEFT:        (2, 1) -> (1, 2, 1)
   2. stretch size-1 axes:                 (1, 2, 1) -> (4, 2, 3)

undo, gradient ones (4, 2, 3):
   1. sum leading axes until ndim matches:  (4, 2, 3) -> (2, 3)    values 4
   2. sum where shape has 1, keepdims:      (2, 3) -> (2, 1)       values 12
```

```python
def unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, n in enumerate(shape):
        if n == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad
```

1. **`while grad.ndim > len(shape)`: sum axis 0.** Broadcasting only adds axes on the left, so the extra axes are always the first ones. Each `sum(axis=0)` removes one. `(2, 3)` → `(3,)` gives `[2, 2, 2]`.
2. **Then the size-1 axes, with `keepdims=True`.** Where the input had 1 and the gradient doesn't, that axis was stretched. `keepdims` leaves a 1 in its place, so the shape lands on `(2, 1)`, not `(2,)`. `(2, 3)` → `(2, 1)` gives `[[3], [3]]`.
3. **The order matters.** Step 2's `i` indexes `shape`, so the gradient must already have the same number of axes. Swapped, `(4, 2, 3)` → `(2, 1)` checks `shape[1] == 1` against grad axis 1 (size 2), sums the wrong axis, and returns `[[8, 8, 8]]` of shape (1, 3): `test_both` fails with `Tuples differ: (1, 3) != (2, 1)`.
4. **Skipping step 2** passes the leading-axis test and fails `test_size_one_axis`: it returns the (2, 3) gradient unchanged for a (2, 1) input.
5. **No broadcast, no change.** When the shapes already match, neither loop does anything, so every op can call `unbroadcast` unconditionally. For a shape-`()` input (a plain number), step 1 sums everything: `(2, 3)` → `()` gives 6.0.

Now `__add__`'s two `unbroadcast` lines work, and so will every op that calls it.

> **Remember:** a broadcast input's gradient is the upstream gradient summed over every axis broadcasting added or stretched. Sum the leading extra axes first, then the size-1 axes with `keepdims`. Summing the wrong axes raises nothing; only a gradient check catches it.

#### Trace it

Fill in `unbroadcast(np.ones(grad_shape), shape)`.

| grad shape | `shape` | result |
|---|---|---|
| (2, 3) | (3,) | `[2, 2, 2]` |
| (4, 2, 3) | (3,) | ? |
| (2, 3) | (1, 1) | ? |
| (5, 1, 4) | (1, 4) | ? |

<details><summary>Answers</summary>

- (4, 2, 3) → (3,): two leading sums, `[8, 8, 8]` (each `b[j]` was used 4 × 2 = 8 times).
- (2, 3) → (1, 1): no leading axes; both axes are size 1 in `shape`: `[[6]]`.
- (5, 1, 4) → (1, 4): one leading sum gives (1, 4); axis 0 is already 1 in both, so it stops: `[[5, 5, 5, 5]]`.
</details>

#### Questions

1. In `x + b` with `x` (32, 64) and `b` (64,), how many gradient contributions does each `b[j]` get, and from where?
   <details><summary>Answer</summary>32: one from each row of the output, `out.grad[i, j]` for i = 0..31. Its gradient is `out.grad[:, j].sum()`.</details>
2. `x` is (3, 3) and `b` is (3, 1). Why does the "sum axis 0, reshape" shortcut give a wrong answer instead of an error?
   <details><summary>Answer</summary>Summing axis 0 of a (3, 3) gradient gives 3 numbers, and `b` has 3 numbers, so the reshape to (3, 1) succeeds. But `b[i]` was reused along a row (axis 1), so those are column sums, not row sums. With a non-square `x` the reshape would fail.</details>
3. Why can every op call `unbroadcast` even when nothing was broadcast?
   <details><summary>Answer</summary>When `grad.shape == shape`, the `while` loop doesn't run and no axis has a 1 that grad lacks, so it returns `grad` unchanged (`test_no_broadcast_is_identity`).</details>

#### Further reading

- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html): the "General broadcasting rules" section, with shapes matched from the right and a failing example. ~8 min.
- [CS231n: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/): "Patterns in backward flow" explains why a value used in several places gets the sum of their gradients. ~20 min.

---

## Step 2: walk the graph backwards
### `backward`

> **The big idea:** call every node's `_backward` exactly once, and only after every node that used it has finished.

**Before you start:** topological order (see the [glossary](#glossary)) and Sprint 2's `Value.backward`.

#### The problem

A node's `_backward` passes `out.grad` to its inputs. So before it runs, `out.grad` must be complete: every op that used this node must already have added its share. In the diamond from `test_diamond`, `a` feeds two ops:

```
          +-- b = a * 3 --+
a = 2 ----+               +-- d = b * c -- s = d.sum()
          +-- c = a * a --+

reverse topological order:   s, d, b, 3.0, c, a
a.grad after b's backward:   12        (= b.grad 4 × 3)
a.grad after c's backward:   36        (+= c.grad 6 × 2a)     right: 9a² = 36
```

Two things must hold: **outputs before inputs** (reverse topological order), and **each node once** (a visited set).

#### The obvious attempt

We can check `backward` with `+` alone, since `__add__` and `unbroadcast` are done. `b = a + a; d = b + b` has `d._prev = (b, b)`, so `b` is reached twice. The right `a.grad` is 4.

**No visited set.** `b` lands in the order twice, its `_backward` runs twice, and `a.grad` is **8**. Worse, the work explodes: `y = y + y` repeated 20 times visits about 2²⁰ paths. That takes **1,196 ms** and gives `a.grad = 3.6e48` instead of 1,048,576 (the right version: 0.04 ms).

**Recursion,** as in Sprint 2's first draft: a 2,000-op chain under Python's default limit of 1,000 raises `RecursionError: maximum recursion depth exceeded`. A chain of 990 works; 1,000 fails.

**Forgetting to reverse** runs `a` first, while every `.grad` is still zero: `test_diamond` gets `0.0` where it expects `36.0`.

#### The fix

```python
# inside class Tensor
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
    self.grad = np.ones_like(self.data)
    for node in reversed(topo):
        node._backward()
```

1. **An explicit stack, not recursion.** Each entry is `(node, children_done)`. The first time we pop a node, we push it back marked `True`, then push its inputs on top. The inputs are popped and finished first, so the node is appended only after all of them: topological order, with no recursion depth.
2. **`visited`** makes sure each node is expanded once, so it appears in `topo` once and its `_backward` runs once. Leaves are in there too; their `_backward` is the default `lambda: None`.
3. **`self.grad = np.ones_like(self.data)`** seeds the output. Usually `self` is a scalar loss (shape `()`), so this is `1.0`. If it's an array, ones means "the gradient of the sum of all its elements".
4. **`reversed(topo)`** runs the loss first and the leaves last, so each node's `out.grad` is complete before it's used.

<details><summary>Going deeper</summary>

- **Gradients accumulate.** `backward` adds into `.grad` and never zeroes it, as in PyTorch. Calling `(x * x).sum().backward()` twice on `x = [1, -2, 3]` gives `[2, -4, 6]`, then `[4, -8, 12]`. That's why `test_mlp_learns` resets `p.grad` before every step. Sprint 2's version zeroed grads inside `backward`; this one leaves that to the training loop, which is what lets PyTorch add up gradients over several small batches.
- **Forgetting to zero doesn't always look broken.** On `test_mlp_learns`, skipping the reset still drives the loss to 0.0000 by step 100, because the running sum acts like a large momentum on that easy problem. The gradients are still wrong.
</details>

> **Remember:** build the topological order with an explicit stack and a visited set, seed the output with ones, and run `_backward` in reverse. No visited set double-counts shared nodes; recursion dies at about 1,000 ops deep; forward order runs on zeros.

#### Trace it

`a = Tensor([3.0]); b = a + a; c = b + a; c.backward()`. Fill in `.grad` after each `_backward` (reverse order: `c`, `b`, `a`).

| after | `c.grad` | `b.grad` | `a.grad` |
|---|---|---|---|
| seed | 1 | 0 | 0 |
| `c._backward` | ? | ? | ? |
| `b._backward` | ? | ? | ? |

<details><summary>Answers</summary>

After `c`: `b.grad = 1`, `a.grad = 1` (c = b + a). After `b`: `a.grad = 1 + 1 + 1 = 3` (b = a + a sends 1 twice, one per argument). Final `a.grad = 3`, since c = 3a.
</details>

#### Questions

1. In `b = a + a`, `__add__` does `self.grad += ...` and `other.grad += ...` with `self` and `other` both `a`. Is that a double count?
   <details><summary>Answer</summary>No, it's correct: `a` really is used twice, so it gets two contributions (b = 2a, db/da = 2). The visited set is about running a node's *own* `_backward` twice, which is a different thing.</details>
2. `test_shared_node` and `test_diamond` pass even with no visited set. Why?
   <details><summary>Answer</summary>In both, the shared node is a leaf (`x`, `a`). A leaf appearing twice in `topo` runs `lambda: None` twice, which does nothing. The bug only shows when a shared node has its own `_backward`, like `b` in `b + b` (a.grad 8 instead of 4), or `h * h` with `h = a * 3` (36 instead of 18).</details>
3. Why does `test_deep_chain_runs` call `sys.setrecursionlimit`?
   <details><summary>Answer</summary>To give a recursive topological sort a chance. With the limit raised to 10,000, a recursive version passes; at the default 1,000 it raises `RecursionError` on 2,000 ops. Our explicit stack doesn't care.</details>

#### Further reading

- [micrograd (Karpathy)](https://github.com/karpathy/micrograd): the scalar engine Sprint 2 follows; its `backward` is the recursive version of ours. ~10 min to read `engine.py`.
- [Topological sorting (Wikipedia)](https://en.wikipedia.org/wiki/Topological_sorting): the "Depth-first search" algorithm, which is what our stack does. ~10 min.

---

## Step 3: elementwise ops
### `__mul__` / `__pow__` / `exp` / `log` / `tanh` / `relu`

> **The big idea:** each backward is Sprint 2's local derivative, multiplied elementwise by `out.grad`, then unbroadcast.

**Before you start:** Steps 1 and 2.

#### The problem

For an elementwise op, output element `i` depends only on input element `i`. So the backward is the scalar rule from Sprint 2, applied to every element at once: `input.grad += local_derivative * out.grad`. `-`, `/` and the reversed forms (`2 * a`, `1 / a`) are already built from `*`, `**` and `+`, so they come free once those work.

#### The obvious attempt

Two easy slips, both run against `TestElementwise`:

```python
# not-solution
# 1. forget the chain rule: no "* out.grad"
self.grad += unbroadcast(other.data, self.shape)
# 2. forget unbroadcast
self.grad += out.grad * other.data
```

**Slip 1** passes `test_mul`: there `(a * b).sum()` makes `out.grad` all ones, and multiplying by 1 changes nothing. It fails `test_mul_broadcast` on `(a * b * a).sum()`, where the inner product's `out.grad` is not ones: expected `-0.7829`, got `-0.6500` for the first element.

**Slip 2** fails three tests. `(a * b)` with `b` (2, 1) gives `non-broadcastable output operand with shape (2,1) doesn't match the broadcast shape (2,3)`. And `2 * a + 1` fails too, `with shape () doesn't match the broadcast shape (3,)`: the plain number 2 was wrapped as a shape-`()` Tensor, which broadcasts against everything. Every plain number is a broadcast input.

#### The fix

```python
# inside class Tensor
def __mul__(self, other):
    other = _t(other)
    out = Tensor(self.data * other.data, (self, other), "*")

    def _backward():
        self.grad += unbroadcast(out.grad * other.data, self.shape)
        other.grad += unbroadcast(out.grad * self.data, other.shape)

    out._backward = _backward
    return out

def __pow__(self, k):
    assert isinstance(k, (int, float)), "only plain-number exponents"
    out = Tensor(self.data**k, (self,), f"**{k}")

    def _backward():
        self.grad += k * self.data ** (k - 1) * out.grad

    out._backward = _backward
    return out
```

1. **`out.grad * other.data`, then unbroadcast.** `d(a·b)/da = b`. The product has the output's shape, so we unbroadcast to each input's shape. With `a` (4, 2, 3) and `b` (3,), `b.grad` is summed over 8 positions.
2. **`__pow__` doesn't need unbroadcast:** `k` is a plain number, not a Tensor, so the output has `self`'s shape. `a / b` is `a * b**-1`, so `k = -1` gives `-b**-2`. For `a = 2`: `a / 4` has gradient 0.25 and `1 / a` has -0.25.

```python
# inside class Tensor
def exp(self):
    out = Tensor(np.exp(self.data), (self,), "exp")

    def _backward():
        self.grad += out.data * out.grad

    out._backward = _backward
    return out

def log(self):
    out = Tensor(np.log(self.data), (self,), "log")

    def _backward():
        self.grad += out.grad / self.data

    out._backward = _backward
    return out

def tanh(self):
    out = Tensor(np.tanh(self.data), (self,), "tanh")

    def _backward():
        self.grad += (1 - out.data**2) * out.grad

    out._backward = _backward
    return out

def relu(self):
    out = Tensor(np.maximum(self.data, 0), (self,), "relu")

    def _backward():
        self.grad += (self.data > 0) * out.grad

    out._backward = _backward
    return out
```

3. **Reuse the forward result.** `exp` and `tanh` have derivatives written in terms of their own output (`e^x`, `1 − tanh²`), so we use `out.data` instead of computing them again.
4. **`relu` uses a mask.** `self.data > 0` is a boolean array; multiplying by it keeps `out.grad` where the input was positive and zeroes it elsewhere. At exactly 0 there is no derivative; we pick 0, and the test's random inputs never hit it.
5. **Shape-preserving ops need no unbroadcast.** Only ops with two Tensor inputs can broadcast.

> **Remember:** elementwise backward = local derivative × `out.grad`, elementwise. Two-input ops then unbroadcast each side, including plain numbers, which are shape-`()` inputs. A test whose `out.grad` is all ones can't catch a missing `* out.grad`.

#### Trace it

With `a = Tensor([2.0])`, fill in `a.grad` after `f(a).sum().backward()`.

| `f(a)` | `a.grad` |
|---|---|
| `a * a` | 4 |
| `a ** 3` | ? |
| `a.exp()` | ? |
| `a.log()` | ? |
| `a.tanh()` | ? |
| `a - 3` | ? |

<details><summary>Answers</summary>

`a ** 3`: 3 · 2² = 12. `exp`: e² = 7.389. `log`: 1/2 = 0.5. `tanh`: 1 − tanh(2)² = 0.0707. `a - 3`: 1 (`-3` becomes `a + (3 * -1.0)`, and only the constant side gets the -1).
</details>

#### Questions

1. `test_mul` passes with the chain rule missing. What property of its expression hides the bug?
   <details><summary>Answer</summary>The output of `*` goes straight into `.sum()`, so `out.grad` is all ones. Any expression where the op's output passes through something else first (`(a * b) * a`, `(a * b) ** 2`) exposes it.</details>
2. In `2 * a`, does the constant 2 get a `.grad`?
   <details><summary>Answer</summary>Yes. `_t(2)` wraps it as a shape-`()` Tensor, and `__mul__` adds `unbroadcast(out.grad * a.data, ())` into it: a sum over everything. It's thrown away, since nothing holds that Tensor.</details>
3. Why is `(self.data > 0) * out.grad` safe to add into a float `self.grad`?
   <details><summary>Answer</summary>Multiplying a boolean array by a float array gives a float array (True → 1.0, False → 0.0), with the same shape as the input.</details>

#### Further reading

- [CS231n: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/): "Patterns in backward flow" (add distributes, multiply swaps, max routes), the same rules as here. ~20 min.

---

## Step 4: sum and its axes
### `sum`

> **The big idea:** every input element went into exactly one sum, so it gets that sum's gradient: put the summed axes back as size 1, then broadcast.

**Before you start:** keepdims (see the [glossary](#glossary)) and Step 1.

#### The problem

`sum` is the opposite of broadcasting. Summing (2, 3) over axis 1 gives (2,): each output is the sum of one row. Nudge `x[0, 2]` by ε and `out[0]` moves by ε. So every element of row 0 gets `out.grad[0]`: we need to copy the (2,) gradient back out to (2, 3).

```
x (2,3)            out = x.sum(axis=1)      backward: copy out.grad along axis 1
[[a b c]     -->   [a+b+c,            -->   [[g0 g0 g0]
 [d e f]]           d+e+f]  (2,)             [g1 g1 g1]]
```

#### The obvious attempt

`self.grad += out.grad`, and let NumPy broadcast:

```
test_sum_axis:        ValueError: operands could not be broadcast together with shapes (2,3) (2,) (2,3)
test_sum_tuple_axis:  ValueError: operands could not be broadcast together with shapes (4,2,3) (2,) (4,2,3)
```

It *passes* `test_sum_all`, `test_sum_keepdims` and the `axis=0` case. Summing axis 0 gives (3,), and broadcasting lines up from the right, so (3,) happens to copy down the rows correctly. Summing axis 1 gives (2,), and NumPy tries to match it against the last axis (3). The gradient is right only when the summed axes are the leading ones.

#### The fix

```python
# inside class Tensor
def sum(self, axis=None, keepdims=False):
    out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

    def _backward():
        g = out.grad
        if axis is not None and not keepdims:
            g = np.expand_dims(g, axis)
        self.grad += np.broadcast_to(g, self.shape)

    out._backward = _backward
    return out
```

On `x` of shape (4, 2, 3):

| call | `out` shape | after `expand_dims` | `broadcast_to` |
|---|---|---|---|
| `sum(axis=-1)` | (4, 2) | (4, 2, 1) | (4, 2, 3) |
| `sum(axis=(0, 2))` | (2,) | (1, 2, 1) | (4, 2, 3) |
| `sum(axis=1, keepdims=True)` | (4, 1, 3) | (not needed) | (4, 2, 3) |
| `sum()` | () | (not needed) | (4, 2, 3) |

1. **`np.expand_dims(g, axis)`** puts a size-1 axis back exactly where each summed axis was. It accepts an int, a negative int or a tuple, which is every form `axis` can take. Now the gradient lines up with the input from the right, and broadcasting copies it along the right axis.
2. **`keepdims=True` already left the 1s in place,** so we skip the expand. `axis=None` gives a shape-`()` gradient, which broadcasts to anything.
3. **`np.broadcast_to(g, self.shape)`** does the copying without allocating: it's a read-only view. Adding it into `self.grad` makes the real array. It also checks our work: `np.broadcast_to` of the un-expanded (2,) gradient to (2, 3) raises `ValueError` rather than guessing.
4. **`mean` comes free.** The scaffold builds it as `sum(...) * (1 / n)`.

> **Remember:** sum's backward is broadcasting. Reinsert the summed axes as size 1 (unless keepdims kept them), then `broadcast_to` the input shape. Plain broadcasting is only right by luck when the summed axes are the leading ones.

#### Trace it

`x` has shape (5, 4, 3). Fill in the shapes for `x.sum(axis=...)`.

| call | `out` | expanded | grad |
|---|---|---|---|
| `axis=0` | ? | ? | (5, 4, 3) |
| `axis=(1, 2)` | ? | ? | (5, 4, 3) |
| `axis=-2, keepdims=True` | ? | ? | (5, 4, 3) |

<details><summary>Answers</summary>

`axis=0`: (4, 3) → (1, 4, 3). `axis=(1, 2)`: (5,) → (5, 1, 1). `axis=-2, keepdims=True`: (5, 1, 3), no expand needed.
</details>

#### Questions

1. `x` is (2, 3) and `L = (x.sum(axis=0) * [1, 2, 3]).sum()`, so the sum's `out.grad` is `[1, 2, 3]`. What is `x.grad`?
   <details><summary>Answer</summary>`[[1, 2, 3], [1, 2, 3]]`: each column's gradient is copied down both rows.</details>
2. How is sum's backward related to `unbroadcast`?
   <details><summary>Answer</summary>They're each other's mirror. Broadcasting copies forward, so its backward sums; summing adds forward, so its backward copies (broadcasts).</details>

#### Further reading

- [`numpy.expand_dims`](https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html): accepts a tuple of axes and negative axes; the examples show the resulting shapes. ~3 min.
- [`numpy.broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html): why the result is a read-only view. ~2 min.

---

## Step 5: reshape and transpose
### `reshape` / `transpose`

> **The big idea:** these ops only move numbers around, so the backward moves the gradient back: reshape to the old shape, or transpose by the inverse permutation.

**Before you start:** reshape vs transpose, permutation / inverse (see the [glossary](#glossary)).

#### The problem

Attention splits `(B, T, H·D)` into heads with a reshape and a transpose to `(B, H, T, D)`. No arithmetic happens: each output number *is* one input number. So each input number's gradient is the gradient at the place it moved to. The backward has to send each gradient back to where its number came from.

#### The obvious attempt

For transpose, apply the same `axes` again in the backward. That works for 2-D, where swapping twice is the identity. It also works for `swap_last`, so `TestMatmul` and the attention test pass. It fails on a 3-D permutation:

```
x (2, 3, 4).transpose(1, 2, 0)          -> (3, 4, 2)
grad (3, 4, 2).transpose(1, 2, 0)       -> (4, 2, 3)    not (2, 3, 4)
ValueError: operands could not be broadcast together with shapes (2,3,4) (4,2,3) (2,3,4)
```

Using `out.grad.reshape(self.shape)` for transpose gets the shape right and the values wrong: `test_transpose` fails with `[-0.6033, 0.9426, 0.7189, ...]` where it expects `[-0.6033, 0.7189, 1.1624, ...]`. A reshape re-reads numbers in row order, but the transpose moved them.

#### The fix

```python
# inside class Tensor
def reshape(self, *shape):
    out = Tensor(self.data.reshape(*shape), (self,), "reshape")

    def _backward():
        self.grad += out.grad.reshape(self.shape)

    out._backward = _backward
    return out

def transpose(self, *axes):
    axes = axes or tuple(reversed(range(self.data.ndim)))
    out = Tensor(self.data.transpose(axes), (self,), "transpose")

    def _backward():
        self.grad += out.grad.transpose(np.argsort(axes))

    out._backward = _backward
    return out
```

1. **Reshape back.** `reshape` reads numbers in the same row order both ways, so reshaping the gradient to the input shape sends each gradient to its own number.
2. **`np.argsort(axes)` is the inverse permutation.** `axes = (1, 2, 0)` means "output axis 0 is input axis 1", and so on. `argsort` finds where each input axis went: `(2, 0, 1)`. Transposing by it puts every axis home: (3, 4, 2) → (2, 3, 4).
3. **`axes or reversed(...)`** keeps NumPy's default: no arguments reverses all axes, like `.T`. `test_transpose` checks this form too.

```
axes             inverse = argsort(axes)
(1, 2, 0)        (2, 0, 1)
(0, 2, 1, 3)     (0, 2, 1, 3)    the head split: swapping two axes is its own inverse
(1, 0)           (1, 0)          2-D: same
```

> **Remember:** reshape's backward is a reshape to the input's shape. Transpose's backward is a transpose by `np.argsort(axes)`. Reusing `axes` only works when the permutation is its own inverse, which is why 2-D tests can't catch it.

#### Trace it

| `x` shape | call | `out` shape | backward call | grad shape |
|---|---|---|---|---|
| (2, 3, 4) | `transpose(2, 0, 1)` | ? | `transpose(?)` | (2, 3, 4) |
| (6,) | `reshape(2, 3)` | ? | `reshape(?)` | (6,) |

<details><summary>Answers</summary>

`transpose(2, 0, 1)` → (4, 2, 3); inverse `argsort((2, 0, 1)) = (1, 2, 0)`. `reshape(2, 3)` → (2, 3); backward `reshape((6,))`.
</details>

#### Questions

1. Why does the attention acceptance test pass even with the "same axes" bug?
   <details><summary>Answer</summary>It only transposes through `swap_last`, which swaps the last two axes. A swap is its own inverse, so applying it again is correct.</details>
2. `x` is (2, 3, 4). What shape is `x.transpose()` with no arguments, and what does its backward call?
   <details><summary>Answer</summary>No arguments means `axes = (2, 1, 0)`, so the output is (4, 3, 2). `np.argsort((2, 1, 0))` is `(2, 1, 0)`: reversing the axes is its own inverse.</details>

#### Further reading

- [`numpy.transpose`](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html): the Notes say to use `transpose(a, argsort(axes))` to invert a transposition. ~3 min.

---

## Step 6: matrix multiply
### `__matmul__`

> **The big idea:** for `C = A @ B`, `dA = dC @ Bᵀ` and `dB = Aᵀ @ dC`; with a batch, "ᵀ" means swap the last two axes, and a shared weight is unbroadcast over the batch.

**Before you start:** Step 1, batched matmul and swapping the last two axes (see the [glossary](#glossary)).

#### The problem

Work it out once on 2×2 matrices. `C = A @ B` with `A = [[1, 2], [3, 4]]`, `B = [[5, 6], [7, 8]]` gives `C = [[19, 22], [43, 50]]`. Each output is a sum of products:

```
C[0,0] = A[0,0]·B[0,0] + A[0,1]·B[1,0]
C[0,1] = A[0,0]·B[0,1] + A[0,1]·B[1,1]
```

`A[0,0]` appears in row 0 of C, once per column, multiplied by `B[0, j]`. So `dA[0,0] = Σⱼ dC[0,j] · B[0,j]`: row 0 of `dC` dotted with row 0 of `B`. Doing this for every entry is exactly `dC @ Bᵀ`. By the same reasoning, `dB = Aᵀ @ dC`. With `L = C.sum()` (`dC` all ones), the engine gives `dA = [[11, 15], [11, 15]]` and `dB = [[4, 4], [6, 6]]`; check: `11 = 5 + 6`, `4 = 1 + 3`.

The shapes give you the same answer without the algebra: `dA` must have `A`'s shape (n, k). From `dC` (n, m) and `B` (k, m), the only product that gives (n, k) is `dC @ Bᵀ`.

#### The obvious attempt

Three attempts, each run against `TestMatmul`:

```python
# not-solution
s.grad += out.grad @ o.data                                    # 1. no transpose
s.grad += unbroadcast(out.grad @ o.data.T, s.shape)            # 2. .T
s.grad += out.grad @ np.swapaxes(o.data, -1, -2)               # 3. no unbroadcast
```

1. **No transpose** fails all three tests: `matmul: Input operand 1 has a mismatch in its core dimension 0 ... (size 3 is different from 4)`.
2. **`.T`** passes `test_2d` and fails the batched ones. `.T` reverses every axis: (4, 3, 5) becomes (5, 3, 4), not (4, 5, 3). Error: `size 3 is different from 5`.
3. **No unbroadcast** passes `test_2d` and `test_batched` and fails `test_batch_broadcast`, where one (3, 5) weight is used by a batch of 4: `non-broadcastable output operand with shape (3,5) doesn't match the broadcast shape (4,3,5)`.

#### The fix

```python
# inside class Tensor
def __matmul__(self, other):
    other = _t(other)
    assert self.data.ndim >= 2 and other.data.ndim >= 2, "matmul needs >= 2-D"
    out = Tensor(self.data @ other.data, (self, other), "@")

    def _backward():
        dA = out.grad @ np.swapaxes(other.data, -1, -2)
        dB = np.swapaxes(self.data, -1, -2) @ out.grad
        self.grad += unbroadcast(dA, self.shape)
        other.grad += unbroadcast(dB, other.shape)

    out._backward = _backward
    return out
```

The shapes for the four test cases (raw = before `unbroadcast`):

| `A` | `B` | `C` | `dA` raw → final | `dB` raw → final |
|---|---|---|---|---|
| (2, 3) | (3, 4) | (2, 4) | (2, 3) | (3, 4) |
| (4, 2, 3) | (4, 3, 5) | (4, 2, 5) | (4, 2, 3) | (4, 3, 5) |
| (4, 2, 3) | (3, 5) | (4, 2, 5) | (4, 2, 3) | **(4, 3, 5) → (3, 5)** |
| (2, 1, 2, 3) | (5, 3, 2) | (2, 5, 2, 2) | **(2, 5, 2, 3) → (2, 1, 2, 3)** | **(2, 5, 3, 2) → (5, 3, 2)** |

1. **`np.swapaxes(x, -1, -2)`** transposes each matrix in the batch and leaves the batch axes alone. It's what "ᵀ" means for batched matmul.
2. **The products broadcast too.** `out.grad @ Bᵀ` uses the same batch broadcasting as the forward, so `dA` and `dB` come out in the *output's* batch shape.
3. **`unbroadcast` sums over the batch.** A (3, 5) weight used by 4 batch items gets 4 gradients; with all-ones inputs, each entry is 8 = 4 items × 2 rows. The last row shows both kinds: `A`'s size-1 axis and `B`'s missing leading axis.
4. **The `assert`** keeps us to 2-D and up. A 1-D vector in `@` drops an axis in the output, and `swapaxes(-1, -2)` would fail on it.

> **Remember:** `dA = dC @ Bᵀ`, `dB = Aᵀ @ dC`, derived on 2×2 or from the shapes. Use `swapaxes(-1, -2)`, never `.T`, on batches. Unbroadcast both results: a shared weight's gradient is a sum over the batch.

#### Trace it

`x` is (8, 16, 32) and `w` is (32, 64). Fill in the shapes in `y = x @ w`.

| array | shape |
|---|---|
| `y`, `dy` | ? |
| `np.swapaxes(w, -1, -2)` | ? |
| `dx` | ? |
| `dw` raw | ? |
| `dw` after unbroadcast | ? |

<details><summary>Answers</summary>

`y`, `dy`: (8, 16, 64). `wᵀ`: (64, 32). `dx = dy @ wᵀ`: (8, 16, 32). `dw` raw `= xᵀ @ dy`: (8, 32, 16) @ (8, 16, 64) = (8, 32, 64). After unbroadcast: (32, 64).
</details>

#### Questions

1. Use the shapes alone to find `dB` for `C = A @ B` with `A` (n, k), `B` (k, m).
   <details><summary>Answer</summary>`dB` must be (k, m). We have `dC` (n, m) and `A` (n, k). The only product giving (k, m) is (k, n) @ (n, m) = `Aᵀ @ dC`.</details>
2. In `test_batch_broadcast`'s second case, `A` is (2, 1, 2, 3). Which axis does `unbroadcast` sum for `dA`, and why?
   <details><summary>Answer</summary>Axis 1. Raw `dA` is (2, 5, 2, 3); `A` has 1 there, so its one matrix per item was reused against all 5 of `B`'s batch.</details>

#### Further reading

- [CS231n: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/): "Gradients for vectorized operations" derives `dW = dD.dot(X.T)` and gives the "use dimension analysis" tip. ~10 min for that section.
- [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html): the Notes say how arrays with more than 2 dimensions are treated as stacks of matrices and broadcast. ~4 min.

---

## Step 7: softmax and cross-entropy as single ops
### `softmax` / `cross_entropy`

> **The big idea:** derive the backward of the whole formula once, and the op stays stable, stores one array instead of many, and gets a short, exact gradient.

**Before you start:** logits, softmax, cross-entropy, one-hot, fused op (see the [glossary](#glossary)).

#### The problem

Softmax is `exp(x) / sum(exp(x))`. Every output depends on every input in its row, through the sum. Three things go wrong if we're careless:

- **Overflow.** `np.exp(709)` is 8.2e307; `np.exp(710)` is `inf`. Softmax of `[1000, 1000]` without care is `inf / inf` = `[nan, nan]`.
- **Memory.** Built from our ops, softmax is a chain of `+`, `*`, `exp`, `sum`, `**-1`, `*`, and every link keeps a `.data` and a `.grad`.
- **`log(softmax)` loses precision.** Cross-entropy needs `log p`. For logits `[0, 800]`, `p[0]` is about e⁻⁸⁰⁰, which rounds to `0.0` in float64, so `-log p` is `inf`.

#### The obvious attempt

**Compose it** (this is what Sprint 3's `numpy_v2` does), subtracting the max as a plain number so `exp` can't overflow:

```python
# not-solution
def softmax_composed(x, axis=-1):
    m = x.data.max(axis=axis, keepdims=True)
    e = (x - m).exp()
    return e / e.sum(axis=axis, keepdims=True)
```

It's correct (its gradients match the fused version to 5.6e-17) and passes the softmax tests. On a (16, 128, 128) attention matrix, it adds **8** Tensors to the graph holding **12.7 MB**; the fused op adds 1 holding **4.2 MB**.

**Compose cross-entropy** as `-(softmax(x).log() * onehot).sum()` and the precision problem bites. Logits `[0, 800]`, target 0: the loss comes out `inf` and the gradient `[nan, nan]`. The fused version gives loss **800.0** and gradient **[-1, 1]**.

**A wrong fused backward:** reuse the scalar sigmoid rule `s * (1 - s) * g`. It ignores how each output depends on the *other* inputs; `test_softmax_grad` fails with `0.0091` where it expects `0.0215`.

#### The fix

**Softmax.** On paper, with `s = softmax(x)`: `∂sᵢ/∂xᵢ = sᵢ(1 − sᵢ)` and `∂sᵢ/∂xⱼ = −sᵢsⱼ`. For `x = [1, 2]`, `s = [0.2689, 0.7311]` and the 2×2 table of derivatives is

```
       ∂/∂x0     ∂/∂x1
s0     0.1966   -0.1966
s1    -0.1966    0.1966
```

Multiplying that table by the upstream `g` collapses to one line: `dx = s * (g − sum(g * s))`. For `g = [1, 0]`, both give `[0.1966, -0.1966]`.

```python
# inside class Tensor
def softmax(self, axis=-1):
    z = self.data - self.data.max(axis=axis, keepdims=True)
    e = np.exp(z)
    s = e / e.sum(axis=axis, keepdims=True)
    out = Tensor(s, (self,), "softmax")

    def _backward():
        g = out.grad
        self.grad += s * (g - (g * s).sum(axis=axis, keepdims=True))

    out._backward = _backward
    return out
```

1. **Subtract the max.** Softmax doesn't change when a constant is added to a row, so `x − max` gives the same answer with every exponent ≤ 0. `[[1000, 1000]]` gives `[[0.5, 0.5]]`.
2. **`keepdims=True`** on the max, the sum and the backward's sum, so each row's number broadcasts back along `axis`. That makes `axis=0` and `axis=-1` work with the same code.
3. **The backward uses only `s` and `g`.** No intermediate arrays are kept. Check: if `g` is the same everywhere (we take `softmax(x).sum()`, which is always 1), `dx` is `[0, 0, 0]`.

**Cross-entropy.** With `logp = x − max − log(sum(exp(x − max)))` (log-softmax, computed without ever taking the log of a tiny number), the loss is the mean of `-logp[i, target[i]]`. Its gradient is the cleanest in deep learning: `(softmax − onehot) / N`.

```python
def cross_entropy(logits, targets):
    targets = np.asarray(targets)
    x = logits.data
    n = x.shape[0]
    z = x - x.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    rows = np.arange(n)
    out = Tensor(-logp[rows, targets].mean(), (logits,), "cross_entropy")

    def _backward():
        g = np.exp(logp)
        g[rows, targets] -= 1
        logits.grad += g / n * out.grad

    out._backward = _backward
    return out
```

4. **`logp[rows, targets]`** picks one entry per row: row `i`, column `targets[i]`. For logits `[[2.0, 1.0, 0.1]]` and target 0, softmax is `[0.659, 0.2424, 0.0986]` and the loss is `-ln 0.659 = 0.417`.
5. **`np.exp(logp) − onehot`.** `exp(logp)` is the softmax. Subtracting 1 at the target gives `[-0.341, 0.2424, 0.0986]`: push the right class up, the others down, in proportion to how wrong they are. Divide by `n` because the loss is a mean; multiply by `out.grad` for the chain rule (`test_cross_entropy_grad` scales the loss by 3 to check that).

<details><summary>Going deeper</summary>

- **Speed.** In NumPy the fused softmax is only a little faster: 2.0 ms vs 2.5 ms for forward + backward on (16, 128, 128), measured while other jobs were running. The bigger wins are memory and, for cross-entropy, never computing `log(0)`. On a GPU, fusing also saves the trips to memory between ops, which is where most of the time goes.
- **Why the loss is ln C for equal logits.** All C classes get probability 1/C, so `-ln(1/C) = ln C`. `test_cross_entropy_uniform` checks ln 10 = 2.3026.
</details>

> **Remember:** fuse softmax and cross-entropy: subtract the row max, keep one output array, and use the derived backwards `s * (g − sum(g·s))` and `(softmax − onehot) / N`. Composed versions spend memory, and composed cross-entropy turns a big logit gap into `inf`.

#### Trace it

For `x = [0, 0, ln 2]` (so `exp(x) = [1, 1, 2]`):

| quantity | value |
|---|---|
| `softmax(x)` | ? |
| cross-entropy, target 2 | ? |
| cross-entropy gradient, target 2 | ? |
| softmax backward with `g = [1, 0, 0]` | ? |

<details><summary>Answers</summary>

- softmax: `[0.25, 0.25, 0.5]`.
- loss: `-ln 0.5 = 0.6931`.
- gradient: `[0.25, 0.25, 0.5] − [0, 0, 1] = [0.25, 0.25, -0.5]`.
- `sum(g·s) = 0.25`; `dx = s * (g − 0.25) = [0.25 · 0.75, 0.25 · -0.25, 0.5 · -0.25] = [0.1875, -0.0625, -0.125]`.
</details>

#### Questions

1. Why is it fine that `m = x.data.max(...)` is a plain array, not part of the graph?
   <details><summary>Answer</summary>Softmax is unchanged by subtracting any constant per row, so the output doesn't depend on `m` at all: its true gradient contribution is zero. The fused backward never mentions it.</details>
2. A model is 99.9% sure of the wrong class. What is the gradient on the true class's logit (one row)?
   <details><summary>Answer</summary>About `p_true − 1`. If the wrong class has 0.999, the true class has at most 0.001, so the gradient is about −0.999: close to the largest push possible. It doesn't vanish when the model is confidently wrong.</details>
3. Each row of the softmax backward's result sums to 0. Why?
   <details><summary>Answer</summary>`Σ sᵢ(gᵢ − Σ gⱼsⱼ) = Σ sᵢgᵢ − (Σ sᵢ)(Σ gⱼsⱼ) = 0`, because `Σ sᵢ = 1`. Adding the same amount to every logit can't change the output, so the gradient has no component in that direction.</details>

#### Further reading

- [The Softmax function and its derivative (Eli Bendersky)](https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/): the full Jacobian derivation, the max-subtraction trick, and softmax with cross-entropy. ~20 min.
- [LogSumExp (Wikipedia)](https://en.wikipedia.org/wiki/LogSumExp): why `log(sum(exp(x)))` is computed as `max + log(sum(exp(x − max)))`. ~5 min.

---

## Step 8: attention and an MLP end to end

> **The big idea:** if each op's backward is right, any graph built from them is right: the acceptance tests check two real models with nothing new.

`test_causal_attention_head` builds one head from our ops: three matmuls with weights shared across a batch of 2, `swap_last`, a scale, a broadcast causal mask (4, 4) added to (2, 4, 4), softmax, another matmul, `** 2`, `sum`. That's 17 nodes. Every input's gradient matches the gradient check:

| input | shape | largest difference from the gradient check | test tolerance |
|---|---|---|---|
| `x` | (2, 4, 3) | 1.1e-8 | 1e-4 |
| `wq` | (3, 3) | 1.4e-8 | 1e-4 |
| `wk` | (3, 3) | 7.8e-9 | 1e-4 |
| `wv` | (3, 3) | 1.3e-8 | 1e-4 |

`test_mlp_learns` trains a 2 → 32 → 3 network (`tanh`, `cross_entropy`, step size 0.5) on 60 points whose class is how many of the two coordinates are positive (15 / 27 / 18 per class):

| step | 1 | 10 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|
| loss | 1.5608 | 0.5186 | 0.2819 | 0.1720 | 0.1049 | 0.0480 |

The test asks for under 0.1. A network that guessed 1/3 for every class would score ln 3 = 1.0986; the random starting weights do worse than that (1.5608) because they already make confident guesses, many of them wrong.

**What it tells you:** gradient checks prove each backward correct whatever the code looks like inside, and correct pieces compose. The MLP test adds one thing the gradient checks can't: the engine actually trains.

> **Remember:** nothing new here. The attention head exercises batched matmul, shared weights, a broadcast mask and softmax at once; all four gradients agree to about 1e-8.

#### Questions

1. Which steps' code does the mask `+ mask` exercise?
   <details><summary>Answer</summary>`__add__` with a plain (4, 4) array: it's wrapped as a Tensor and broadcast against (2, 4, 4), so `unbroadcast` (Step 1) sums its gradient over the batch. The gradient is thrown away, but it must not crash.</details>
2. Would `test_mlp_learns` notice if `backward` had no visited set?
   <details><summary>Answer</summary>No. We ran it: all acceptance tests pass without one, because no non-leaf node in these graphs is used twice. That's a gap in the tests (see the maintainer notes).</details>

---

## Running the benchmarks

```bash
make benchmark      # python3 benchmarks/bench.py
```

Apple M4 Pro, NumPy 2.5.5, default threads, 2026-12-08, **measured while other jobs were running** (Spotlight indexing and another test run). Two runs agreed within 3%. The Sprint 3 column runs the same attention step on `src/numpy_v2` from a scratch harness (it has no `relu` or `cross_entropy`, so no MLP rows):

```
op           shape                     fwd+bwd ms    Sprint 3 numpy_v2
attention    B16 T64 d64                     2.27         2.30
attention    B16 T64 d256                   10.36        10.74
attention    B16 T128 d512                  50.40        52.47
mlp          N1024 d64 C512                  6.71
mlp          N1024 d256 C512                19.43
mlp          N1024 d512 C4096              164.76
```

- **op / shape:** one attention head (`B` sequences of `T` tokens, width `d`) or one MLP layer pair (`N` rows, width `d`, hidden `4d`, `C` classes, with cross-entropy).
- **fwd+bwd ms:** the average of 5 runs of building the graph, the forward pass and `backward()`, after one warm-up. Random input setup is inside the timed function, so it's included.
- **Fixed vs machine-dependent:** the shapes are fixed; every time depends on the machine, its thread count and its load. Compare ratios.

**What this tells you (attention):** our engine and Sprint 3's are within about 4% of each other. The main difference is the fused softmax; both hand the matmuls to the same NumPy library.

**What this tells you (MLP):** the largest case is dominated by two big matmuls ((1024, 512) @ (512, 2048) and (1024, 2048) @ (2048, 4096)) and their backward products. The graph has only 7 nodes, so Python's bookkeeping is a few dozen calls; the time is spent inside NumPy.

#### Questions

1. The README quotes ~220 ms for B16 T128 d512 and ~600 ms for the large MLP. We measured 50 and 165 ms. Is something wrong?
   <details><summary>Answer</summary>No. The README's numbers were taken with NumPy 2.0 on 2 threads; ours used the default thread count on an M4 Pro. Both ratios (about 4×) point the same way. Only compare times taken on the same machine.</details>
2. Going from T64 d256 to T128 d512 makes attention about 5× slower. Where does that come from?
   <details><summary>Answer</summary>The projections `x @ wq` cost B·T·d² multiply-adds and `q @ kᵀ` costs B·T²·d: doubling both `T` and `d` makes each 8× more work. The measured 50.40 / 10.36 = 4.9× is less than 8×; larger matmuls usually run closer to the CPU's peak speed, so time grows slower than work.</details>

---

## Reference tables

"Without it" comes from running each failure.

### `unbroadcast`

| Step | Purpose | Without it |
|---|---|---|
| sum axis 0 while too many axes | undo added leading axes | (2, 3) gradient stays (2, 3) for a (3,) input: in-place add raises `ValueError` |
| sum size-1 axes, `keepdims=True` | undo stretched axes, keep the 1 | `test_size_one_axis`: (2, 3) returned for (2, 1) |
| leading axes first | `i` indexes the right axis | (4,2,3) → (2,1) gives `[[8, 8, 8]]`, shape (1, 3) |
| (shortcut: sum axis 0, reshape) | | square case: wrong values, no error |

### `backward`

| Step | Purpose | Without it |
|---|---|---|
| explicit stack | no recursion limit | recursive: `RecursionError` at 1,000 ops (default limit) |
| `visited` | each `_backward` once | `b + b`: a.grad 8, not 4; 2²⁰ paths for 20 doublings |
| seed `ones_like` | start the chain | every gradient 0 |
| `reversed(topo)` | outputs before inputs | `test_diamond`: 0.0, not 36.0 |

### Elementwise ops

| Step | Purpose | Without it |
|---|---|---|
| `* out.grad` | chain rule | `test_mul_broadcast`: -0.650 vs -0.783 |
| `unbroadcast` in `__mul__` | broadcast inputs and plain numbers | `shape () doesn't match the broadcast shape (3,)` |
| `out.data` in `exp`, `tanh` | reuse the forward | (recomputes, same values) |
| `(self.data > 0)` mask | relu passes gradient only where x > 0 | |

### `sum`

| Step | Purpose | Without it |
|---|---|---|
| `expand_dims(g, axis)` | put summed axes back as 1 | axis=1: `could not be broadcast together with shapes (2,3) (2,)` |
| skip when `keepdims` or `axis=None` | already the right rank | |
| `broadcast_to(g, self.shape)` | copy along summed axes | |

### `reshape` / `transpose`

| Step | Purpose | Without it |
|---|---|---|
| `reshape(self.shape)` | gradient back to input layout | |
| `transpose(np.argsort(axes))` | inverse permutation | same axes: (4,2,3) vs (2,3,4) `ValueError`; reshape: wrong values |

### `__matmul__`

| Step | Purpose | Without it |
|---|---|---|
| `dC @ swapaxes(B)`, `swapaxes(A) @ dC` | the matmul gradients | no transpose: core dimension mismatch |
| `swapaxes(-1, -2)`, not `.T` | batched transpose | `.T` on (4,3,5) gives (5,3,4) |
| `unbroadcast` both | shared weights sum over the batch | `shape (3,5) doesn't match the broadcast shape (4,3,5)` |

### `softmax` / `cross_entropy`

| Step | Purpose | Without it |
|---|---|---|
| subtract row max | no overflow | `[1000, 1000]` → `[nan, nan]` |
| `s * (g − sum(g·s))` | full softmax gradient | `s(1−s)g`: `test_softmax_grad` fails |
| log-softmax, not `log(softmax)` | no `log(0)` | logits `[0, 800]`: loss `inf`, gradient `nan` |
| `(softmax − onehot) / n * out.grad` | mean loss, chain rule | |

---

## Notes on the scaffold (for the maintainer)

- **No test catches a missing visited set in `backward`.** We ran the whole suite with `backward` minus its visited set: all 33 tests pass. Every shared node in the tests is a leaf (`x*x + x`, the diamond, the MLP), whose `_backward` does nothing. A test like `a = Tensor([1.0]); h = a * 3.0; (h * h).sum().backward()` would catch it: 36 without the set, 18 with it.
- **`test_deep_chain_runs` raises the recursion limit to 10,000 itself,** so a recursive topological sort passes. Under the default limit of 1,000 the same chain raises `RecursionError`. The test comment says "raise the limit, or go iterative", so this may be intended.
- **`TestBackward` can't pass until `__mul__` and `sum` are done,** though the README says to port `backward` first: `test_shared_node` uses `x * x` and `.sum()`. `+` alone is enough for a standalone check (`b = a + a; (b + b).backward()` → `a.grad = 4`).
- **README: "33 tests; the stubs fail all but a few".** With the stubs, all 33 fail (`errors=33`): every gradient check needs `backward`, and `test_mean` goes through the `sum` stub.
- **README timings** (~3 / ~220 / ~600 ms) were taken on NumPy 2.0 with 2 threads. With NumPy 2.5.5 and default threads we got 2.3 / 50.4 / 164.8 ms. The bench's attention rows match Sprint 3's `numpy_v2` within about 4%.
- **The fused-softmax requirement isn't tested.** A composed softmax (as in Sprint 3) passes every softmax test; only the docstring asks for one op. `test_softmax_is_stable` passes as long as the max is subtracted.
- **Thin margins:** none. The acceptance gradient check agrees to about 1.4e-8 against a 1e-4 tolerance; `test_mlp_learns` ends at 0.048 against a limit of 0.1.
- **Makefile uses `python3`,** not the repo's `.venv`. Fine if the active Python has NumPy.
