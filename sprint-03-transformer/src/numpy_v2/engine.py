"""NumPy engine v2 (batch axis, configurable dtype — see benchmarks/train_v2.py). Original: the same reverse-mode autograd as src/scalar/engine.py, but each
node holds a whole array of numbers instead of one scalar.

Why this exists
---------------
The scalar engine (Value) does one Python operation per number. A single
training step builds hundreds of thousands of Value objects, and Python
pays the cost of creating each one. This engine keeps the exact same
autograd idea — every op records its parents and a _backward closure, and
backward() walks the graph in reverse topological order — but the numbers
live in NumPy arrays, so one call does a whole layer's math in compiled
C code. That is the entire speedup: same math, same gradients, far fewer
Python operations. NumPy also spreads big matrix work across cores, so
the other cores get used without any parallel code.

How to read it next to src/scalar/engine.py
--------------------------------------
- Tensor is Value, with `data` an np.ndarray (float64) instead of a float.
- Every op has the same shape: compute the forward array, build the
  output Tensor with the parents recorded, and install a _backward
  closure that pushes the output grad back to the parents.
- backward() is the same iterative topo sort with the visited set (the
  Step 0 fix from the scalar engine), seeded with ones.
- mean() is built from sum() and division, so its backward comes free.
- The one new idea is broadcasting: a (d,) bias added to a (T, d) array
  is one add, and its backward has to add up the grad over the rows it
  was copied across. _unbroadcast does that summing.

What it does NOT do: no GPU, no fancy indexing beyond what the
transformer needs. Matmul and the model accept an optional leading batch
axis: (T, d) or (B, T, d). That keeps the
backward rules short enough to verify by gradcheck, which the tests do
for every op.
"""

import numpy as np
from typing import List, Optional, Sequence, Tuple, Union

# Array dtype for every Tensor. float64 by default so the gradcheck tests
# stay exact; training sets float32 via set_dtype() (≈2x faster BLAS on
# Apple Silicon, half the memory).
DTYPE = np.float64


def set_dtype(dtype: type) -> None:  # e.g. np.float32
    """Set the dtype new Tensors are created with (call before building
    the model)."""
    global DTYPE
    DTYPE = np.dtype(dtype).type


def _as_tensor(x: Union["Tensor", np.ndarray, float]) -> "Tensor":
    """Wrap a plain number or array as a leaf Tensor (no parents)."""
    if isinstance(x, Tensor):
        return x
    return Tensor(np.asarray(x, dtype=DTYPE))


def _unbroadcast(
    grad: np.ndarray,  # gradient in the broadcast output's shape
    shape: Tuple[int, ...],  # the input's original shape
) -> np.ndarray:  # grad summed down to `shape`
    """Sum `grad` down to `shape`, undoing NumPy broadcasting.

    grad is the gradient of a broadcast result; shape is the shape of
    one operand. Axes that were broadcast (the operand had size 1, or
    the operand had fewer dimensions) get summed away.
    """
    extra = grad.ndim - len(shape)
    if extra > 0:
        grad = grad.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, s in enumerate(shape) if s == 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad.reshape(shape)


def concat(
    tensors: Sequence["Tensor"],  # same shape except along `axis`
    axis: int = 0,
) -> "Tensor":
    """Join Tensors along `axis` (the array version of list extend)."""
    data = np.concatenate([t.data for t in tensors], axis=axis)
    out = Tensor(data, tuple(tensors), "concat")

    def _backward() -> None:  # adds this op's share to the inputs' .grad
        sizes = [t.data.shape[axis] for t in tensors]
        idx = np.cumsum([0] + sizes)
        for t, (a, b) in zip(tensors, zip(idx[:-1], idx[1:])):
            sl = [slice(None)] * out.data.ndim
            sl[axis] = slice(a, b)
            t.grad += out.grad[tuple(sl)]

    out._backward = _backward
    return out


def dropout(
    x: "Tensor",  # any shape
    p: float = 0.1,  # fraction zeroed
    training: bool = True,  # False = identity
) -> "Tensor":  # same shape
    """Dropout: randomly zero a fraction `p` of the entries, training only.

    YOUR IMPLEMENTATION. The contract (see tests/test_numpy_dropout.py):
    - If not training, or p == 0: return x unchanged (no mask, no scale).
    - If training and p > 0: build a mask the same shape as x.data,
      1 with probability (1 - p) and 0 with probability p. Return a new
      Tensor whose data is x.data * mask / (1 - p) — the / (1 - p) keeps
      the expected value the same, so the next layer sees the same
      average magnitude it saw without dropout.
    - Backward: the gradient flows through the same mask and the same
      1 / (1 - p) scale, so dropped entries get zero gradient and kept
      entries get the scaled gradient. Record x as the parent (the mask
      itself is not a Tensor — it is a plain array, not part of the graph).

    The Transformer only calls this when the dropout rate is > 0 (see
    src/numpy/transformer.py Block), so a model with dropout=0 never
    reaches this function — it is ignored until you set a rate.
    """
    if not training or p == 0:
        return x
    mask = (np.random.rand(*x.data.shape) > p).astype(x.data.dtype)
    out = Tensor(x.data * mask / (1 - p), (x,), "dropout")

    def _backward() -> None:  # adds this op's share to the inputs' .grad
        x.grad += out.grad * mask / (1 - p)

    out._backward = _backward
    return out


class Tensor:
    """One array in a computational graph.

    `data` is the array. `grad` is dL/d(self) for whatever scalar loss L
    backward() was last called on — it starts at zeros and is filled in
    by backward(). `_prev` / `_op` / `_backward` are the graph structure,
    exactly as in src/scalar/engine.py.
    """

    def __init__(
        self,
        data: Union[np.ndarray, float, Sequence[float]],
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data = np.asarray(data, dtype=DTYPE)
        self.grad = np.zeros_like(self.data)
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None
        self.label = label

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    # ---- binary ops: forward array + parents + local backward rule ----

    def __add__(self, other: Union["Tensor", np.ndarray, float]) -> "Tensor":  # broadcasts like NumPy
        other = _as_tensor(other)
        out = Tensor(self.data + other.data, (self, other), "add")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: Union["Tensor", np.ndarray, float]) -> "Tensor":  # broadcasts like NumPy
        return self.__add__(other)

    def __mul__(self, other: Union["Tensor", np.ndarray, float]) -> "Tensor":  # broadcasts like NumPy
        other = _as_tensor(other)
        out = Tensor(self.data * other.data, (self, other), "mul")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.data.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: Union["Tensor", np.ndarray, float]) -> "Tensor":  # broadcasts like NumPy
        return self.__mul__(other)

    def __neg__(self) -> "Tensor":
        out = Tensor(-self.data, (self,), "neg")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += -out.grad

        out._backward = _backward
        return out

    def __sub__(self, other: Union["Tensor", np.ndarray, float]) -> "Tensor":  # broadcasts like NumPy
        other = _as_tensor(other)
        out = Tensor(self.data - other.data, (self, other), "sub")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(-out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __rsub__(self, other: Union["Tensor", np.ndarray, float]) -> "Tensor":  # broadcasts like NumPy
        return _as_tensor(other).__sub__(self)

    def __truediv__(self, other: Union["Tensor", np.ndarray, float]) -> "Tensor":  # broadcasts like NumPy
        other = _as_tensor(other)
        out = Tensor(self.data / other.data, (self, other), "div")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += _unbroadcast(out.grad / other.data, self.data.shape)
            other.grad += _unbroadcast(
                -out.grad * self.data / other.data**2, other.data.shape
            )

        out._backward = _backward
        return out

    def __rtruediv__(self, other: Union["Tensor", np.ndarray, float]) -> "Tensor":  # broadcasts like NumPy
        return _as_tensor(other).__truediv__(self)

    def __matmul__(self, other: "Tensor") -> "Tensor":  # (..., m, k) @ (..., k, n) -> (..., m, n)
        """Matrix multiply: (..., m, k) @ (..., k, n) -> (..., m, n).

        Leading (batch) axes broadcast like np.matmul. Backward swaps the
        last two axes (not .T, which reverses every axis) and sums the
        grad over any batch axes an operand was broadcast across — e.g.
        a (d, n) weight used by a (B, T, d) input gets its grad summed
        over B.
        """
        other = _as_tensor(other)
        out = Tensor(self.data @ other.data, (self, other), "matmul")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += _unbroadcast(
                out.grad @ np.swapaxes(other.data, -1, -2), self.data.shape
            )
            other.grad += _unbroadcast(
                np.swapaxes(self.data, -1, -2) @ out.grad, other.data.shape
            )

        out._backward = _backward
        return out

    def __pow__(self, other: float) -> "Tensor":  # plain-number exponent
        # other is a plain number (the transformer uses 2, 3, and 0.5)
        out = Tensor(self.data**other, (self,), "pow")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += other * self.data ** (other - 1) * out.grad

        out._backward = _backward
        return out

    # ---- unary ops ----

    def tanh(self) -> "Tensor":  # same shape
        y = np.tanh(self.data)
        out = Tensor(y, (self,), "tanh")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += (1 - y**2) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> "Tensor":  # same shape
        y = np.exp(self.data)
        out = Tensor(y, (self,), "exp")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += y * out.grad

        out._backward = _backward
        return out

    def log(self) -> "Tensor":  # same shape
        y = np.log(self.data)
        out = Tensor(y, (self,), "log")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    # ---- reductions / shape ops ----

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":  # None = every element
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            g = out.grad
            if axis is None:
                self.grad += np.broadcast_to(g, self.data.shape)
            else:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                axes = tuple(a if a >= 0 else a + self.data.ndim for a in axes)
                if keepdims:
                    self.grad += np.broadcast_to(g, self.data.shape)
                else:
                    shape = list(self.data.shape)
                    for a in axes:
                        shape[a] = 1
                    self.grad += np.broadcast_to(g.reshape(shape), self.data.shape)

        out._backward = _backward
        return out

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        """mean = sum / N, composed from sum and division."""
        if axis is None:
            n = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            n = 1
            for a in axes:
                n *= self.data.shape[a]
        return self.sum(axis=axis, keepdims=keepdims) / n

    def mT(self) -> "Tensor":  # (..., m, n) -> (..., n, m)
        """Swap the last two axes (matrix transpose of each batch item)."""
        axes = list(range(self.data.ndim))
        axes[-1], axes[-2] = axes[-2], axes[-1]
        return self.transpose(*axes)

    def transpose(self, *axes: int) -> "Tensor":  # no args = reverse the axes
        """No args: reverse the axes (for 2D this swaps rows and columns)."""
        if not axes:
            axes = tuple(reversed(range(self.data.ndim)))
        out = Tensor(self.data.transpose(*axes), (self,), "transpose")
        inv = tuple(np.argsort(axes))

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += out.grad.transpose(*inv)

        out._backward = _backward
        return out

    def reshape(self, *shape: int) -> "Tensor":
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    def __getitem__(self, key) -> "Tensor":  # int, slice, or index array, like NumPy
        """Row lookup, slicing, or fancy indexing.

        Backward scatters the output grad back into the parent's shape
        with np.add.at, so repeated indices accumulate (the same row used
        twice gets both gradients — exactly like the scalar engine, where
        the same Value appears twice and its grad is added twice).
        """
        out = Tensor(self.data[key], (self,), "getitem")

        def _backward() -> None:  # adds this op's share to the inputs' .grad
            g = np.zeros_like(self.data)
            np.add.at(g, key, out.grad)
            self.grad += g

        out._backward = _backward
        return out

    # ---- the sweep (mirrors Value.backward) ----

    def backward(self) -> None:  # fills .grad on every Tensor in the graph
        """Reverse-mode differentiation over the graph ending at this node.

        Zero every grad in the graph, set this node's grad to ones, then
        walk nodes in reverse topological order calling each _backward
        closure. Iterative topo sort with a visited set, same as the
        scalar engine's Step 0 fix.
        """
        topo = []
        worklist = [(self, False)]
        visited = set()

        while worklist:
            node, processed = worklist.pop()
            if not processed:
                if node in visited:
                    continue
                visited.add(node)
                node.grad = np.zeros_like(node.data)
                parents = node._prev
                worklist.append((node, True))
                if parents:
                    worklist.extend((x, False) for x in parents)
            else:
                topo.append(node)

        topo.reverse()

        self.grad = np.ones_like(self.data)
        for node in topo:
            node._backward()

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape})"
