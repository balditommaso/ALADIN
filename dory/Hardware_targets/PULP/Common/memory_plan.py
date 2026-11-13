"""
Static L2 activation memory plan: where every activation tensor lives in the L2 activation buffer, decided when
the application is generated instead of while it runs.

A tensor lives from the layer that produces it to the last layer that reads it (both included: a layer reads its
inputs while it writes its output). Tensors alive at the same time get disjoint bytes; once a tensor is dead its
bytes are reused. The network input is not in the buffer (it is its own array, L2_input_h); the network output
stays alive until the end (network.c copies it out after the last layer).

With channel views (views.py: Concat / Split without copies) the plan places buffers, i.e. the roots: a root lives
from the first layer that writes a part of it to the last layer that reads a view of it, and a view's address is
its root's plus the view's offset (MemoryPlan.address). Over-approximating a root's lifetime this way is safe;
what happens inside a root (tensors on the same bytes at different times, an in-place shuffle) is checked by the
placement itself (views.py), the plan only keeps roots alive at the same time apart.

Placement: greedy, each tensor at the lowest offset (aligned to ALIGN bytes) free during its whole lifetime, in a
few orders (ORDERS); the smallest buffer wins. It cannot go below the bytes alive at the fullest layer
(lower_bound). check() verifies a plan independently of how it was made.

    plan = plan_activations(hw_graph)       # MemoryPlan: offsets, size, lifetimes
    check(plan)                             # raises if two tensors alive together share bytes
"""
from dataclasses import dataclass, field

ALIGN = 4           # every tensor on a 32-bit boundary: the kernels and the DMA move words


@dataclass(frozen=True)
class Tensor:
    index: str          # DORY tensor id: the output_index of the producing node
    size: int           # bytes
    first: int          # index of the producing layer
    last: int           # index of the last layer reading it; len(graph) for the network output


@dataclass
class MemoryPlan:
    tensors: dict = field(default_factory=dict)     # index -> Tensor
    offsets: dict = field(default_factory=dict)     # index -> byte offset in the buffer
    size: int = 0                                    # bytes of the buffer
    views: dict = field(default_factory=dict)       # tensor -> views.View: tensors inside another one's buffer

    def address(self, t: str) -> int:
        """Byte offset in the buffer of tensor t, a buffer or a view inside one; -1 if not in it (network input)."""
        view = self.views.get(t)
        if view is not None:
            return self.offsets[view.root] + view.offset_byte
        return self.offsets.get(t, -1)

    def alive(self, layer: int) -> list:
        """The tensors in the buffer while `layer` runs."""
        return [t for t in self.tensors.values() if t.first <= layer <= t.last]

    def lower_bound(self) -> int:
        """No plan can be smaller: the (aligned) bytes alive at the fullest layer."""
        last = max(t.last for t in self.tensors.values())
        return max(sum(_aligned(t.size) for t in self.alive(i)) for i in range(last + 1))

    def peak_layer(self) -> int:
        """The layer with the most bytes alive (where the buffer is fullest)."""
        last = max(t.last for t in self.tensors.values())
        return max(range(last + 1), key=lambda i: sum(t.size for t in self.alive(i)))

    def describe(self, layer: int, graph) -> str:
        names = {n.output_index: f"{n.name}{i} output" for i, n in enumerate(graph)}
        return ", ".join(f"{names.get(t.index, f'concat {t.index}')} {t.size} B"
                         for t in sorted(self.alive(layer), key=lambda t: -t.size))


def _aligned(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def _overlap(a: Tensor, b: Tensor) -> bool:
    return a.first <= b.last and b.first <= a.last


def lifetimes(graph, views: dict = None) -> dict:
    """
    index -> Tensor for every buffer of the graph (in execution order): each layer output, except those inside a
    view's root (views.py), and each root. A root lives from the first layer writing any part of it to the last
    layer reading any view of it; it is a layer output (sized by the tiler) or a Concat output (sized by its view).
    """
    views = views or {}
    root = lambda t: views[t].root if t in views else t
    written, read = {}, {}
    for i, node in enumerate(graph):
        written.setdefault(root(node.output_index), []).append(i)
        for t in node.input_indexes:
            read.setdefault(root(t), []).append(i)
    sizes = {node.output_index: int(node.tiling_dimensions["L2"]["output_activation_memory"]) for node in graph}
    output = root(graph[-1].output_index)
    tensors = {}
    for r, writers in written.items():
        last = len(graph) if r == output else max(read.get(r, []) + writers)
        size = sizes[r] if r in sizes else views[r].root_size_byte
        tensors[r] = Tensor(r, size, min(writers), last)
    return tensors


# placement orders tried (the smallest buffer wins): one greedy order can fragment the buffer where another does not
ORDERS = {
    "largest first": lambda t: (-t.size, t.first),
    "earliest first": lambda t: (t.first, -t.size),
    "longest-lived first": lambda t: (-(t.last - t.first), -t.size),
    "largest size x lifetime first": lambda t: (-t.size * (t.last - t.first + 1), t.first),
}


def _place(tensors: dict, order) -> MemoryPlan:
    plan = MemoryPlan(tensors=tensors)
    for t in sorted(tensors.values(), key=order):
        busy = sorted((plan.offsets[o.index], plan.offsets[o.index] + o.size)
                      for o in tensors.values() if o.index in plan.offsets and _overlap(t, o))
        offset = 0
        for start, end in busy:                     # lowest gap that holds t
            if offset + t.size <= start:
                break
            offset = max(offset, _aligned(end))
        plan.offsets[t.index] = offset
        plan.size = max(plan.size, offset + t.size)
    plan.size = _aligned(plan.size)
    return plan


def plan_activations(graph, views: dict = None) -> MemoryPlan:
    tensors = lifetimes(graph, views)
    plan = min((_place(tensors, order) for order in ORDERS.values()), key=lambda p: p.size)
    plan.views = dict(views or {})
    check(plan)
    return plan


def check(plan: MemoryPlan) -> None:
    """Every tensor aligned and inside the buffer; no two tensors alive at the same time share a byte."""
    items = list(plan.tensors.values())
    for t in items:
        off = plan.offsets[t.index]
        assert off % ALIGN == 0 and 0 <= off and off + t.size <= plan.size, f"tensor {t.index} at {off}: misplaced"
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if _overlap(a, b):
                oa, ob = plan.offsets[a.index], plan.offsets[b.index]
                assert oa + a.size <= ob or ob + b.size <= oa, \
                    f"tensors {a.index} and {b.index} are alive together (layers {max(a.first, b.first)}-" \
                    f"{min(a.last, b.last)}) and share bytes [{max(oa, ob)}, {min(oa + a.size, ob + b.size)})"
    for t, view in plan.views.items():      # a view's last pixel ends inside its root
        assert view.root in plan.tensors, f"view {t}: root {view.root} has no place in the plan"
        end = view.offset_byte + (view.pixels - 1) * view.stride_c_byte + view.channels_byte
        assert end <= plan.tensors[view.root].size, f"view {t} ends at byte {end} of root {view.root}, outside it"
