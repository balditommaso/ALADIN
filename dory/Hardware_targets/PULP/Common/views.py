"""
Concat, Split and ChannelShuffle without spare buffers (PULP_L2): where every tensor lives, as a channel range
of a buffer.

Placement, as constraints between tensors:
- a Split output lives inside its input, at its first channel;
- a Concat input lives inside the Concat output, at its channel offset (the producer writes it straight there);
- a ChannelShuffle output lives exactly over its input: the shuffle runs in place (whole pixels are loaded into L1
  before any is written back, and a shuffle never moves data to another pixel).
They are solved together (union-find with channel offsets): a Concat may thus land in a buffer where one of its
inputs already lives, e.g. ShuffleNetV2's stride-1 unit, where the untouched half of the split stays in place and
the branch's output is written over the other half, which is dead by then: the whole unit runs in one buffer.

Values, checked on the result: each executed layer writes its output's channel range of its buffer; those values
live from that layer to the last layer reading them, per channel range. Two writes may share bytes only at
different times; the one exception is an in-place shuffle, which overwrites, in the same layer, values it reads.

When the constraints contradict each other (a tensor at two offsets of one buffer) or the values collide, a
fallback is taken and everything is solved again: the shuffle runs out of place, or the Concat input that put two
values on the same bytes gets a copy (an executed Copy layer, right where the Concat was).

    graph, views = resolve_views(dory_graph)    # executed layers (ChannelShuffle, Copy included), in order
    views[t]                                    # View of every tensor around a Concat/Split/ChannelShuffle

Concat and Split leave the graph: they take no time, and every layer after them in the order still comes after
their producers.
"""
from copy import deepcopy
from dataclasses import dataclass

DATA_MOVEMENT_LAYERS = ("ChannelShuffle", "Copy")      # the executed ones: no kernel, no weights



@dataclass(frozen=True)
class View:
    root: str               
    offset: int             
    channels: int
    root_channels: int
    pixels: int             
    bits: int

    @property
    def offset_byte(self) -> int:
        return self.offset * self.bits // 8

    @property
    def channels_byte(self) -> int:
        return self.channels * self.bits // 8

    @property
    def stride_c_byte(self) -> int:
        """Bytes from a pixel to the next one (the root's pixel): the layers' x/y_stride_c_byte."""
        return self.root_channels * self.bits // 8

    @property
    def root_size_byte(self) -> int:
        return self.pixels * self.stride_c_byte

    @property
    def strided(self) -> bool:
        return self.channels != self.root_channels


def network_input(graph) -> str:
    """
    The tensor read by the graph but produced by none of its nodes.
    """
    produced = {n.output_index for n in graph}
    inputs = {t for n in graph for t in n.input_indexes if t not in produced}
    assert len(inputs) == 1, f"one network input expected, found {sorted(inputs)}"
    return inputs.pop()


def network_output(graph) -> str:
    """
    The tensor produced by the graph and read by none of its nodes.
    """
    read = {t for n in graph for t in n.input_indexes}
    outputs = [n.output_index for n in graph if n.output_index not in read]
    assert len(outputs) == 1, f"one network output expected, found {outputs}"
    return outputs[0]


def resolve_views(graph, copies=(), out_of_place=()) -> tuple:
    """
    (executed graph, {tensor: View}) for a DORY graph in execution order. Raises NotImplementedError for what no
    placement covers: the network input split, the network output inside a buffer, channel ranges that do not
    start and end on whole bytes. copies ((Concat output, input position) pairs) and out_of_place (ChannelShuffle
    outputs) force fallbacks, e.g. for tests.
    """
    copies, out_of_place = set(copies), set(out_of_place)
    while True:
        try:
            placed = _Placement(graph, copies, out_of_place)
        except _Contradiction as c:         # a tensor at two offsets of one buffer: copy it into the Concat
            assert c.input not in copies
            copies.add(c.input)
            continue
        
        fallback = placed.collision()
        if fallback is None:
            return placed.executed, placed.views
        
        kind, tensors = fallback
        decided = out_of_place if kind == "out of place" else copies
        assert not tensors & decided, f"fallback {kind} {tensors} taken already"
        decided |= tensors



class _Contradiction(Exception):
    def __init__(self, concat_input=None):
        self.input = concat_input           # (Concat output, input position)



class _Placement:
    def __init__(self, graph, copies: set, out_of_place: set):
        self.source, sink = network_input(graph), network_output(graph)
        self.out_of_place = out_of_place
        self.parent = {}                # union-find: tensor -> (tensor it lives in, its first channel there)
        self.geometry = {}              # tensor -> (channels, pixels, bits)
        self.sources = {}               # tensor -> {(executed layer, tensors it is seen through)}: the values of
        #                                 that layer's write, in the channels all those tensors share
        #                                 (a Concat holds of a Split's input only the Split's channels)
        self.aliases = {}               # Concat output -> positions of its inputs that were placed before
        self.executed = []
        for node in graph:
            if node.name == "Split":    # (the network input is never in self.geometry: it has no buffer)
                whole = node.input_indexes[0]
                if whole == self.source:    # L2_input_h is sized and checked as the first layer's whole input
                    raise NotImplementedError(f"{node.name} {node.output_index}: the network input cannot be split")
                
                self._shape(whole, node.input_channels, node, "input")
                self._shape(node.output_index, node.end - node.start, node, "output")
                self._union(node.output_index, whole, node.start)
                self.sources[node.output_index] = {
                    (w, via + (node.output_index,)) for w, via in self.sources.get(whole, ())
                }
            elif node.name == "Concat":
                self._shape(node.output_index, node.output_channels, node, "output")
                self.aliases[node.output_index] = []
                self.sources[node.output_index] = set()
                offset = 0
                for position, (t, channels) in enumerate(zip(node.input_indexes, node.channels)):
                    if t == self.source or (node.output_index, position) in copies:
                        t = self._copy(node, position, int(channels))
                    
                    self._shape(t, channels, node, "output")    # the inputs share the output's quantization
                    if t in self.parent or any(p[0] == t for p in self.parent.values()):
                        self.aliases[node.output_index].append(position)
                    
                    try:
                        self._union(t, node.output_index, offset)
                    except _Contradiction:
                        raise _Contradiction((node.output_index, position)) from None
                    
                    self.sources[node.output_index] |= {(w, via + (t,)) for w, via in self.sources.get(t, ())}
                    
                    offset += int(channels)
                assert offset == node.output_channels, f"{node.name}: {node.channels} != {node.output_channels}"
            else:
                # in place unless decided otherwise, or on the network input (L2_input_h, outside the buffers)
                if node.name == "ChannelShuffle" and node.input_indexes[0] != self.source:
                    self._shape(node.input_indexes[0], node.input_channels, node, "input")
                    self._shape(node.output_index, node.output_channels, node, "output")
                    if node.output_index not in out_of_place:
                        self._union(node.output_index, node.input_indexes[0], 0)
                
                self._execute(node)
        
        self.views = self._views()
        if sink in self.views:      # network.c copies out and prints the last layer's own, contiguous output
            raise NotImplementedError("the network output must be a layer's own output, not a concat or a split")


    def _execute(self, node):
        self.sources[node.output_index] = {(len(self.executed), ())}
        self.executed.append(node)


    def _copy(self, concat, position, channels):
        """
        An executed Copy of a Concat input, where the Concat is in the order; its output goes into the Concat.
        """
        t = concat.input_indexes[position]
        node = deepcopy(concat)
        del node.channels
        node.name = node.op_type = "Copy"
        node.input_indexes, node.output_index = [t], f"{t}_copy_{concat.output_index}_{position}"
        node.input_channels = node.output_channels = channels
        node.reference_output = t       # its values: integer_reference.set_checksums
        self._execute(node)
        return node.output_index


    def _shape(self, t, channels, node, side):
        dims = node.input_dimensions if side == "input" else node.output_dimensions
        bits = node.input_activation_bits if side == "input" else node.output_activation_bits
        g = (int(channels), int(dims[0]) * int(dims[1]), int(bits))
        assert self.geometry.setdefault(t, g) == g, f"{node.name}: tensor {t} seen as {self.geometry[t]} and {g}"

    def _find(self, t):
        offset = 0
        while t in self.parent:
            t, step = self.parent[t]
            offset += step
            
        return t, offset


    def _union(self, t, holder, offset):
        """
        t lives `offset` channels into holder.
        """
        rt, ot = self._find(t)
        rh, oh = self._find(holder)
        if rt == rh:
            if ot != oh + offset:
                raise _Contradiction()
            
            return
        
        self.parent[rt] = (rh, oh + offset - ot)


    def _views(self) -> dict:
        members = {}
        for t in self.geometry:
            rep, offset = self._find(t)
            members.setdefault(rep, []).append((t, offset))
        
        views = {}
        for rep, tensors in members.items():
            low = min(o for _, o in tensors)
            high = max(o + self.geometry[t][0] for t, o in tensors)
            pixels, bits = self.geometry[rep][1:]
            assert all(self.geometry[t][1:] == (pixels, bits) for t, _ in tensors), f"buffer {rep}: mixed shapes"
            whole = [t for t, o in tensors if o == low and self.geometry[t][0] == high - low]
            root = whole[0] if whole else f"buffer {rep}"
            for t, o in tensors + ([] if whole else [(root, low)]):
                channels = self.geometry[t][0] if t in self.geometry else high - low
                view = View(root, o - low, channels, high - low, pixels, bits)
                if (view.offset * bits) % 8 or (channels * bits) % 8:
                    raise NotImplementedError(f"tensor {t}: channels [{view.offset}, {view.offset + channels}) at "
                                              f"{bits} bits do not start and end on whole bytes inside {root}")
                
                views[t] = view
        
        return views


    def _range(self, t):
        v = self.views.get(t)
        return (v.root, v.offset, v.offset + v.channels) if v else (t, 0, float("inf"))


    def collision(self):
        """
        None if no two writes hold bytes at the same time, else the fallback for the first collision found:
        ("out of place", {shuffle output}) or ("copy", {(Concat output, input position) that brought the second
        write there}).
        """
        writes = [self._range(n.output_index) for n in self.executed]
        # cut every buffer at every boundary of a tensor in it: the values of a write live per piece
        cuts = {}
        for root, start, end in [self._range(t) for t in self.views] + writes:
            cuts.setdefault(root, set()).update({start, end})
        
        pieces = lambda root, start, end: [
            (a, b) for a, b in zip(sorted(cuts[root]), sorted(cuts[root])[1:])
                            if start <= a and b <= end
        ]
        last = {}                           # (write, piece) -> last layer reading it
        for w, (root, start, end) in enumerate(writes):
            for piece in pieces(root, start, end):
                last[w, piece] = w
                
        readers = [(j, t) for j, n in enumerate(self.executed) for t in n.input_indexes]
        readers.append((len(self.executed), self.executed[-1].output_index))       # the network output
        for j, t in readers:
            for w, via in self.sources.get(t, ()):
                ranges = [self._range(v) for v in (t,) + via] + [writes[w]]
                if len({r[0] for r in ranges}) > 1:
                    continue
                
                start, end = max(r[1] for r in ranges), min(r[2] for r in ranges)
                for piece in pieces(*writes[w]):
                    if start <= piece[0] and piece[1] <= end:
                        last[w, piece] = max(last[w, piece], j)
        
        for (a, piece), end_a in sorted(last.items()):
            for b in range(a + 1, min(end_a, len(self.executed) - 1) + 1):
                if writes[b][0] != writes[a][0] or (b, piece) not in last:
                    continue
                
                shuffle = self.executed[b]
                in_place = shuffle.name == "ChannelShuffle" and shuffle.output_index not in self.out_of_place
                if end_a == b and in_place:
                    continue                # the shuffle reads these values and overwrites them, in place
                
                if in_place and a in {w for w, _ in self.sources.get(shuffle.input_indexes[0], ())}:
                    return "out of place", {shuffle.output_index}   # its input is still read after it
                
                # the Concats over these bytes that joined a buffer through an input placed before
                culprits = {
                    (c, p) for c, positions in self.aliases.items() 
                            for p in positions
                            if self._range(c)[0] == writes[b][0]
                            and self._range(c)[1] <= piece[0] 
                            and piece[1] <= self._range(c)[2]
                }
                if not culprits:
                    raise NotImplementedError(
                        f"layers {a} ({self.executed[a].name}) and {b} ({self.executed[b].name}) write the same bytes "
                        f"of {writes[a][0]} while layer {a}'s values are still read (up to layer {end_a})")
                    
                return "copy", culprits
            
        return None
