"""
Bit-exact integer simulation of a DORY graph (the frontend output, i.e. the input of the HW parser).

It gives the generated application its expected per-layer checksums: generated with
verbose_level="Check_all+Perf_final", the app prints OK / Failed for every layer on GVSoC or on the board.

    graph = <frontend>.onnx_manager(...).full_graph_parsing()
    x = write_input(graph, ref_dir, onnx_file)            # input.txt read by the C parser (model_dir=ref_dir)
    tensors = simulate(graph, x)
    hw_graph = <target>.HW_Parser.onnx_manager(deepcopy(graph), ...).full_graph_parsing()
    set_checksums(hw_graph, tensors)
    ... C parser, build, run ...
    assert not check_output(stdout, graph, tensors)       # [] = every layer bit-exact

Semantics follow the PULP kernels: integer accumulators; every requantization (conv/FC, add, pooling) is
round(k*acc / 2^d) + lambda (pulp_nn_requant, 64-bit product), then a clip to the output range; an average
pool sums its window (the 1/N is in its requant); Concat, Split and ChannelShuffle only move the integers (the
frontend checked that no requantization is needed). Tensors are CHW without batch.
"""
import json
import os

import numpy as np
import onnx
from numpy.lib.stride_tricks import sliding_window_view

from dory.Parsers.HW_node import HW_node


def _value(node, name: str) -> np.ndarray:
    return np.rint(np.asarray(node.__dict__[name]["value"], dtype=np.float64)).astype(np.int64)


def _weights_and_bias(node):
    weights = bias = None
    for name in node.constant_names:
        if "bias" in name.lower():
            bias = _value(node, name)
        elif np.ndim(node.__dict__[name]["value"]) > 1:
            weights = _value(node, name)
    return weights, (0 if bias is None else bias)


def _clip(y: np.ndarray, node) -> np.ndarray:
    # requant nodes carry the Quant's clip range; otherwise the full range of the output type
    if getattr(node, "min", None) is not None:
        return np.clip(y, node.min, node.max)
    bits = node.output_activation_bits
    if node.output_activation_type == "int":
        return np.clip(y, -2 ** (bits - 1), 2 ** (bits - 1) - 1)
    return np.clip(y, 0, 2 ** bits - 1)


def _windows(x: np.ndarray, node, pad_value: int = 0) -> np.ndarray:
    # (C, H_out, W_out, kh, kw); DORY pads are [top, left, bottom, right] like ONNX
    assert list(node.dilations) == [1, 1], f"{node.name}: dilations {node.dilations} not simulated"
    (kh, kw), (sh, sw), (pt, pl, pb, pr) = node.kernel_shape, node.strides, node.pads
    xp = np.pad(x, ((0, 0), (pt, pb), (pl, pr)), constant_values=pad_value)
    return sliding_window_view(xp, (kh, kw), axis=(1, 2))[:, ::sh, ::sw]


def _convolution(x, node):
    weights, bias = _weights_and_bias(node)
    win = _windows(x, node)
    C, H, W, kh, kw = win.shape
    G = node.group
    win = win.reshape(G, C // G, H, W, kh, kw)
    weights = weights.reshape(G, -1, C // G, kh, kw)
    y = np.einsum("gchwij,gocij->gohw", win, weights).reshape(-1, H, W)
    return y + np.reshape(bias, (-1, 1, 1))


def _fully_connected(x, node):
    weights, bias = _weights_and_bias(node)
    if not getattr(node, "transB", 1):
        weights = weights.T                              # -> (C_out, C_in)
    y = weights @ x.reshape(-1) + bias                   # ONNX Flatten: CHW order
    return y.reshape(-1, 1, 1)


def _fixed_point(acc, node, k, lam):
    # pulp_nn_requant: round(k * acc / 2^d) + lambda, the fixed-point multiplier of Jacob et al. 2018
    d = int(_value(node, "outshift"))
    return _clip(((k * acc + (1 << (d - 1))) >> d) + lam, node)


def _addition(x1, x2, node):
    a = (x1 * _value(node, "inmul1") + _value(node, "inadd1")) >> int(_value(node, "inshift1"))
    b = (x2 * _value(node, "inmul2") + _value(node, "inadd2")) >> int(_value(node, "inshift2"))
    return _fixed_point(a + b, node, _value(node, "outmul"), _value(node, "outadd"))


def _pooling(x, node):
    if node.op_type == "MaxPool":
        return _windows(x, node, pad_value=np.iinfo(np.int64).min).max(axis=(3, 4))
    if node.op_type == "GlobalAveragePool":
        return x.sum(axis=(1, 2), keepdims=True)
    if node.op_type == "AveragePool":
        return _windows(x, node).sum(axis=(3, 4))
    raise NotImplementedError(f"{node.name}/{node.op_type} is not simulated")


def simulate(graph, x: np.ndarray) -> dict:
    """Runs the graph on the integer input x (CHW); returns {tensor index: int64 CHW array}."""
    tensors = {graph[0].input_indexes[0]: np.asarray(x, dtype=np.int64)}
    pending = list(graph)
    while pending:
        node = next((n for n in pending if all(i in tensors for i in n.input_indexes)), None)
        if node is None:
            raise ValueError(f"unreachable nodes: {[n.name for n in pending]}")
        pending.remove(node)
        x = tensors[node.input_indexes[0]]
        if node.name == "Convolution":
            y = _convolution(x, node)
        elif node.name == "FullyConnected":
            y = _fully_connected(x, node)
        elif node.name == "BNRelu":
            y = _fixed_point(x, node, _value(node, "k").reshape(-1, 1, 1), _value(node, "l").reshape(-1, 1, 1))
        elif node.name == "Requant":
            y = _fixed_point(x, node, _value(node, "outmul"), _value(node, "outadd"))
        elif node.name == "Addition":
            y = _addition(x, tensors[node.input_indexes[1]], node)
        elif node.name == "Pooling":
            y = _pooling(x, node)
        elif node.name == "Concat":                       # data movement: same quantization, channel axis
            y = np.concatenate([tensors[i] for i in node.input_indexes], axis=0)
        elif node.name == "Split":
            y = x[node.start:node.end]
        elif node.name == "ChannelShuffle":               # output channel j*g + i = input channel i*C/g + j
            y = x.reshape(node.groups, -1, *x.shape[1:]).swapaxes(0, 1).reshape(x.shape)
        else:
            raise NotImplementedError(f"{node.name}/{node.op_type} is not simulated")
        tensors[node.output_index] = y
    return tensors


def _checksum(t: np.ndarray, bits: int, signed: bool) -> int:
    # what net_utils.c checksum() computes: the sum of the bytes of the HWC buffer
    hwc = np.moveaxis(t, 0, -1).ravel()
    data = HW_node._compress(hwc, bits, signed) if bits <= 8 else HW_node._to_uint8(hwc, bits)
    return int(data.astype(np.int64).sum())


def set_checksums(hw_graph, tensors: dict) -> None:
    """
    Expected input/output checksums of every HW layer, looked up by tensor index (branch-safe), and the share of zero
    values of its input (input_zero_fraction, for the latency model).
    """
    # the Copy layers of the PULP_L2 HW parser (Common/views.py) output new tensors, with the values of the copied one
    copied = {n.output_index: n.reference_output for n in hw_graph if hasattr(n, "reference_output")}
    values = lambda t: tensors[copied.get(t, t)]
    for node in hw_graph:
        x, y = values(node.input_indexes[0]), values(node.output_index)
        if hasattr(node, "input_channels_unpadded"):   # zero channels added by the HW parser (byte alignment)
            x = np.pad(x, ((0, node.input_channels - x.shape[0]), (0, 0), (0, 0)))
        node.check_sum_in = [_checksum(x, node.input_activation_bits, node.input_activation_type == "int")]
        # the share of zero inputs on this sample: a LUT lookup skips them (the latency model's activation sparsity)
        node.input_zero_fraction = float((x == 0).mean())
        node.check_sum_out = [_checksum(y, node.output_activation_bits, node.output_activation_type == "int")]


def check_output(stdout: str, graph, tensors: dict) -> list:
    """
    Failures in the output of an app generated with verbose_level="Check_all+Perf_final" (GVSoC or board):
    every checksum line that is not OK, and the printed final output if it differs from the simulation.
    An empty list means every layer is bit-exact.
    """
    lines = [line.strip() for line in stdout.splitlines()]
    checks = [line for line in lines if "Checksum" in line]
    failures = [line for line in checks if not line.endswith("Checksum OK")]
    if not checks:
        failures.append("no checksum in the output: was the app generated with Check_all?")
    if "Final output:" not in lines:
        return failures + ["no final output: the app did not complete"]
    printed = [int(v) for v in lines[lines.index("Final output:") + 1].split()]
    expected = np.moveaxis(tensors[graph[-1].output_index], 0, -1).ravel().tolist()   # HWC, as printed
    if printed != expected:
        failures.append(f"final output {printed} != simulated {expected}")
    return failures


def write_input(graph, directory: str, onnx_file: str = None, seed: int = 42) -> np.ndarray:
    """
    Network input (CHW integers); writes <directory>/input.txt in HWC order for the C parser.

    Uses the quantized test image that model_zoo embeds in the ONNX as metadata_props["input"]
    (NCHW, first image of the batch) when onnx_file has it, otherwise a seeded random input in the
    type of the first layer.
    """
    node = graph[0]
    shape = (node.input_channels, *node.input_dimensions)
    meta = {p.key: p.value for p in onnx.load(onnx_file).metadata_props} if onnx_file else {}
    if "input" in meta:
        x = np.rint(np.asarray(json.loads(meta["input"]), dtype=np.float64)).astype(np.int64)[0]
        assert x.shape == shape, f"embedded input {x.shape} does not match the network input {shape}"
    else:
        bits, signed = node.input_activation_bits, node.input_activation_type == "int"
        low, high = (-2 ** (bits - 1), 2 ** (bits - 1)) if signed else (0, 2 ** bits)
        x = np.random.default_rng(seed).integers(low, high, size=shape)
    os.makedirs(directory, exist_ok=True)
    np.savetxt(os.path.join(directory, "input.txt"), np.moveaxis(x, 0, -1).reshape(-1), fmt="%d")
    return x
