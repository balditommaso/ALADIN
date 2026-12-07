"""
Synthetic QONNX benchmark networks for the kernel characterization (scripts/characterize.py --kernels): chains of
layers with chosen shapes, precisions and implementations, in the form of model_zoo's Brevitas exports (Quant in the
QONNX domain, opset 11: an 8-bit signed input, narrow signed weights, a 32-bit bias at scale s_x s_w, ReLU, an unsigned
output Quant). Random weights and scales: they are timed, not evaluated. None of them is an evaluation network.
"""
import numpy as np
import onnx
from onnx import TensorProto, helper

QUANT = "qonnx.custom_op.general"

# (name, input C x H x W, layers): conv (c_out, k, stride, groups, w_bits, y_bits, implementation[, zero fraction of
# the weights]; groups 0: depthwise),
# residual (c_out, w_bits, y_bits: two 1x1 convs added), pool (k, stride), rpool (a global max pool requantized to
# 8 bits: DORY's RequantPooling), fc (n_out, w_bits)
NETWORKS = [
    ("kb_im2col_8bit", (3, 32, 32), [("conv", 16, 3, 1, 1, 8, 8, "default"), ("conv", 32, 3, 2, 1, 8, 8, "default"),
                                     ("conv", 32, 3, 1, 0, 8, 8, "default"), ("conv", 64, 1, 1, 1, 8, 8, "default"),
                                     ("conv", 64, 3, 2, 0, 8, 8, "default"), ("conv", 96, 1, 1, 1, 8, 8, "default"),
                                     ("conv", 48, 3, 1, 1, 8, 8, "default"), ("pool", 2, 2), ("fc", 10, 8)]),
    ("kb_im2col_4bit", (3, 32, 32), [("conv", 16, 3, 1, 1, 4, 4, "default"), ("conv", 32, 3, 2, 1, 4, 4, "default"),
                                     ("conv", 32, 3, 1, 0, 4, 4, "default"), ("conv", 64, 1, 1, 1, 4, 4, "default"),
                                     ("conv", 64, 3, 2, 0, 4, 4, "default"), ("conv", 96, 1, 1, 1, 4, 4, "default"),
                                     ("conv", 48, 3, 1, 1, 4, 4, "default"), ("pool", 2, 2), ("fc", 10, 4)]),
    ("kb_im2col_mixed", (3, 32, 32), [("conv", 24, 3, 1, 1, 8, 4, "default"), ("conv", 32, 3, 2, 1, 2, 4, "default"),
                                      ("conv", 32, 3, 1, 0, 2, 8, "default"), ("conv", 64, 1, 1, 1, 4, 8, "default"),
                                      ("conv", 64, 3, 2, 0, 8, 4, "default"), ("conv", 128, 1, 1, 1, 2, 4, "default"),
                                      ("conv", 64, 3, 1, 1, 4, 4, "default"), ("pool", 2, 2), ("fc", 10, 2)]),
    ("kb_lut", (3, 32, 32), [("conv", 16, 3, 1, 1, 8, 4, "default"), ("conv", 32, 3, 1, 1, 4, 4, "lut"),
                             ("conv", 32, 3, 2, 0, 4, 4, "lut"), ("conv", 64, 1, 1, 1, 2, 4, "lut"),
                             ("conv", 64, 3, 1, 1, 2, 4, "lut"), ("conv", 96, 1, 2, 1, 4, 4, "lut"),
                             ("pool", 2, 2), ("fc", 10, 4)]),
    # what the evaluation networks have and the others do not (campaign of 2026-11-15): 4-bit activations x 8-bit
    # weights, LUT depthwise with 2-bit weights, depthwise with 2-bit weights on 4- and 8-bit activations (groups of 4
    # channels), a strided conv onto a small map (small L1 tiles), RequantPooling
    ("kb_extra", (3, 32, 32), [("conv", 32, 3, 2, 1, 8, 4, "default"), ("conv", 64, 3, 1, 1, 8, 4, "default"),
                               ("conv", 64, 3, 1, 0, 2, 4, "lut"), ("conv", 64, 3, 2, 0, 2, 8, "default"),
                               ("conv", 64, 3, 1, 0, 2, 8, "default"), ("conv", 128, 3, 2, 1, 8, 4, "default"),
                               ("rpool",), ("fc", 10, 8)]),
    # RequantPooling on 8-bit activations (kb_extra's has 4-bit ones: the cost per value depends on b_x)
    ("kb_rpool_8bit", (3, 32, 32), [("conv", 64, 3, 2, 1, 8, 8, "default"), ("conv", 96, 3, 2, 1, 8, 8, "default"),
                                    ("rpool",), ("fc", 10, 8)]),
    # 2-bit activations (pulp-nn-mixed's u2 im2col compiles since 2026-11-15): convs, depthwise and LUT reading them
    ("kb_a2", (3, 32, 32), [("conv", 24, 3, 2, 1, 8, 2, "default"), ("conv", 32, 3, 1, 1, 4, 2, "default"),
                            ("conv", 32, 3, 1, 0, 2, 4, "default"), ("conv", 64, 1, 1, 1, 4, 2, "default"),
                            ("conv", 64, 3, 2, 1, 2, 4, "lut"), ("pool", 2, 2), ("fc", 10, 4)]),
    # LUT layers with 50% and 90% zero weights: a lookup skips zero operands (lut_nonzero_cycles)
    ("kb_lut_sparse", (3, 32, 32), [("conv", 32, 3, 2, 1, 8, 4, "default"), ("conv", 32, 3, 1, 1, 4, 4, "lut", 0.5),
                                    ("conv", 32, 3, 1, 0, 4, 4, "lut", 0.9), ("conv", 64, 1, 1, 1, 4, 4, "lut", 0.9),
                                    ("conv", 64, 3, 2, 0, 2, 4, "lut", 0.5), ("pool", 2, 2), ("fc", 10, 4)]),
    # RequantPooling wide and shallow (a 2x2 map of 256 channels, as the evaluation networks' last pools; the last
    # conv 1x1 and 4-bit weights, or the 8-bit network does not fit the L2): the cost
    # per output (requantization, the per-channel window loops) apart from the cost per window element
    ("kb_rpool_wide8", (3, 32, 32), [("conv", 64, 3, 2, 1, 8, 8, "default"), ("conv", 128, 3, 2, 1, 4, 8, "default"),
                                     ("conv", 256, 3, 2, 1, 4, 8, "default"), ("conv", 256, 1, 2, 1, 4, 8, "default"),
                                     ("rpool",), ("fc", 10, 8)]),
    ("kb_rpool_wide4", (3, 32, 32), [("conv", 64, 3, 2, 1, 8, 4, "default"), ("conv", 128, 3, 2, 1, 4, 4, "default"),
                                     ("conv", 256, 3, 2, 1, 4, 4, "default"), ("conv", 256, 1, 2, 1, 4, 4, "default"),
                                     ("rpool",), ("fc", 10, 8)]),
    # RequantPooling over 768 channels (a 2 x 2 map, as MobileNet's last pool), 8- and 4-bit, over a 4 x 4 map of 192
    # 8-bit channels (as ShuffleNet's) and of 32 4-bit ones (with kb_extra's, as ResNet's): with the ones above,
    # windows of 2, 4 and 8 rows at both precisions and 32 to 768 channels, so the cost per window row (a pass of the
    # column loop) is apart from those per element and per output
    ("kb_rpool_deep8", (3, 32, 32), [("conv", 32, 3, 2, 1, 8, 8, "default"), ("conv", 64, 3, 2, 1, 8, 8, "default"),
                                     ("conv", 128, 3, 2, 1, 4, 8, "default"), ("conv", 768, 1, 2, 1, 4, 8, "default"),
                                     ("rpool",), ("fc", 10, 8)]),
    ("kb_rpool_deep4", (3, 32, 32), [("conv", 32, 3, 2, 1, 8, 8, "default"), ("conv", 64, 3, 2, 1, 8, 8, "default"),
                                     ("conv", 128, 3, 2, 1, 4, 8, "default"), ("conv", 768, 1, 2, 1, 4, 4, "default"),
                                     ("rpool",), ("fc", 10, 8)]),
    ("kb_rpool_k4", (3, 32, 32), [("conv", 32, 3, 2, 1, 8, 8, "default"), ("conv", 64, 3, 2, 1, 8, 8, "default"),
                                  ("conv", 192, 3, 2, 1, 4, 8, "default"), ("rpool",), ("fc", 10, 8)]),
    ("kb_rpool_narrow4", (3, 32, 32), [("conv", 16, 3, 2, 1, 8, 8, "default"), ("conv", 32, 3, 2, 1, 8, 8, "default"),
                                       ("conv", 32, 3, 2, 1, 8, 4, "default"), ("rpool",), ("fc", 10, 8)]),
    ("kb_residual", (3, 32, 32), [("conv", 32, 3, 2, 1, 8, 8, "default"), ("residual", 32, 8, 8),
                                  ("conv", 64, 3, 2, 1, 4, 4, "default"), ("residual", 64, 4, 4),
                                  ("residual", 64, 2, 4), ("pool", 2, 2), ("fc", 10, 8)]),
    # depthwise on the small, wide maps of the evaluation networks' last stages (8 x 8 to 2 x 2 inputs, up to 256
    # channels), 8-bit (one channel per group) and 4-bit (two): there, the padding rows of the im2col strips and the
    # cost per output column weigh as much as the products
    ("kb_dw_small8", (3, 32, 32), [("conv", 32, 3, 2, 1, 8, 8, "default"), ("conv", 64, 3, 2, 1, 8, 8, "default"),
                                   ("conv", 64, 3, 2, 0, 8, 8, "default"), ("conv", 128, 1, 1, 1, 8, 8, "default"),
                                   ("conv", 128, 3, 1, 0, 8, 8, "default"), ("conv", 256, 1, 2, 1, 8, 8, "default"),
                                   ("conv", 256, 3, 1, 0, 8, 8, "default"), ("conv", 256, 3, 2, 0, 8, 8, "default"),
                                   ("fc", 10, 8)]),
    ("kb_dw_small4", (3, 32, 32), [("conv", 32, 3, 2, 1, 8, 4, "default"), ("conv", 64, 3, 2, 1, 4, 4, "default"),
                                   ("conv", 64, 3, 2, 0, 4, 4, "default"), ("conv", 128, 1, 1, 1, 4, 4, "default"),
                                   ("conv", 128, 3, 1, 0, 4, 4, "default"), ("conv", 256, 1, 2, 1, 4, 4, "default"),
                                   ("conv", 256, 3, 1, 0, 4, 4, "default"), ("conv", 256, 3, 2, 0, 4, 4, "default"),
                                   ("fc", 10, 8)]),     # 8-bit fc: with 4-bit weights, the board build at 8 cores
                                                        # crashes GCC 7.1.1 (LTO of the runtime's printf)
]


class _Builder:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.nodes, self.inits, self.count = [], [], 0

    def name(self, base):
        self.count += 1
        return f"{base}_{self.count}"

    def const(self, value, shape=()):
        name = self.name("c")
        array = np.full(shape, value, dtype=np.float32) if np.isscalar(value) else np.asarray(value, np.float32)
        self.inits.append(helper.make_tensor(name, TensorProto.FLOAT, array.shape, array.ravel()))
        return name

    def quant(self, x, scale, bits, signed, narrow=0, scale_name=None):
        out = self.name("q")
        self.nodes.append(helper.make_node(
            "Quant", [x, scale_name or self.const(scale), self.const(0.0), self.const(float(bits))], [out],
            domain=QUANT, signed=signed, narrow=narrow, rounding_mode="ROUND", implementation="default"))
        return out

    def weights(self, shape, bits, zeros=0.0):
        scale = float(self.rng.uniform(0.02, 0.06))
        values = self.rng.normal(0, 3 * scale, size=shape).astype(np.float32)
        values[self.rng.uniform(size=shape) < zeros] = 0.0                     # quantized to 0 as well
        w = self.const(values, shape)
        return self.quant(w, scale, bits, signed=1, narrow=1), scale

    def conv(self, x, s_x, c_in, c_out, k, stride, groups, w_bits, implementation, zeros=0.0):
        groups = c_in if groups == 0 else groups
        w, s_w = self.weights((c_out, c_in // groups, k, k), w_bits, zeros)
        b = self.quant(self.const(self.rng.normal(0, 0.1, size=(c_out,)).astype(np.float32), (c_out,)),
                       s_x * s_w, 32, signed=1, scale_name=self.const([s_x * s_w], (1,)))
        out = self.name("conv")
        self.nodes.append(helper.make_node("Conv", [x, w, b], [out], dilations=[1, 1], group=groups,
                                           kernel_shape=[k, k], pads=[k // 2] * 4, strides=[stride, stride],
                                           implementation=implementation))
        return out

    def relu_quant(self, x, bits, scale_name=None):
        r = self.name("relu")
        self.nodes.append(helper.make_node("Relu", [x], [r], implementation="default"))
        scale = float(self.rng.uniform(0.1, 0.5))
        return self.quant(r, scale, bits, signed=0, scale_name=scale_name), scale


def build(name, input_shape, layers, path, seed=0):
    """writes the network to path (it must end with an fc layer: the graph output's shape)"""
    b = _Builder(seed)
    s_x = 0.02
    t = b.quant("x", s_x, 8, signed=1)
    c, h, w = input_shape
    for layer in layers:
        kind = layer[0]
        if kind == "conv":
            _, c_out, k, stride, groups, w_bits, y_bits, implementation, *zeros = layer
            y = b.conv(t, s_x, c, c_out, k, stride, groups, w_bits, implementation, *zeros)
            t, s_x = b.relu_quant(y, y_bits)
            c, h, w = c_out, (h + stride - 1) // stride, (w + stride - 1) // stride
        elif kind == "residual":
            _, c_out, w_bits, y_bits = layer
            shared = b.const(float(b.rng.uniform(0.1, 0.5)))          # both branches on one scale: an integer add
            branches = []
            for _ in range(2):
                y = b.conv(t, s_x, c, c_out, 1, 1, 1, w_bits, "default")
                r = b.name("relu")
                b.nodes.append(helper.make_node("Relu", [y], [r], implementation="default"))
                branches.append(b.quant(r, None, y_bits, signed=0, scale_name=shared))
            added = b.name("add")
            b.nodes.append(helper.make_node("Add", branches, [added], implementation="default"))
            t, s_x = b.relu_quant(added, y_bits)
            c = c_out
        elif kind == "pool":
            _, k, stride = layer
            out = b.name("pool")
            b.nodes.append(helper.make_node("MaxPool", [t], [out], kernel_shape=[k, k], strides=[stride, stride],
                                            pads=[0, 0, 0, 0], implementation="default"))
            t, h, w = out, h // stride, w // stride
        elif kind == "rpool":
            out = b.name("pool")
            b.nodes.append(helper.make_node("MaxPool", [t], [out], kernel_shape=[h, w], strides=[h, w],
                                            pads=[0, 0, 0, 0], implementation="default"))
            t, s_x = b.quant(out, 0.05, 8, signed=1), 0.05
            h = w = 1
        elif kind == "fc":
            _, n_out, w_bits = layer
            flat = b.name("flat")
            b.nodes.append(helper.make_node("Flatten", [t], [flat], axis=1, implementation="default"))
            wq, s_w = b.weights((n_out, c * h * w), w_bits)
            bq = b.quant(b.const(np.zeros(n_out, np.float32), (n_out,)), s_x * s_w, 32, signed=1,
                         scale_name=b.const([s_x * s_w], (1,)))
            g = b.name("gemm")
            b.nodes.append(helper.make_node("Gemm", [flat, wq, bq], [g], alpha=1.0, beta=1.0, transB=1,
                                            implementation="default"))
            t = b.quant(g, 0.05, 8, signed=1)
            output_shape = [1, n_out]
    graph = helper.make_graph(b.nodes, name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, *input_shape])],
                              [helper.make_tensor_value_info(t, TensorProto.FLOAT, output_shape)], initializer=b.inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11), helper.make_opsetid(QUANT, 2)])
    model.ir_version = 6
    onnx.save(model, path)
