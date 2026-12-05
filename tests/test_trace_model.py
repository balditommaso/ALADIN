"""The implementation-aware model's counts (step 1, STEP1_<model>.csv) against the paper's formulas."""
import numpy as np
import pytest
from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes

from dory.Frontend_frameworks.QONNX.transformations.aladin_trace_model import profile_convolution, profile_gemm, \
    profile_quant, profile_relu, profile_add, profile_maxpool
from dory.Parsers.HW_node import lut_bytes

QUANT_DOMAIN = "qonnx.custom_op.general"


def _quant(name, x, bits, signed=1):
    """a QONNX Quant node quantizing x to `bits` bits, and its initializers"""
    inits = [helper.make_tensor(f"{name}_{p}", TensorProto.FLOAT, [], [v])
             for p, v in (("scale", 1.0), ("zeropt", 0.0), ("bits", float(bits)))]
    node = helper.make_node("Quant", [x, f"{name}_scale", f"{name}_zeropt", f"{name}_bits"], [f"{name}_out"],
                            domain=QUANT_DOMAIN, signed=signed, narrow=0, rounding_mode="ROUND")
    return node, inits


def _conv_model(c_in, c_out, groups, hw, k, x_bits, w_bits, x_signed=1, implementation="default"):
    xq, x_inits = _quant("xq", "x", x_bits, x_signed)
    wq, w_inits = _quant("wq", "w", w_bits)
    w = helper.make_tensor("w", TensorProto.FLOAT, [c_out, c_in // groups, k, k],
                           np.zeros(c_out * c_in // groups * k * k, dtype=np.float32))
    conv = helper.make_node("Conv", ["xq_out", "wq_out"], ["y"], group=groups, kernel_shape=[k, k],
                            pads=[k // 2] * 4, strides=[1, 1], implementation=implementation)
    graph = helper.make_graph([xq, wq, conv], "conv",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c_in, hw, hw])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, c_out, hw, hw])],
                              initializer=x_inits + w_inits + [w])
    model = ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]))
    model = model.transform(InferShapes())
    return model, model.graph.node[-1]


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_conv_macs(groups):
    """
    Eq. (5): ConvMACs = H_out W_out C_out (C_in / G) k_h k_w for the whole layer (a depthwise conv counted C_in / G
    times too many before), and Eq. (6): ConvBOPs = ConvMACs (L_w L_x + L_w + L_x + ceil(log2 R)), R = (C_in / G) k_h k_w
    """
    c_in = c_out = 4
    model, conv = _conv_model(c_in, c_out, groups, hw=8, k=3, x_bits=4, w_bits=2)
    m = profile_convolution(model, conv)
    macs = 8 * 8 * c_out * (c_in // groups) * 3 * 3
    log2_r = {1: 6, 2: 5, 4: 4}[groups]                 # R = 36, 18, 9
    assert m.macs == macs
    assert m.bops == macs * (2 * 4 + 2 + 4 + log2_r)


@pytest.mark.parametrize("attributes, hw_out", [
    (dict(pads=[0, 0, 1, 1], strides=[2, 2]), 16),     # ONNX pads are [top, left, bottom, right]
    ({}, 30),                                           # no pads, no strides: 0 and 1
])
def test_conv_output_size(attributes, hw_out):
    """ConvMACs count the output of the graph, H_out W_out: asymmetric pads (15 rows before) and absent attributes"""
    xq, x_inits = _quant("xq", "x", 8)
    wq, w_inits = _quant("wq", "w", 8)
    w = helper.make_tensor("w", TensorProto.FLOAT, [4, 4, 3, 3], np.zeros(4 * 4 * 3 * 3, dtype=np.float32))
    conv = helper.make_node("Conv", ["xq_out", "wq_out"], ["y"], kernel_shape=[3, 3], **attributes)
    graph = helper.make_graph([xq, wq, conv], "conv",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 32, 32])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, hw_out, hw_out])],
                              initializer=x_inits + w_inits + [w])
    model = ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])).transform(InferShapes())
    assert profile_convolution(model, model.graph.node[-1]).macs == hw_out * hw_out * 4 * 4 * 3 * 3


def test_conv_lut_bops():
    """Eq. bops_lut: a LUT conv has no MACs and the BOPs of its accumulations only, L_w L_x per product fewer"""
    args = dict(c_in=4, c_out=4, groups=1, hw=8, k=3, x_bits=4, w_bits=2)
    lut = profile_convolution(*_conv_model(implementation="lut", **args))
    im2col = profile_convolution(*_conv_model(**args))
    products = 8 * 8 * 4 * 4 * 3 * 3
    assert lut.macs == 0
    assert lut.bops == products * (2 + 4 + 6)
    assert im2col.bops - lut.bops == products * 2 * 4


@pytest.mark.parametrize("x_bits, w_bits, signed, size", [
    (4, 4, False, 16 * 9 * 2), (4, 4, True, 9 * 9 * 2), (8, 4, False, 256 * 9 * 2), (4, 2, False, 16 * 3 * 2),
    (8, 8, False, 66048)])
def test_lut_bytes(x_bits, w_bits, signed, size):
    """
    Eq. (1), LUTMem = N_x N_w L_p, for pulp-nn-mixed's LUT (layer_L2_c_conv_template.c.t fills it): int16 |x|*|w|,
    N_w = 2^(L_w-1)+1, N_x = 2^L_x unsigned / 2^(L_x-1)+1 signed; the tiler, the template writer, HW_node's
    lut_memory and step 1 all call lut_bytes. 8x8 does not fit a 64 KB L1.
    """
    assert lut_bytes(x_bits, w_bits, signed) == size


@pytest.mark.parametrize("groups", [1, 4])
def test_conv_memory(groups):
    """
    Eqs. (2)-(4) in bytes: input + its im2col (C_in k_h k_w H_out W_out for any G), weights C_out (C_in / G) k_h k_w
    L_w, output at L_acc = 32 bit (the test conv has no bias)
    """
    m = profile_convolution(*_conv_model(c_in=4, c_out=4, groups=groups, hw=8, k=3, x_bits=4, w_bits=2))
    conv_in = (4 * 8 * 8 + 4 * 3 * 3 * 8 * 8) * 4 // 8
    params = 4 * (4 // groups) * 3 * 3 * 2 // 8
    out = 4 * 8 * 8 * 32 // 8
    assert m.memory_bytes == conv_in + params + out


@pytest.mark.parametrize("x_signed", [0, 1])
def test_conv_lut_memory(x_signed):
    """step 1: a LUT conv is the im2col conv plus the LUT of Eq. (1), sized with its input Quant's signedness"""
    args = dict(c_in=4, c_out=4, groups=1, hw=8, k=3, x_bits=4, w_bits=4, x_signed=x_signed)
    lut = profile_convolution(*_conv_model(implementation="lut", **args))
    default = profile_convolution(*_conv_model(**args))
    assert lut.memory_bytes - default.memory_bytes == lut_bytes(4, 4, bool(x_signed))


def _fc_model(n_i, n_o, x_bits, w_bits, implementation="default"):
    xq, x_inits = _quant("xq", "x", x_bits, 0)
    wq, w_inits = _quant("wq", "w", w_bits)
    w = helper.make_tensor("w", TensorProto.FLOAT, [n_o, n_i], np.zeros(n_o * n_i, dtype=np.float32))
    gemm = helper.make_node("Gemm", ["xq_out", "wq_out"], ["y"], transB=1, implementation=implementation)
    graph = helper.make_graph([xq, wq, gemm], "fc", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, n_i])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, n_o])],
                              initializer=x_inits + w_inits + [w])
    model = ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]))
    model = model.transform(InferShapes())
    return model, model.graph.node[-1]


@pytest.mark.parametrize("implementation", ["default", "lut"])
def test_fc(implementation):
    """
    Section 5.2: a fully connected layer is the conv with H_out = W_out = 1, C_out = N_o, R = N_i: FCMACs = N_i N_o,
    Eq. (6) (LUT: Eq. bops_lut, no MACs), Eqs. (3)-(4), and Eq. (2) without im2col: input N_i L_x only (+ LUT, Eq. 1)
    """
    n_i, n_o = 64, 10
    m = profile_gemm(*_fc_model(n_i, n_o, x_bits=8, w_bits=4, implementation=implementation))
    lut = implementation == "lut"
    assert m.macs == (0 if lut else n_i * n_o)
    assert m.bops == n_i * n_o * ((0 if lut else 4 * 8) + 4 + 8 + 6)          # ceil(log2 64) = 6
    memory = n_i * 8 // 8 + n_o * n_i * 4 // 8 + n_o * 32 // 8                # input, weights, output (no bias)
    assert m.memory_bytes == memory + (lut_bytes(8, 4, False) if lut else 0)


def _conv_quant_model(y_bits, implementation, channels):
    """conv (4 channels, 8x8) -> Quant to y_bits with the given implementation, tensor-wise (channels 1) or channel-wise"""
    model, _ = _conv_model(c_in=4, c_out=4, groups=1, hw=8, k=3, x_bits=4, w_bits=4)
    scale = helper.make_tensor("yq_scale", TensorProto.FLOAT, [1, channels, 1, 1] if channels > 1 else [],
                               [1.0] * channels)
    inits = [scale] + [helper.make_tensor(f"yq_{p}", TensorProto.FLOAT, [], [v])
                       for p, v in (("zeropt", 0.0), ("bits", float(y_bits)))]
    quant = helper.make_node("Quant", ["y", "yq_scale", "yq_zeropt", "yq_bits"], ["yq_out"], domain=QUANT_DOMAIN,
                             signed=0, narrow=0, rounding_mode="ROUND", implementation=implementation)
    graph = model.graph
    graph.node.append(quant)
    graph.initializer.extend(inits)
    graph.output[0].name = "yq_out"
    model = ModelWrapper(model.model).transform(InferShapes())
    return model, model.graph.node[-1]


@pytest.mark.parametrize("channels", [1, 4])
@pytest.mark.parametrize("implementation", ["thresholds", "lut", "default"])
def test_quant_after_conv(implementation, channels):
    """
    Section 5.3: a Quant after a conv reads the L_acc = 32-bit accumulator (Eq. 4), whatever the conv's inputs; its
    parameters, per independently quantized channel: Eq. (7) 2^L_y - 1 thresholds of L_acc bits, Eq. (8) a 2^L_acc
    entry table of L_y bits, dyadic (default) one L_M0 = 32-bit M_0; BOPs: Eq. (10) I log2(T+1) L_acc, none for the
    LUT, Supplementary Eq. (A.3) I (L_acc L_M0 + (L_acc + L_M0) + 2 L_acc): the product, the rounding addition at the
    width of the product, two clipping comparisons (1,152 BOPs per element at L_acc = L_M0 = 32)
    """
    y_bits, elements = 4, 4 * 8 * 8
    m = profile_quant(*_conv_quant_model(y_bits, implementation, channels))
    edges = elements * 32 // 8 + elements * y_bits // 8
    if implementation == "thresholds":
        assert m.bops == elements * y_bits * 32
        assert m.memory_bytes == edges + (2 ** y_bits - 1) * channels * 32 // 8
    elif implementation == "lut":
        assert m.bops == 0
        assert m.memory_bytes == edges + 2 ** 32 * channels * y_bits // 8
    else:
        assert m.bops == elements * 1152
        assert m.memory_bytes == edges + channels * 32 // 8


def _conv_relu_model(relu_implementation="default", quant_implementation=None):
    """conv (4 channels, 8x8) -> ReLU [-> 4-bit Quant]"""
    model, _ = _conv_model(c_in=4, c_out=4, groups=1, hw=8, k=3, x_bits=4, w_bits=4)
    graph = model.graph
    graph.node.append(helper.make_node("Relu", ["y"], ["r"], implementation=relu_implementation))
    graph.output[0].name = "r"
    if quant_implementation:
        graph.initializer.extend(helper.make_tensor(f"rq_{p}", TensorProto.FLOAT, [], [v])
                                 for p, v in (("scale", 1.0), ("zeropt", 0.0), ("bits", 4.0)))
        graph.node.append(helper.make_node("Quant", ["r", "rq_scale", "rq_zeropt", "rq_bits"], ["rq_out"],
                                           domain=QUANT_DOMAIN, signed=0, narrow=0, rounding_mode="ROUND",
                                           implementation=quant_implementation))
        graph.output[0].name = "rq_out"
    model = ModelWrapper(model.model).transform(InferShapes())
    return model, next(n for n in model.graph.node if n.op_type == "Relu")


def test_relu_after_conv():
    """Section 5.4: a ReLU after a conv reads and writes the L_acc = 32-bit accumulator; Eq. (11) I (L_x + 1) BOPs"""
    m = profile_relu(*_conv_relu_model())
    elements = 4 * 8 * 8
    assert m.memory_bytes == 2 * elements * 32 // 8
    assert m.bops == elements * (32 + 1)


def test_threshold_relu():
    """Section 5.4: a threshold ReLU merges into the threshold quantizer after it (no cost); without one, refused"""
    m = profile_relu(*_conv_relu_model("thresholds", "thresholds"))
    assert (m.macs, m.memory_bytes, m.bops) == (0, 0, 0)
    for quant in (None, "default"):
        with pytest.raises(ValueError, match="threshold quantizer"):
            profile_relu(*_conv_relu_model("thresholds", quant))


def test_add():
    """Section 5.5: two 4-bit inputs, a 5-bit output (L_y = L_x + 1), Eq. (12) I (L_x + 1) BOPs"""
    xa, a_inits = _quant("aq", "a", 4, 0)
    xb, b_inits = _quant("bq", "b", 4, 0)
    add = helper.make_node("Add", ["aq_out", "bq_out"], ["y"])
    shape = [1, 4, 8, 8]
    graph = helper.make_graph([xa, xb, add], "add", [helper.make_tensor_value_info(x, TensorProto.FLOAT, shape)
                                                       for x in ("a", "b")],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
                              initializer=a_inits + b_inits)
    model = ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])).transform(InferShapes())
    m = profile_add(model, model.graph.node[-1])
    elements = 4 * 8 * 8
    assert m.memory_bytes == 2 * elements * 4 // 8 + elements * 5 // 8
    assert m.bops == elements * 5


@pytest.mark.parametrize("global_pool", [False, True])
def test_maxpool_after_relu(global_pool):
    """
    Section 5.6, Eq. (13): O (K_w K_h - 1) L_x BOPs over the O outputs; after conv -> ReLU, input and output edges
    at the accumulator's L_x = 32 bits (2x2 stride 2, or global over the 8x8 map)
    """
    model, _ = _conv_relu_model()
    if global_pool:
        pool, out_shape, window = helper.make_node("GlobalMaxPool", ["r"], ["p"]), [1, 4, 1, 1], 64
    else:
        pool = helper.make_node("MaxPool", ["r"], ["p"], kernel_shape=[2, 2], strides=[2, 2])
        out_shape, window = [1, 4, 4, 4], 4
    model.graph.node.append(pool)
    model.graph.output[0].name = "p"
    model.graph.output[0].type.tensor_type.ClearField("shape")       # inferred, not the ReLU's
    model = ModelWrapper(model.model).transform(InferShapes())
    m = profile_maxpool(model, model.graph.node[-1])
    inputs, outputs = 4 * 8 * 8, int(np.prod(out_shape))
    assert m.bops == outputs * (window - 1) * 32
    assert m.memory_bytes == (inputs + outputs) * 32 // 8
