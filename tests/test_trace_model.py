"""The implementation-aware model's counts (step 1, STEP1_<model>.csv) against the paper's formulas."""
import numpy as np
import pytest
from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes

from dory.Frontend_frameworks.QONNX.transformations.aladin_trace_model import profile_convolution

QUANT_DOMAIN = "qonnx.custom_op.general"


def _quant(name, x, bits):
    """a QONNX Quant node quantizing x to `bits` bits, and its initializers"""
    inits = [helper.make_tensor(f"{name}_{p}", TensorProto.FLOAT, [], [v])
             for p, v in (("scale", 1.0), ("zeropt", 0.0), ("bits", float(bits)))]
    node = helper.make_node("Quant", [x, f"{name}_scale", f"{name}_zeropt", f"{name}_bits"], [f"{name}_out"],
                            domain=QUANT_DOMAIN, signed=1, narrow=0, rounding_mode="ROUND")
    return node, inits


def _conv_model(c_in, c_out, groups, hw, k, x_bits, w_bits):
    xq, x_inits = _quant("xq", "x", x_bits)
    wq, w_inits = _quant("wq", "w", w_bits)
    w = helper.make_tensor("w", TensorProto.FLOAT, [c_out, c_in // groups, k, k],
                           np.zeros(c_out * c_in // groups * k * k, dtype=np.float32))
    conv = helper.make_node("Conv", ["xq_out", "wq_out"], ["y"], group=groups, kernel_shape=[k, k],
                            pads=[k // 2] * 4, strides=[1, 1])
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
    Eq. (5): ConvMACs = H_out W_out C_out (C_in / G) k_h k_w for the whole layer, and Eq. (6) from it; a depthwise
    conv (G = C_in) counted C_in / G times too many before.
    """
    c_in = c_out = 4
    model, conv = _conv_model(c_in, c_out, groups, hw=8, k=3, x_bits=4, w_bits=2)
    m = profile_convolution(model, conv)
    macs = 8 * 8 * c_out * (c_in // groups) * 3 * 3
    assert m.macs == macs
    assert m.bops == macs * (4 * 2 + 4 + 2 + 32)
