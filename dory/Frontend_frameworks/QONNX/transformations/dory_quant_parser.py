import numpy as np
from copy import deepcopy
from onnx import helper, numpy_helper, TensorProto
from qonnx.core.modelwrapper import ModelWrapper, NodeProto
from dory.Frontend_frameworks.QONNX.transformations.base import BaseTrasformation
from dory.Frontend_frameworks.QONNX.transformations.fold_static_quant import *
from dory.Frontend_frameworks.QONNX.transformations.dory_data_movement_parser import DATA_MOVEMENT
from qonnx.util.basic import get_by_name
from typing import *

MAX_DEPTH = 5
            
        

def get_prev_out_scale(mw: ModelWrapper, node: NodeProto) -> np.array:
    curr_node = mw.find_producer(node.input[0])
    depth = 0
    while depth < MAX_DEPTH:
        if curr_node.op_type == "Quant":
            return np.array(mw.get_initializer(curr_node.input[1]))
        buffer = get_by_name(curr_node.attribute, "out_scale")
        if buffer is not None:
            return numpy_helper.to_array(buffer.t)
        # data movement keeps the scale: walked through without counting (a ShuffleNetV2 unit puts several
        # between a quantizer and the next requant)
        if curr_node.op_type not in DATA_MOVEMENT:
            depth += 1
        curr_node = mw.find_producer(curr_node.input[0])
        if curr_node is None:
            return np.array(1)

    raise ValueError(f"Output scale of the previous {node.name} not found!")



def per_channel(x, out_shape: list, dtype=np.float32) -> np.ndarray:
    # one value per output channel, broadcastable against the (N, C, ...) output:
    # shape (C, 1, 1) after a Conv, (C,) after a Gemm
    shape = (out_shape[1],) + (1,) * (len(out_shape) - 2)
    return np.broadcast_to(np.reshape(x, (-1,) + shape[1:]), shape).astype(dtype)


def fixed_point_multiplier(real_multiplier) -> tuple:
    """
    Jacob et al. 2018 (eq. 6): M = 2^-n * M0 with M0 in [0.5, 1), stored as the int32
    nearest to 2^31 * M0. Returns (k, d): k = round(M * 2^d) in [2^30, 2^31) and the per-layer shift
    d = 31 + n, so that M = k * 2^-d. With per-channel M, the largest |M| sets the shared shift.
    """
    real_multiplier = np.asarray(real_multiplier, dtype=np.float64)
    d = 31 - int(np.frexp(np.max(np.abs(real_multiplier)))[1])
    k = np.round(real_multiplier * 2.0 ** d)
    if np.max(np.abs(k)) >= 2 ** 31:                
        d -= 1
        k = np.round(real_multiplier * 2.0 ** d)
        
    assert 1 <= d <= 62, f"requant shift {d} out of range for M = {real_multiplier}"
    
    return k, d



def avg_pool_window(mw: ModelWrapper, node: NodeProto) -> int:
    """
    Window size N of an average pool feeding this Quant (through Flatten/Reshape, as model_zoo exports
    nn.AvgPool2d / nn.AdaptiveAvgPool2d), else 1.
    """
    pool = mw.find_producer(node.input[0])
    while pool is not None and pool.op_type in ("Flatten", "Reshape"):
        pool = mw.find_producer(pool.input[0])
        
    if pool is None or pool.op_type not in ("AveragePool", "GlobalAveragePool"):
        return 1
    
    if pool.op_type == "GlobalAveragePool":
        return int(np.prod(mw.get_tensor_shape(pool.input[0])[2:]))
    
    pads, ceil_mode = get_by_name(pool.attribute, "pads"), get_by_name(pool.attribute, "ceil_mode")
    if (pads is not None and any(pads.ints)) or (ceil_mode is not None and ceil_mode.i):
        raise NotImplementedError(f"{pool.name}: padded or ceil_mode average pool, the window size varies")
    
    return int(np.prod(get_by_name(pool.attribute, "kernel_shape").ints))



def replace_quant(mw: ModelWrapper, node: NodeProto) -> str:
    prev_node = mw.find_producer(node.input[0])
    if get_by_name(node.attribute, "narrow").i:     # weights' narrow Quants are folded before (FoldStaticQuant)
        raise NotImplementedError(
            f"{node.name}: narrow-range activation Quant, the kernels clip to the full range of the output type"
        )

    if prev_node is not None and prev_node.op_type == "Relu":
        # the Quant's clip replaces the ReLU only when its range starts at 0
        if get_by_name(node.attribute, "signed").i:
            raise NotImplementedError(
                f"{node.name}: Relu -> signed Quant is not supported, the ReLU would be lost"
            )
        relu_input = prev_node.input[0]
        node.input[0] = relu_input
        mw.graph.node.remove(prev_node)
        
    out_scale = get_prev_out_scale(mw, node)
    quant_scale = mw.get_initializer(node.input[1])
    rounding_mode = get_by_name(node.attribute, "rounding_mode").s.decode("utf-8")

    out_shape = mw.get_tensor_shape(node.input[0])
    producer = mw.find_producer(node.input[0])
    bn_requant = producer is not None and producer.op_type in ("Conv", "Gemm")
    if rounding_mode.upper() not in ("ROUND", "HALF_EVEN"):
        raise NotImplementedError(
            f"{node.name}: rounding_mode {rounding_mode}, the kernels round to nearest"
        )

    real_multiplier = np.asarray(out_scale, np.float64) / np.asarray(quant_scale, np.float64) / avg_pool_window(mw, node)
    M, d = fixed_point_multiplier(real_multiplier)
    # float64 holds an int32 k exactly
    M = per_channel(M, out_shape, np.float64) if bn_requant else np.asarray(M, np.float64).reshape(())
    M = numpy_helper.from_array(M, mw.make_new_valueinfo_name())
    mw.graph.initializer.append(M)
    
    out_mul_tensor = helper.make_tensor_value_info(
        mw.make_new_valueinfo_name(),
        TensorProto.FLOAT,
        mw.get_tensor_shape(node.input[0])
    )
    mw.graph.value_info.append(out_mul_tensor)
    
    mul_node = helper.make_node(
        "Mul",
        [node.input[0], M.name],
        [out_mul_tensor.name]
    )
    
    mw.graph.node.append(mul_node)
    div_input_name = out_mul_tensor.name
    
    zeropt = mw.get_initializer(node.input[2])
    zeropt = 0 if zeropt is None else zeropt
    Z = per_channel(zeropt, out_shape) if bn_requant else np.asarray(zeropt, np.float32).reshape(())
    Z = numpy_helper.from_array(Z, mw.make_new_valueinfo_name())
    mw.graph.initializer.append(Z)

    out_add_tensor = helper.make_tensor_value_info(
        mw.make_new_valueinfo_name(),
        TensorProto.FLOAT,
        mw.get_tensor_shape(node.input[0])
    )
    mw.graph.value_info.append(out_add_tensor)

    add_node = helper.make_node(
        "Add",
        [out_mul_tensor.name, Z.name],
        [out_add_tensor.name]
    )
    mw.graph.node.append(add_node)
    div_input_name = out_add_tensor.name

    # div node to remove the scale
    D = np.array(2**d, dtype=np.float32)
    D = numpy_helper.from_array(D, mw.make_new_valueinfo_name())
    mw.graph.initializer.append(D)
                
    out_div_tensor = helper.make_tensor_value_info(
        mw.make_new_valueinfo_name(),
        TensorProto.FLOAT,
        mw.get_tensor_shape(node.input[0])
    )
    mw.graph.value_info.append(out_div_tensor)
    
    div_node = helper.make_node(
        "Div",
        [div_input_name, D.name],
        [out_div_tensor.name]
    )
    mw.graph.node.append(div_node)
    
    # clip to apply the relu activation
    out_clip_tensor = helper.make_tensor_value_info(
        mw.make_new_valueinfo_name(),
        TensorProto.FLOAT,
        mw.get_tensor_shape(node.input[0])
    )
    
    clip_node = helper.make_node(
        "Clip",
        [out_div_tensor.name],
        [out_clip_tensor.name]
    )
        
    out_bit_width = int(mw.get_initializer(node.input[3]))
    is_narrow = bool(get_by_name(node.attribute, "narrow").i)
    signed = bool(get_by_name(node.attribute, "signed").i)
    
    clip_min = min_int(signed, is_narrow, out_bit_width)
    clip_max = max_int(signed, is_narrow, out_bit_width)
    
    bit_width_attr = helper.make_attribute(
        "out_bits", out_bit_width
    )
    clip_min_attr = helper.make_attribute(
        "min", clip_min
    )
    clip_max_attr = helper.make_attribute(
        "max", clip_max
    )
    clip_node.attribute.extend([bit_width_attr, clip_min_attr, clip_max_attr])
    mw.graph.node.append(clip_node)
    # reconnecte the chain
    consumers = mw.find_consumers(node.output[0])
    if consumers:
        for cons in consumers:
            for i in range(len(cons.input)):
                if cons.input[i] == node.output[0]:
                    cons.input[i] = out_clip_tensor.name
    else:
        # no consumers -> this Quant feeds a graph output
        for out in mw.graph.output:
            if out.name == node.output[0]:
                out.name = out_clip_tensor.name

    mw.graph.node.remove(node)
        


class DoryQuantParser(BaseTrasformation):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)

    def apply(self, mw: ModelWrapper):
        quant_nodes = [node for node in mw.graph.node if node.op_type == "Quant"]
        
        # Iterate in REVERSE to avoid index/dependency issues
        for node in reversed(quant_nodes):
            replace_quant(mw, node)
            
        return mw, False
