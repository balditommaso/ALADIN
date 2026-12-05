import numpy as np
from copy import deepcopy
from onnx import helper, numpy_helper, TensorProto
from qonnx.core.modelwrapper import ModelWrapper, NodeProto
from dory.Frontend_frameworks.QONNX.transformations.base import BaseTrasformation
from dory.Frontend_frameworks.QONNX.transformations.fold_static_quant import *
from dory.Frontend_frameworks.QONNX.transformations.dory_quant_parser import fixed_point_multiplier, get_prev_out_scale
from qonnx.util.basic import get_by_name
from typing import *

MAX_DEPTH = 5



def merge_add_quant(mw: ModelWrapper, node: NodeProto) -> None:
    # check if the expected pattern is correct
    inp1, inp2 = mw.find_producer(node.input[0]), mw.find_producer(node.input[1])
    assert inp1 is not None and inp1.op_type == "Quant", f"{inp1.name} should be a `Quant` node"
    assert inp2 is not None and inp2.op_type == "Quant", f"{inp2.name} should be a `Quant` node"
    
    quant_node = None
    relu_removed = False
    
    while quant_node is None:
        successor = mw.find_direct_successors(node)
        assert successor and len(successor) == 1 
        
        if successor[0].op_type == "Quant":
            quant_node = successor[0]
    
        elif successor[0].op_type == "Relu":  
            relu_node = successor[0]
            relu_input = relu_node.input[0]
            next_node = mw.find_consumer(relu_node.output[0])
            next_node.input[0] = relu_input
            mw.graph.node.remove(relu_node)
            relu_removed = True
        else:
            raise NotImplementedError("Unexpected op. after Add.")
    
    # merge quant info into the add node  
    in_scales = [mw.get_initializer(inp.input[1]) for inp in (inp1, inp2)]
    if not np.array_equal(in_scales[0], in_scales[1]):
        raise NotImplementedError(
            f"{node.name}: inputs with different scales, the add kernel sums them unscaled"
        )
    out_scale = get_prev_out_scale(mw, quant_node)
    quant_scale = mw.get_initializer(quant_node.input[1])
    rounding_mode = get_by_name(quant_node.attribute, "rounding_mode").s.decode("utf-8")
    if rounding_mode.upper() not in ("ROUND", "HALF_EVEN"):
        raise NotImplementedError(
            f"{node.name}: rounding_mode {rounding_mode}, the kernels round to nearest"
        )

    k, d = fixed_point_multiplier(np.asarray(out_scale, np.float64) / np.asarray(quant_scale, np.float64))
    zeropt = mw.get_initializer(quant_node.input[2])
    zeropt = np.zeros(1) if zeropt is None else np.asarray(zeropt)
    if zeropt.size != 1:
        raise NotImplementedError(
            f"{node.name}: per-channel zero point, the add kernel has a scalar one"
        )
        
    k, Z, d = int(np.ravel(k)[0]), int(np.ravel(zeropt)[0]), int(d)
    out_bit_width = int(mw.get_initializer(quant_node.input[3]))
    
    for prefix in ["in1", "in2", "out"]:
        rq_attr = helper.make_attribute(
            f"{prefix}_rq", 
            1
        )
        add_attr = helper.make_attribute(
            f"{prefix}_add", 
            0 if prefix != "out" else Z
        )
        mul_attr = helper.make_attribute(
            f"{prefix}_mul",
            1 if prefix != "out" else k
        )
        levels_attr = helper.make_attribute(
            f"{prefix}_n_levels", 
            0 if prefix != "out" else 2**out_bit_width
        )
        shift_attr = helper.make_attribute(
            f"{prefix}_shift",
            0 if prefix != "out" else 2 ** d      # read back as log2 (Quantlab/Parser.py)
        )
        
        node.attribute.extend([rq_attr, add_attr, mul_attr, levels_attr, shift_attr])
        
    node.attribute.append(
        helper.make_attribute(
            "add_bits",
            out_bit_width
        )
    )

    out_signed = get_by_name(quant_node.attribute, "signed").i
    if get_by_name(quant_node.attribute, "narrow").i:
        raise NotImplementedError(
            f"{node.name}: narrow-range Quant after an Add, the kernel clips to the full range of the output type"
        )
    if relu_removed and out_signed:
        raise NotImplementedError(
            f"{node.name}: Add -> Relu -> signed Quant is not supported, the ReLU would be lost"
        )
        
    node.attribute.append(helper.make_attribute("out_signed", out_signed))
    node.attribute.append(helper.make_attribute(
        "out_scale", numpy_helper.from_array(np.asarray(quant_scale, dtype=np.float32))
    ))

    # remove quant node
    consumers = mw.find_consumers(quant_node.output[0])
    if consumers:
        for cons in consumers:
            for i in range(len(cons.input)):
                if cons.input[i] == quant_node.output[0]:
                    cons.input[i] = node.output[0]
    else:
        # no consumers -> this Quant feeds a graph output
        for out in mw.graph.output:
            if out.name == quant_node.output[0]:
                out.name = node.output[0]

    mw.graph.node.remove(quant_node)
        


class DoryResidualQuantParser(BaseTrasformation):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)

    def apply(self, mw: ModelWrapper):
        quant_nodes = [node for node in mw.graph.node if node.op_type == "Add"]
        
        # Iterate in REVERSE to avoid index/dependency issues
        for node in reversed(quant_nodes):
            merge_add_quant(mw, node)
            
        return mw, False