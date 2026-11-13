"""
Channel concat, channel split and channel shuffle (ShuffleNetV2): operations that only move integers, as long as
no requantization surrounds them (model_zoo's toy models and ShuffleNetV2 are exported that way: see
model_zoo/models/toy.py). Two transformations:

- DoryConcatQuantCheck, while the activation Quant nodes still exist: a Concat must join tensors on the channel
  axis with the same scale, zero point, bit width and signedness, otherwise it is not a pure data movement.
- DoryDataMovementParser, after shape inference: rewrites them into the nodes DORY maps to layers, in their own
  ONNX domain ("dory": ONNX's shape inference must not take them for its own ops, ONNX has a different Split):
    Slice on the channels                        -> DoryChannelSplit(start, end)          DORY "Split"
    Reshape [N,g,C/g,H,W] -> Transpose [0,2,1,3,4] -> Reshape [N,C,H,W]
                                                 -> DoryChannelShuffle(groups)            DORY "ChannelShuffle"
    Concat on the channels                       -> Concat(channels = each input's count)  DORY "Concat"
"""
from typing import *

import numpy as np
from onnx import helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.basic import get_by_name

from dory.Frontend_frameworks.QONNX.transformations.base import BaseTrasformation

DOMAIN = "dory"
CHANNEL_AXIS = 1
# operations that move data without changing its quantization: walked through to find a tensor's quantizer (here,
# and for free in the scale lookups of record_out_scale and dory_quant_parser). Concat: its inputs share the
# quantization (DoryConcatQuantCheck), so the first one stands for all.
DATA_MOVEMENT = ("Slice", "Reshape", "Transpose", "Concat", "MaxPool", "Flatten",
                 "DoryChannelSplit", "DoryChannelShuffle")


def _channel_axis(axis: int, rank: int) -> bool:
    return axis % rank == CHANNEL_AXIS


def activation_quant(mw: ModelWrapper, tensor: str):
    """The Quant node that sets the integers of `tensor`, walking back through data movement (else None)."""
    node = mw.find_producer(tensor)
    while node is not None and node.op_type in DATA_MOVEMENT:
        node = mw.find_producer(node.input[0])
    return node if node is not None and node.op_type == "Quant" else None


def quant_format(mw: ModelWrapper, quant) -> tuple:
    """What the integers of a Quant output mean: scale, zero point, bit width, signedness."""
    return (
        np.asarray(mw.get_initializer(quant.input[1])).tolist(),
        np.asarray(mw.get_initializer(quant.input[2])).tolist(),
        int(mw.get_initializer(quant.input[3])),
        bool(get_by_name(quant.attribute, "signed").i),
    )


class DoryConcatQuantCheck(BaseTrasformation):
    """Every Concat joins channels of tensors quantized the same way (run before DoryQuantParser)."""

    def apply(self, mw: ModelWrapper) -> Tuple[ModelWrapper, bool]:
        for node in mw.graph.node:
            if node.op_type != "Concat":
                continue
            rank = len(mw.get_tensor_shape(node.output[0]))
            if not _channel_axis(get_by_name(node.attribute, "axis").i, rank):
                raise NotImplementedError(f"{node.name}: concat on axis {get_by_name(node.attribute, 'axis').i}, "
                                          f"only the channel axis is supported")
            formats = []
            for tensor in node.input:
                quant = activation_quant(mw, tensor)
                if quant is None:
                    raise NotImplementedError(f"{node.name}: input {tensor} has no quantizer to check")
                formats.append(quant_format(mw, quant))
            if any(f != formats[0] for f in formats[1:]):
                raise NotImplementedError(
                    f"{node.name}: inputs quantized differently (scale, zero point, bits, signed: {formats}); "
                    f"a concat is a pure data movement only on the same quantization")
        return mw, False


class DoryDataMovementParser(BaseTrasformation):
    """Rewrites channel split, channel shuffle and concat into DORY's nodes (run after InferShapes)."""

    def apply(self, mw: ModelWrapper) -> Tuple[ModelWrapper, bool]:
        if not any(o.domain == DOMAIN for o in mw.model.opset_import):
            mw.model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
        for node in list(mw.graph.node):
            if node.op_type == "Slice":
                self.split(mw, node)
            elif node.op_type == "Transpose":
                self.shuffle(mw, node)
        for node in mw.graph.node:
            if node.op_type == "Concat":
                channels = [int(mw.get_tensor_shape(t)[CHANNEL_AXIS]) for t in node.input]
                node.attribute.append(helper.make_attribute("channels", channels))
        return mw, False

    @staticmethod
    def _constant(mw: ModelWrapper, node, index: int):
        if len(node.input) <= index or node.input[index] == "":
            return None
        value = mw.get_initializer(node.input[index])
        if value is None:
            raise NotImplementedError(f"{node.name}: input {index} is not a constant")
        return np.asarray(value).astype(np.int64).ravel()

    def split(self, mw: ModelWrapper, node) -> None:
        shape = mw.get_tensor_shape(node.input[0])
        starts, ends = self._constant(mw, node, 1), self._constant(mw, node, 2)
        axes, steps = self._constant(mw, node, 3), self._constant(mw, node, 4)
        if axes is None or len(axes) != 1 or not _channel_axis(int(axes[0]), len(shape)):
            raise NotImplementedError(f"{node.name}: slice on axes {axes}, only a channel range is supported")
        if steps is not None and any(steps != 1):
            raise NotImplementedError(f"{node.name}: slice with steps {steps}, only contiguous channels")
        channels = int(shape[CHANNEL_AXIS])
        start, end = (int(np.clip(v + channels if v < 0 else v, 0, channels)) for v in (starts[0], ends[0]))
        if end <= start:
            raise NotImplementedError(f"{node.name}: empty channel range [{start}, {end})")
        split = helper.make_node("DoryChannelSplit", [node.input[0]], [node.output[0]], name=node.name,
                                 domain=DOMAIN, start=start, end=end)
        mw.graph.node.insert(list(mw.graph.node).index(node), split)
        mw.graph.node.remove(node)

    def shuffle(self, mw: ModelWrapper, transpose) -> None:
        """Reshape [N,g,C/g,H,W] -> Transpose [0,2,1,3,4] -> Reshape [N,C,H,W], each tensor used only there."""
        perm = get_by_name(transpose.attribute, "perm")
        first = mw.find_producer(transpose.input[0])
        consumers = mw.find_consumers(transpose.output[0]) or []
        if perm is None or list(perm.ints) != [0, 2, 1, 3, 4] or first is None or first.op_type != "Reshape" \
                or len(consumers) != 1 or consumers[0].op_type != "Reshape":
            raise NotImplementedError(f"{transpose.name}: only ShuffleNet's channel shuffle "
                                      f"(Reshape -> Transpose [0, 2, 1, 3, 4] -> Reshape) is supported")
        last = consumers[0]
        in_shape, out_shape = mw.get_tensor_shape(first.input[0]), mw.get_tensor_shape(last.output[0])
        grouped = mw.get_tensor_shape(first.output[0])
        if len(in_shape) != 4 or list(in_shape) != list(out_shape) or len(grouped) != 5 \
                or grouped[1] * grouped[2] != in_shape[1] or list(grouped[3:]) != list(in_shape[2:]) \
                or len(mw.find_consumers(first.output[0]) or []) != 1:
            raise NotImplementedError(f"{transpose.name}: Reshape -> Transpose -> Reshape that is not a channel "
                                      f"shuffle ({in_shape} -> {grouped} -> {out_shape})")
        shuffle = helper.make_node("DoryChannelShuffle", [first.input[0]], [last.output[0]], name=transpose.name,
                                   domain=DOMAIN, groups=int(grouped[1]))
        mw.graph.node.insert(list(mw.graph.node).index(first), shuffle)
        for node in (first, transpose, last):
            mw.graph.node.remove(node)
