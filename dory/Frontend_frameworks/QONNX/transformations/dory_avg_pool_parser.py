import numpy as np
from copy import deepcopy
from onnx import helper, numpy_helper, TensorProto
from qonnx.core.modelwrapper import ModelWrapper
from dory.Frontend_frameworks.QONNX.transformations.base import BaseTrasformation
from dory.Frontend_frameworks.QONNX.transformations.fold_static_quant import *
from qonnx.util.basic import get_by_name
from typing import *



class DoryAvgPoolQuantParser(BaseTrasformation):
    """
    QONNX Trunc after an average pool (Brevitas TruncAvgPool2d) is not implemented.
    The average pools model_zoo exports (nn.AvgPool2d / nn.AdaptiveAvgPool2d -> Flatten -> Quant) 
    go through DoryQuantParser, which folds the 1/N of the window into the requant (avg_pool_window).
    """

    def __init__(self, verbose: bool = False):
        super().__init__(verbose)


    def apply(self, model: ModelWrapper) -> Tuple[ModelWrapper, bool]:
        for node in model.graph.node:
            if node.op_type == "Trunc":
                raise NotImplementedError(
                    f"{node.name}: QONNX Trunc (Brevitas TruncAvgPool2d) is not supported; export the average "
                    "pool as nn.AvgPool2d / nn.AdaptiveAvgPool2d followed by a quantizer"
                )
        return (model, False)
