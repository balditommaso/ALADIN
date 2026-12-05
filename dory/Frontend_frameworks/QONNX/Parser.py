# Libraries
import os
import shutil
from typing import *

import onnx as on
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.cleanup import cleanup_model

# Trasformations
from dory.Frontend_frameworks.QONNX.transformations.dory_config_generator import DoryConfigParser
from dory.Frontend_frameworks.QONNX.transformations.fold_static_quant import FoldStaticQuant
from dory.Frontend_frameworks.QONNX.transformations.record_out_scale import RecordOutScale
from dory.Frontend_frameworks.QONNX.transformations.dory_quant_parser import DoryQuantParser
from dory.Frontend_frameworks.QONNX.transformations.dory_residual_parser import DoryResidualQuantParser
from dory.Frontend_frameworks.QONNX.transformations.dory_avg_pool_parser import DoryAvgPoolQuantParser
from dory.Frontend_frameworks.QONNX.transformations.dory_flatten_parser import DoryFlattenParser
from dory.Frontend_frameworks.QONNX.transformations.dory_data_movement_parser import (
    DoryConcatQuantCheck,
    DoryDataMovementParser,
)
from dory.Frontend_frameworks.QONNX.transformations.rename_tensors import RenameTensorsSequentially


# DORY modules
from dory.Frontend_frameworks.Quantlab.Parser import onnx_manager as Quantlab_onnx_manager


class onnx_manager(Quantlab_onnx_manager):
    
    def __init__(
        self, 
        onnx_path: str, 
        config_file: Dict[str, Any],
        net_prefix: str = "", 
        log: str = "./logs/QONNX",      # not DORY's logs/Frontend, which its Printer empties right after
        verbose: bool = False
    ):
        print("")
        print("###################################")
        print("## DORY GENERAL PARSING OF QONNX ##")
        print("## FINAL RAPRESENTATION: DORY IR ##")
        print("###################################")
        self.log_dir = os.path.join(log, "onnx_files/")
        shutil.rmtree(self.log_dir, ignore_errors=True)
        os.makedirs(self.log_dir)
        model = ModelWrapper(on.load(onnx_path))
        model = cleanup_model(model, override_inpsize=1)
        model.save(os.path.join(self.log_dir, "A_QONNX_cleanup.onnx"))
        model = model.transform(RecordOutScale(verbose=verbose))
        model = model.transform(FoldStaticQuant(verbose=verbose))
        model.save(os.path.join(self.log_dir, "B_QONNX_fold_static_quant.onnx"))
        model = model.transform(DoryConfigParser(config=config_file, code_size=150000, verbose=verbose))
        model.save(os.path.join(self.log_dir, "C_QONNX_remove_input_quant.onnx"))
        transformed_onnx_path = os.path.join(self.log_dir, "D_QONNX_parse_quant_act.onnx")
        model = model.transform(DoryConcatQuantCheck(verbose=verbose))      # needs the activation Quant nodes
        model = model.transform(DoryResidualQuantParser())
        model = model.transform(DoryQuantParser(verbose=verbose))
        model = model.transform(DoryAvgPoolQuantParser(verbose=verbose))
        model = model.transform(InferShapes())
        model = model.transform(DoryDataMovementParser(verbose=verbose))    # needs the shapes; before Flatten
        model = model.transform(DoryFlattenParser(verbose=verbose))
        model = model.transform(RenameTensorsSequentially(verbose=verbose))

        model.save(transformed_onnx_path)
        print("QONNX conversion complete!\nValidation...")

        super().__init__(transformed_onnx_path, config_file, net_prefix)
