import numpy as np
import json
import os
from dory.Parsers import HW_node, Layer_node
from dory.Parsers.Parser_DORY_to_HW import Parser_DORY_to_HW
from dory.Hardware_targets.PULP.Common.Tiler.tiler_common import check_num_cores
from functools import partial



class onnx_manager_PULP(Parser_DORY_to_HW):
    
    LAYERS_SUPPORTED = [
        "Convolution",
        "Pooling",
        "FullyConnected",
        "Addition",
        "BNReluConvolution",
        "RequantPooling",
        "BNReluFullyConnected",
    ]

    def __init__(
        self, 
        graph: list[HW_node.HW_node],
        config_file: dict = None,
        num_cores: int = 8,
        L1_capacity: int = None,
        L2_capacity: int = None
    ):
        file_path = self.get_file_path()
        pattern_rewriter = self.get_pattern_rewriter()
        with open(os.path.join(file_path, "pattern_rules.json")) as f:
            rules = json.load(f)
        with open(os.path.join(file_path, "HW_description.json")) as f:
            HW_description = json.load(f)

        if L1_capacity is not None:
            HW_description["memory"]["L1"]["dimension"] = L1_capacity
            
        if L2_capacity is not None:
            HW_description["memory"]["L2"]["dimension"] = L2_capacity
        
        check_num_cores(num_cores)
        
        try:
            db = HW_description['double_buffering']
        except KeyError:
            print("onnx_manager_PULP: Key 'double_buffering' not found in HW_description.json - setting to 2")
            db = 2

        self.double_buffering = db
        
            
        tiler = self.get_tiler()
        tiler = partial(tiler, double_buffering=self.double_buffering)

        super().__init__(
            graph,
            rules,
            pattern_rewriter,
            self.LAYERS_SUPPORTED,
            HW_description,
            config_file,
            tiler,
            num_cores
        )


    def get_file_path(self):
        raise NotImplementedError("To be implemented by child class!")


    def get_pattern_rewriter(self):
        raise NotImplementedError("To be implemented by child class!")


    def get_tiler(self):
        raise NotImplementedError("To be implemented by child class!")


    def _get_weights_attr(self, node: HW_node.HW_node) -> dict:
        weights_name = None
        for name in node.constant_names:
            if name not in ["l", "k", "outshift", "outmul"]:
                if "bias" not in name:
                    weights_name = name
                    
        assert weights_name is not None, (
            f"Node  {node.name} of op {node.op_type} doesn't have weights."
        )
        
        return getattr(node, weights_name)


    def adjust_node_data_layout(self, node: HW_node.HW_node, node_id: int) -> None:
        if "FullyConnected" in node.name:
            weights = self._get_weights_attr(node)
            
            if weights["layout"] == "CinCout":
                weights["value"] = weights["value"].T
                weights["layout"] = "CoutCin"
            
            prev_node = self.DORY_Graph[node_id-1]
            if node_id != 0 and prev_node.layout == "CHW":
                temp = weights["value"]
                temp = temp.reshape(
                    node.output_channels, 
                    prev_node.output_channels, 
                    prev_node.output_dimensions[0], 
                    prev_node.output_dimensions[1]
                )
                
                temp = np.transpose(temp, (0, 2, 3, 1))
                temp = temp.flatten()
                weights["value"] = temp
                
        elif "Convolution" in node.name:
            weights = self._get_weights_attr(node)
            if weights["layout"] == "CoutCinK":
                if node.conv1d:
                    weights["value"] = weights["value"][:,:,None,:]
                
                weights["value"] = np.transpose(weights["value"], (0,2,3,1))
                weights["layout"] = "CoutKCin"


    def pad_input_channels(self) -> None:
        """
        pulp-nn-mixed needs whole bytes per HWC input pixel (C_in * in_bits) and per output-channel weight
        row (kh * kw * C_in * w_bits), e.g. a first conv on RGB with 4-bit weights has 13.5 bytes per row.
        The network-input conv gets zero input channels with zero weights (output unchanged; the C parser
        pads the input image to match); any other misaligned conv is rejected.
        """
        for i, node in enumerate(self.DORY_Graph):
            if "Convolution" not in node.name or node.group != 1:
                continue
            row = int(np.prod(node.kernel_shape)) * node.weight_bits
            aligned = lambda c: (c * node.input_activation_bits) % 8 == 0 and (c * row) % 8 == 0
            if aligned(node.input_channels):
                continue
            if i != 0:
                raise NotImplementedError(
                    f"{node.name} (layer {i}): {node.input_channels} input channels at {node.input_activation_bits}-bit "
                    f"activations / {node.weight_bits}-bit weights do not fill whole bytes"
                )
            c_in = node.input_channels
            while not aligned(c_in):
                c_in += 1
            weights = self._get_weights_attr(node)              # CoutCinK, padded along C_in
            pad = [(0, 0)] * weights["value"].ndim
            pad[1] = (0, c_in - node.input_channels)
            weights["value"] = np.pad(weights["value"], pad)
            print(f"PULP Backend: {node.name} input channels padded {node.input_channels} -> {c_in} for byte alignment")
            node.input_channels_unpadded = node.input_channels
            node.input_channels = c_in
        # outputs (= every later input) must fill whole bytes per HWC pixel too; not padded (the consumers'
        # weights would have to follow), so such a model is rejected, e.g. 5 channels at 4 bits
        for i, node in enumerate(self.DORY_Graph):
            if (node.output_channels * node.output_activation_bits) % 8:
                raise NotImplementedError(
                    f"{node.name} (layer {i}): {node.output_channels} output channels at "
                    f"{node.output_activation_bits} bits do not fill whole bytes per pixel"
                )


    def adjust_data_layout(self) -> None:
        self.pad_input_channels()
        print("\nPULP Backend: Adjusting Data Layout to HWC and CoutKCin.")
        for i, node in enumerate(self.DORY_Graph):
             self.adjust_node_data_layout(node, i)


    def check_parameters(self) -> None:
        WARNINGS =0
        for node in self.DORY_Graph:
            for key, value in node.__dict__.items():
                if (key not in HW_node.HW_node(Layer_node.Layer_node(), self.HW_description).__dict__.keys() 
                    and key not in Layer_node.Layer_node().__dict__.keys()
                    and key not in node.constant_names
                ):
                    print("WARNING: DORY Backend. Attribute {} of Node {} is not inside the predefined parameters for DORY nodes.".format(key, node.name))
                    WARNINGS += 1
                    
                if isinstance(value, list):
                    if len(value) == 0:
                        WARNINGS += 1
                        print("WARNING: DORY Backend. Attribute {} of Node {} is an empty list.".format(key, node.name))
                
                if isinstance(value, type(None)):
                    WARNINGS += 1
                    print("WARNING: DORY Backend. Attribute {} of Node {} is still not initialized.".format(key, node.name))
                    
        print("\nDORY checking of the attribute of the graph: {} WARNINGS\n".format(WARNINGS))
