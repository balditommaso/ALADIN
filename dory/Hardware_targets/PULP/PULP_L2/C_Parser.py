import os
from collections import OrderedDict

import numpy as np
from mako.template import Template

import dory.Utils.Templates_writer.writer_utils as utils
from dory.Hardware_targets.PULP.Common import C_Parser_PULP
from dory.Hardware_targets.PULP.Common.views import DATA_MOVEMENT_LAYERS


# L2-only apps (no L3, e.g. the ZCU102 FPGA): the constants and the input are L2 arrays in headers (headers/)
# instead of .hex files streamed from L3; the rest is PULP_gvsoc's (Templates, Utils_files are symlinks).
# Activations: the static memory plan the HW parser decided (PULP_L2/HW_Parser.py), rendered as is: main.c's
# buffer size, network.c's per-layer offsets (no allocator at run time).
class C_Parser(C_Parser_PULP):
    def get_file_path(self):
        return "/".join(os.path.realpath(__file__).split("/")[:-1])

    def moves_data(self, node) -> bool:
        # the names carry the layer number by now (adding_numbers_to_layers): ChannelShuffle1, Copy4
        return node.name.rstrip("0123456789") in DATA_MOVEMENT_LAYERS

    def l2_c_template(self, node, backend_library: str) -> str:
        if self.moves_data(node):
            return "layer_L2_c_data_movement_template.c.t"
        return super().l2_c_template(node, backend_library)

    def l2_template_keywords(self, node, backend_library):
        if not self.moves_data(node):
            return super().l2_template_keywords(node, backend_library)
        # the names of Layer2D_template_writer's: rows of whole pixels (Tiler_DataMovement_PULP), each pixel
        # x_stride_c_byte apart (a view's stride from the HW parser, (0, 0) when contiguous)
        bits = int(node.input_activation_bits)
        nif_byte = int(node.input_channels) * bits // 8
        x_h, x_w = (int(d) for d in node.input_dimensions)
        x_stride_c_byte, y_stride_c_byte = node.view_in[0][1] or nif_byte, node.view_out[1] or nif_byte
        x_tile_size_h = int(node.tiling_dimensions["L1"]["input_dimensions"][1])
        return OrderedDict([
            ("func_name", node.prefixed_name),
            ("flag_shuffle", int(node.name.startswith("ChannelShuffle"))),
            ("groups", int(getattr(node, "groups", 1))),
            ("nif", int(node.input_channels)),
            ("x_data_size_byte", bits),
            ("x_h", x_h),
            ("x_w", x_w),
            ("x_tile_size_nif_byte", nif_byte),
            ("x_tile_size_h", x_tile_size_h),
            ("x_tile_size_byte", x_tile_size_h * x_w * nif_byte),
            ("x_stride_c_byte", x_stride_c_byte),
            ("x_stride_w_byte", x_w * x_stride_c_byte),
            ("y_stride_c_byte", y_stride_c_byte),
            ("y_stride_w_byte", x_w * y_stride_c_byte),
            ("double_buffering", node.double_buffering),   # Tiler_DataMovement_PULP: 2, or 1 if L1 is short
        ])

    def copy_backend_files(self, node):
        if not self.moves_data(node):
            super().copy_backend_files(node)

    def l2_buffer_size(self) -> int:
        # exactly the plan: a static PI_L2 array (main.c), so the linker checks code + constants + input +
        # activations against the L2 and a model that does not fit fails to build
        return self.HWgraph[0].activation_buffer_size

    def _write_header(self, name: str, tk: OrderedDict) -> None:
        tmpl = Template(filename=os.path.join(self.get_file_path(), "headers", f"{name}.h.t"))
        with open(os.path.join(self.inc_dir, f"{tk['prefix']}{name}.h"), "w") as f:
            f.write(tmpl.render(**tk))

    def create_hex_weights_files(self):
        # Weights_<layer>[] in L2, holding the same bytes as the L3 targets' .hex files
        print("\nGenerating .h weight files.")
        data = [self.weights_bytes(node) for node in self.HWgraph]
        tk = OrderedDict([
            ("weights_vectors", [utils.print_test_vector(w, "char") for w in data]),
            ("weights_dimensions", [w.size for w in data]),
            ("DORY_HW_graph", self.HWgraph),
            ("prefix", self.HWgraph[0].prefix),
        ])
        self._write_header("weights", tk)
        self._write_header("weights_definition", tk)

    def create_hex_input(self):
        # same bytes as the L3 targets' inputs.hex (signed inputs, padded channels, sub-byte packing)
        print("\nGenerating .h input file.")
        x_in = np.concatenate([self.input_bytes(i) for i in range(self.n_inputs)])
        self._write_header("input", OrderedDict([
            ("input_values", utils.print_test_vector(x_in, "char")),
            ("dimension", len(x_in)),
            ("prefix", self.HWgraph[0].prefix),
        ]))
