import os
from collections import OrderedDict

import numpy as np
from mako.template import Template

import dory.Utils.Templates_writer.writer_utils as utils
from dory.Hardware_targets.PULP.Common import C_Parser_PULP


def l2_activation_peak(graph) -> int:
    """
    Peak bytes in use in the L2 activation buffer of an L2-only app: replays the dmalloc/dfree sequence of
    network.c.t without L3 (each layer's output; inputs and bypasses kept for the residual branches) on the two
    stacks of the directional allocator. The app measures the same peak and prints it (directional_allocator.h).
    """
    out = [int(n.tiling_dimensions["L2"]["output_activation_memory"]) for n in graph]
    inp = [int(n.tiling_dimensions["L2"]["input_activation_memory"]) for n in graph]
    b_in = [n.branch_in == 1 for n in graph]
    b_out = [n.branch_out == 1 for n in graph]
    b_change = [n.branch_change == 1 for n in graph]
    stack = [0, 0]                                      # bytes allocated in direction 0 / 1
    peak, d, bypass, left, right = 0, 1, 0, 0, 0        # main.c: initial_dir = 1
    for i in range(len(graph)):
        stack[1 - d] += out[i]                          # L2_output = dmalloc(activations_out_size[i], !dir)
        peak = max(peak, sum(stack))
        if b_in[i]:
            stack[d] -= bypass                          # dfree(bypass_dimension, dir)
        if b_out[i]:
            bypass = out[i]
        if i > 0 and not b_out[i - 1] and not b_change[i - 1]:
            stack[d] -= inp[i]                          # dfree(activations_size[i], dir)
        if i < len(graph) - 1:
            if b_out[i]:                                # direction of the branch that starts here
                left, right, end_left, z = 0, 0, False, i + 1
                while z < len(graph) and not b_in[z]:
                    if end_left:
                        right += 1
                    else:
                        left += 1
                    end_left = end_left or b_change[z]
                    z += 1
                if (left % 2 == 1 and right == 0) or (left % 2 == 0 and right > 0):
                    d = 1 - d
            if b_change[i]:
                bypass = out[i]
                if right % 2 == 1:
                    d = 1 - d
        d = 1 - d
        assert min(stack) >= 0, f"layer {i}: replay of network.c.t allocations out of sync"
    return peak


# L2-only apps (no L3, e.g. the ZCU102 FPGA): the constants and the input are L2 arrays in headers (headers/)
# instead of .hex files streamed from L3; the rest is PULP_gvsoc's (Templates, Utils_files are symlinks)
class C_Parser(C_Parser_PULP):
    def get_file_path(self):
        return "/".join(os.path.realpath(__file__).split("/")[:-1])

    def l2_buffer_size(self) -> int:
        # no code reserve: exactly the peak network.c allocates, in a static PI_L2 array (main.c), so the linker
        # checks code + constants + input + activations against the L2 and a model that does not fit fails to build
        return l2_activation_peak(self.HWgraph)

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
