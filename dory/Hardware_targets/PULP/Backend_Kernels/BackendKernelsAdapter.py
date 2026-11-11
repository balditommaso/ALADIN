import os
from typing import List

from dory.Parsers.HW_node import HW_node


class PulpMixedAdapter:
    """
    Kernel files of a layer from pulp-nn-mixed, XpulpV2 (mixed-sw).
    constant_bits (BNRelu_bits) selects the 32bit or 64bit flavour of the BN parameters.
    """

    def __init__(self, node: HW_node, constant_bits: int):
        self.node = node
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pulp-nn-mixed", "XpulpV2", f"{constant_bits}bit")
        self._src_dir = os.path.join(root, "src")
        self._inc_dir = os.path.join(root, "include")


    def get_inc_files(self) -> List[str]:
        return [os.path.join(self._inc_dir, f) for f in sorted(os.listdir(self._inc_dir)) if f.endswith(".h")]


    def get_src_files(self) -> List[str]:
        in_bits = str(self.node.get_parameter("input_activation_bits"))
        out_bits = str(self.node.get_parameter("output_activation_bits"))
        in_type = self.node.get_parameter("input_activation_type")[0]
        out_type = self.node.get_parameter("output_activation_type")[0]

        out = "_" + out_type + out_bits
        in_out = "_" + in_type + in_bits + out

        src_files = []

        assert isinstance(self.node.name, str)
        assert isinstance(self.node.op_type, str)

        if "Addition" in self.node.name:
            in1_in2_out = (
                "_"
                + in_type
                + in_bits
                + "_"
                + self.node.get_parameter("second_input_activation_type")[0]
                + str(self.node.get_parameter("second_input_activation_bits"))
                + "_"
                + out_type
                + out_bits
            )
            src_files.append(f"Add/pulp_nn_add{in1_in2_out}.c")
        elif "Pool" in self.node.name and "Max" in self.node.op_type:
            # a maxpool that requantizes or changes precision: pulp_nn_maxpool_<in>_<out>
            # (same condition as layer_L2_c_pooling_template.c.t); otherwise the plain kernel
            requant = "outshift" in self.node.constant_names or (in_type, in_bits) != (out_type, out_bits)
            src_files.append(f"Pooling/MaxPool/pulp_nn_maxpool{in_out if requant else out}.c")
        elif "Pool" in self.node.name and (
            "Avg" in self.node.op_type or "Average" in self.node.op_type
        ):
            src_files.append(f"Pooling/AvgPool/pulp_nn_avgpool{in_out}.c")

        in_out_weights = (
            "_"
            + in_type
            + in_bits
            + "_"
            + out_type
            + out_bits
            + "_"
            + self.node.get_parameter("weight_type")[0]
            + str(self.node.get_parameter("weight_bits"))
        )
        lut = "_lut" if self.node.implementation == "lut" else ""
        if "Conv" in self.node.name and self.node.group > 1:
            src_files.append(f"Depthwise/pulp_nn_depthwise{lut}{in_out_weights}.c")
        elif "Conv" in self.node.name and self.node.group == 1:
            src_files.append(f"Convolution/pulp_nn_conv{lut}{in_out_weights}.c")
        elif "FullyConnected" in self.node.name and self.node.output_activation_bits == 32:
            src_files.append(f"LinearNoQuant/pulp_nn_linear{lut}{in_out_weights}.c")
        elif "FullyConnected" in self.node.name:
            src_files.append(f"LinearQuant/pulp_nn_linear{lut}{in_out_weights}.c")

        if ("Conv" in self.node.name or "FullyConnected" in self.node.name) and \
            self.node.get_parameter("output_activation_bits") != 32:
            # the XpulpV2 conv/linear kernels unpack their input to 8 bit before the matmul
            in_out_weights = (
                "_"
                + in_type
                + "8"
                + "_"
                + out_type
                + out_bits
                + "_"
                + self.node.get_parameter("weight_type")[0]
                + str(self.node.get_parameter("weight_bits"))
            )
            src_files.append(f"MatrixMultiplication/pulp_nn_matmul{lut}{in_out_weights}.c")

        return [os.path.join(self._src_dir, file) for file in src_files]
