from dory.Hardware_targets.PULP.PULP_gvsoc.HW_Parser import onnx_manager as onnx_manager_gvsoc
import os


# PULP_gvsoc without L3 (e.g. for the ZCU102 FPGA): same pattern rewriter and tiler, HW_description.json (2 memory
# levels) read from this folder. With 2 levels the tilers only tile L2 -> L1, so the L2 size and the code reserve
# do not affect them: the L2 activation buffer is sized by the C parser (l2_activation_peak).
class onnx_manager(onnx_manager_gvsoc):
    def get_file_path(self):
        return "/".join(os.path.realpath(__file__).split("/")[:-1])
