from dory.Hardware_targets.PULP.Common import onnx_manager_PULP
from dory.Hardware_targets.PULP.PULP_gvsoc.HW_Parser import onnx_manager as onnx_manager_gvsoc
from dory.Hardware_targets.PULP.Common.memory_plan import plan_activations
from dory.Hardware_targets.PULP.Common.views import DATA_MOVEMENT_LAYERS, resolve_views
from dory.Parsers.Parser_HW_to_C import Parser_HW_to_C
import os


class NotSchedulable(ValueError):
    """The network cannot run on the target: its memory does not fit, whatever the code size."""


# PULP_gvsoc without L3 (e.g. for the ZCU102 FPGA): same pattern rewriter and tiler, HW_description.json (2 memory
# levels) read from this folder. With 2 levels the tilers only tile L2 -> L1. The L2 activations follow a static
# memory plan (Common/memory_plan.py), decided here after tiling, on the whole graph: where each tensor lives in
# the activation buffer, and whether everything fits at all. The tiler cannot decide that: it works one layer at a
# time, and what fits depends on what else is alive in the execution order.
class onnx_manager(onnx_manager_gvsoc):
    # the data movement layers (Common/views.py): a ChannelShuffle, a Copy where a Concat input cannot stay in place
    LAYERS_SUPPORTED = onnx_manager_gvsoc.LAYERS_SUPPORTED + list(DATA_MOVEMENT_LAYERS)

    def get_file_path(self):
        return "/".join(os.path.realpath(__file__).split("/")[:-1])

    def mapping_to_HW_nodes(self) -> None:
        # Concat / Split become placements (Common/views.py) and leave the graph, Copy layers may join it: here,
        # right after the base parser has fixed the execution order with them still in it, before the pattern
        # rewriter fuses the rest. PULP_gvsoc's override, which refuses these operations, is skipped on purpose.
        self.DORY_Graph, self.views = resolve_views(self.DORY_Graph)
        onnx_manager_PULP.mapping_to_HW_nodes(self)

    def add_tensors_memory_occupation_and_MACs(self) -> None:
        super().add_tensors_memory_occupation_and_MACs()
        for node in self.DORY_Graph:        # the base parser sizes the compute layers only
            if node.name in DATA_MOVEMENT_LAYERS:
                node.add_memory_and_MACs()

    def full_graph_parsing(self):
        self.views = {}
        graph = super().full_graph_parsing()
        plan = plan_activations(graph, self.views)
        self.check_schedulable(graph, plan)
        for node in graph:
            # what the C parser renders: main.c's buffer size, network.c's offsets per layer
            node.activation_buffer_size = plan.size
            node.plan_output_offset = plan.address(node.output_index)
            # in the node's input order: input_indexes[0] is the tensor the expected input checksum is computed
            # on (integer_reference.set_checksums); an Addition's two inputs share the scale (dory_residual_parser),
            # so which one is "first" does not change its result. -1: the network input (L2_input_h), not in the
            # activation buffer.
            node.plan_input_offsets = [plan.address(t) for t in node.input_indexes]
            self.set_view_strides(node)
        return graph

    def set_view_strides(self, node) -> None:
        """
        A layer reading or writing a channel view moves each pixel with its root's stride: the layer templates take
        the root's channel count for their DMA strides (x_root_channels, x2_root_channels for an Addition's second
        input, y_root_channels), network.c its (channels_byte, stride_c_byte) for the strided checksums; (0, 0):
        contiguous.
        """
        views = [self.views.get(t) for t in node.input_indexes]
        out = self.views.get(node.output_index)
        strided = lambda v: v is not None and v.strided
        if "FullyConnected" in node.name and strided(views[0]) and views[0].pixels > 1:
            raise NotImplementedError(f"{node.name}: its input is a channel view with {views[0].pixels} pixels: "
                                      f"a flattened input must be contiguous")
        for attr, view in (("x_root_channels", views[0]), ("x2_root_channels", views[1] if len(views) > 1 else None),
                           ("y_root_channels", out)):
            if strided(view):
                setattr(node, attr, view.root_channels)
                width = int((node.output_dimensions if attr == "y_root_channels" else node.input_dimensions)[1])
                if view.stride_c_byte * width >= 1 << 16:       # dory_dma.h: DMA_copy.stride_2d is 16 bits
                    raise NotImplementedError(f"{node.name}: rows of {view.stride_c_byte * width} bytes in tensor "
                                              f"{view.root} are beyond the DMA's 16-bit row stride")
        node.view_in = [(v.channels_byte, v.stride_c_byte) if strided(v) else (0, 0) for v in views]
        node.view_out = (out.channels_byte, out.stride_c_byte) if strided(out) else (0, 0)

    def check_schedulable(self, graph, plan) -> None:
        """
        Everything the app puts in L2 within the L2: the activation plan, the weights, the input and the program,
        which is everything else the linker places (code, stack, runtime data, gaps between the L2 banks): config
        "program reserved space", measured on a build of this app (dory.Utils.gvsoc.measure_program_size; until
        then 0, and the linker does the final check). A network that cannot run is refused here, with the layer
        where the activations are fullest.
        """
        l2 = self.HW_description["memory"]["L2"]["dimension"]
        weights = sum(Parser_HW_to_C.weights_bytes(node).size for node in graph)
        inputs = int(graph[0].tiling_dimensions["L2"]["input_activation_memory"]) * (graph[0].n_test_inputs or 1)
        program = int(self.config_file.get("program reserved space", 0))
        if plan.size + weights + inputs + program > l2:
            k = plan.peak_layer()
            measured = f"program {program} B" if program else "program not measured yet"
            raise NotSchedulable(
                f"not schedulable in {l2} B of L2: activations {plan.size} B + weights {weights} B + "
                f"input {inputs} B + {measured}. Activations fullest at layer {k} ({graph[k].name}): "
                f"{plan.describe(k, graph)}"
            )
