"""
Data-movement layers (ChannelShuffle, Copy; PULP_L2's layer_L2_c_data_movement_template.c.t): rows of whole pixels go
L2 -> L1, a shuffle permutes them into an output tile (the cores take one slice of the tile's pixels each), and they go
back L1 -> L2. Per tile: one transfer in, one out (on the generic links, Supplementary Eq. B.3), the permutation, and
the barriers between them; no overlap is credited (the template double buffers when L1 has room).
"""
from __future__ import annotations

from math import ceil
from typing import Any, Dict, List, Mapping

from ..config import ControlCostModel, ExecutionConfig, KernelCostModel, LinkModel
from ..descriptors import DMATransferSpec
from ..dma import estimate_dma_transfer

DATA_MOVEMENT_LAYERS = ("ChannelShuffle", "Copy")


def is_data_movement(node: Any) -> bool:
    return str(getattr(node, "name", "")).rstrip("0123456789") in DATA_MOVEMENT_LAYERS


def estimate_data_movement(node: Any, execution: ExecutionConfig, links: Mapping[str, LinkModel],
                           cost: KernelCostModel, control: ControlCostModel) -> Dict[str, Any]:
    """compute, transfers and control of one data-movement layer, with the template's keywords (PULP_L2 C_Parser)"""
    bits = int(node.input_activation_bits)
    channels = int(node.input_channels)
    pixel_byte = channels * bits // 8
    x_h, x_w = (int(d) for d in node.input_dimensions)
    x_stride_c = node.view_in[0][1] or pixel_byte          # a channel view's pixel stride; contiguous otherwise
    y_stride_c = node.view_out[1] or pixel_byte
    tile_h = int(node.tiling_dimensions["L1"]["input_dimensions"][1])
    shuffle = str(node.name).startswith("ChannelShuffle")
    single_buffered = int(getattr(node, "double_buffering", 2)) == 1
    per_channel = cost.shuffle_cycles_per_channel_8bit if bits == 8 else cost.shuffle_cycles_per_channel_subbyte

    transfers: List[DMATransferSpec] = []
    compute = 0.0
    barriers = 1                                            # the last one, after the final write back
    tiles = [min(tile_h, x_h - row) for row in range(0, x_h, tile_h)]
    for t, rows in enumerate(tiles):
        transfers.append(DMATransferSpec(name="input", direction="L2_TO_L1", number_of_2d_copies=rows,
                                         number_of_1d_copies=x_w, length_1d_copy=pixel_byte,
                                         stride_2d=x_w * x_stride_c, stride_1d=x_stride_c))
        transfers.append(DMATransferSpec(name="output", direction="L1_TO_L2", number_of_2d_copies=rows,
                                         number_of_1d_copies=x_w, length_1d_copy=pixel_byte,
                                         stride_2d=x_w * y_stride_c, stride_1d=y_stride_c))
        barriers += 1 + int(single_buffered and t > 0)      # after the rows are in (and the previous ones out)
        if shuffle:
            pixels_per_core = ceil(rows * x_w / execution.num_cores)
            compute += pixels_per_core * (channels * per_channel + cost.shuffle_pixel_overhead_cycles)
            barriers += 1                                   # after the permutation
    dma = [estimate_dma_transfer(transfer, execution, links) for transfer in transfers]
    control_cycles = (control.layer_fixed_overhead_cycles + barriers * control.team_barrier_cycles
                      + control.dma_allocate_cycles + control.dma_free_cycles)
    return {
        "compute": {"model": "data_movement", "cycles": int(ceil(compute)), "mac_lower_bound_cycles": 0,
                    "active_cores": execution.num_cores, "core_results": []},
        "dma": {"transfers": dma, "cycles": sum(item["cycles"] for item in dma)},
        "control_cycles": control_cycles,
        "tiles": len(tiles),
    }
