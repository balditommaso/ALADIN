from __future__ import annotations

from math import ceil
from typing import Any, Dict, List, Mapping

from ..config import ExecutionConfig, KernelCostModel
from ..descriptors import DepthwiseCoreWork, KernelComputeSpec
from ..hardware import get_peak_mac_per_cycle_per_core
from ..utils import floor_log2
from .lut import is_lut, lut_product_cycles


def channels_per_group(kernel: KernelComputeSpec) -> int:
    """
    pulp_nn_depthwise_* processes together the channels that share a byte of its most packed tensor:
    G = 8 / min(b_x, b_w, b_y) (u8_u8_i8: 1, u4_u4_i4: 2, u8_u8_i2: 4)
    """
    return 8 // min(kernel.input_bits, kernel.weight_bits, kernel.output_bits)


def partition_pulp_nn_depthwise_channels(
    kernel: KernelComputeSpec,
    num_cores: int,
) -> List[DepthwiseCoreWork]:
    """Mirror the depthwise kernel's partition: groups of G channels in chunks over the cores."""
    group = channels_per_group(kernel)
    group_count = ceil(kernel.output_channels / group)
    if group_count <= 0:
        return []
    log2_cores = floor_log2(num_cores)
    chunk = (group_count >> log2_cores) + int(
        (group_count & (num_cores - 1)) != 0
    )
    result: List[DepthwiseCoreWork] = []
    kernel_size = kernel.kernel_height * kernel.kernel_width
    outputs_per_group = kernel.output_height * kernel.output_width * group
    for core_id in range(num_cores):
        start = min(chunk * core_id, group_count)
        stop = min(start + chunk, group_count)
        groups = max(0, stop - start)
        result.append(
            DepthwiseCoreWork(
                core_id=core_id,
                start_pair=start,
                stop_pair=stop,
                channel_pairs=groups,           # channel groups of G (pairs for 4-bit kernels)
                output_values=groups * outputs_per_group,
                macs=groups * outputs_per_group * kernel_size,
            )
        )
    return result


def depthwise_work_for_core(kernel: KernelComputeSpec, work: DepthwiseCoreWork) -> Dict[str, int]:
    """
    The work of one core in pulp_nn_depthwise_* (Supplementary B.2), for its groups of G channels: the products (k_h
    k_w per output value: MACs, or lookups in a LUT kernel), the elements of the im2col strips (one strip of
    (H_in + p_top + p_bottom) x k_w per channel and output column: the kernel writes the padding rows as zeros), the
    output columns of each group (an iteration of the loop that builds the group's strips) and the output values
    """
    channels = work.channel_pairs * channels_per_group(kernel)
    outputs = channels * kernel.output_height * kernel.output_width
    padded_rows = kernel.input_height + kernel.padding_top + kernel.padding_bottom
    return {
        'products': outputs * kernel.kernel_height * kernel.kernel_width,
        'strip_elements': channels * kernel.output_width * padded_rows * kernel.kernel_width,
        'columns': work.channel_pairs * kernel.output_width,
        'outputs': outputs,
    }


def depthwise_cycles(kernel: KernelComputeSpec, work: Mapping[str, int], cost: KernelCostModel) -> float:
    """one core's cycles: its work times the cost per unit, plus the cost of the call"""
    product = lut_product_cycles(kernel, cost) if is_lut(kernel) else cost.mac('depthwise', kernel.weight_bits)
    return (work['products'] * product + work['strip_elements'] * cost.depthwise_strip_element
            + work['columns'] * cost.depthwise_column + work['outputs'] * cost.depthwise_output
            + cost.depthwise_call)


def estimate_depthwise_compute(
    kernel: KernelComputeSpec,
    hw_spec: Mapping[str, Any],
    execution: ExecutionConfig,
    cost: KernelCostModel,
    peak_key: str,
) -> Dict[str, Any]:
    work = partition_pulp_nn_depthwise_channels(kernel, execution.num_cores)
    active_cores = sum(item.active for item in work)
    peak_per_core = get_peak_mac_per_cycle_per_core(hw_spec, peak_key, kernel)
    core_results: List[Dict[str, Any]] = []
    for item in work:
        units = depthwise_work_for_core(kernel, item) if item.active else {}
        core_results.append({
            'core_id': item.core_id,
            'active': item.active,
            'channel_pair_range': (item.start_pair, item.stop_pair),
            'channel_pairs': item.channel_pairs,
            'output_values': item.output_values,
            'macs': item.macs,
            'work': units,
            'mac_lower_bound_cycles': ceil(item.macs / peak_per_core) if item.active else 0,
            'cycles': ceil(depthwise_cycles(kernel, units, cost)) if item.active else 0,
        })
    critical = max(core_results, key=lambda item: item['cycles'])
    return {
        'model': 'depthwise_work_times_unit_costs',
        'kernel_name': kernel.name,
        'kernel_kind': kernel.kernel_kind,
        'requested_cores': execution.num_cores,
        'active_cores': active_cores,
        'peak_mac_per_cycle_per_core': peak_per_core,
        'mac_lower_bound_cycles': max(item['mac_lower_bound_cycles'] for item in core_results),
        'cycles': critical['cycles'],
        'critical_core': critical['core_id'],
        'core_results': core_results,
    }
