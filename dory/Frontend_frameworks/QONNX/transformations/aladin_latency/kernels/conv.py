from __future__ import annotations

from math import ceil
from typing import Any, Dict, List, Mapping

from ..config import ExecutionConfig, KernelCostModel
from ..descriptors import CoreWork, KernelComputeSpec, PartitionMode
from ..hardware import get_peak_mac_per_cycle_per_core
from ..utils import floor_log2
from .depthwise import estimate_depthwise_compute
from .lut import is_lut, lut_product_cycles


def partition_pulp_nn_spatial(kernel: KernelComputeSpec, num_cores: int) -> List[CoreWork]:
    """Mirror the supplied PULP-NN convolution partitioning."""
    out_h = kernel.output_height
    out_w = kernel.output_width
    extra_chunk = out_h & num_cores - 1 != 0
    split_width = extra_chunk and out_w > 1 and (num_cores > 1)
    result: List[CoreWork] = []
    for core_id in range(num_cores):
        if split_width:
            reduced_cores = num_cores >> 1
            log2_cores = floor_log2(reduced_cores)
            reduced_core_id = core_id >> 1
            section = core_id & 1
            reduced_width = out_w >> 1
            odd_width = out_w & 1
            extra_reduced = out_h & reduced_cores - 1 != 0
            x_start = section * reduced_width
            x_stop = reduced_width + section * (reduced_width + odd_width)
        else:
            log2_cores = floor_log2(num_cores)
            reduced_core_id = core_id
            extra_reduced = extra_chunk
            x_start = 0
            x_stop = out_w
        chunk = (out_h >> log2_cores) + int(extra_reduced)
        y_start = min(chunk * reduced_core_id, out_h)
        y_stop = min(y_start + chunk, out_h)
        pixels = max(0, y_stop - y_start) * max(0, x_stop - x_start)
        result.append(CoreWork(core_id=core_id, output_y_start=y_start, output_y_stop=y_stop, output_x_start=x_start, output_x_stop=x_stop, output_pixels=pixels, macs=pixels * kernel.macs_per_output_pixel))
    return result


def partition_balanced_output_pixels(kernel: KernelComputeSpec, num_cores: int) -> List[CoreWork]:
    base = kernel.output_pixels // num_cores
    remainder = kernel.output_pixels % num_cores
    result: List[CoreWork] = []
    cursor = 0
    for core_id in range(num_cores):
        pixels = base + int(core_id < remainder)
        result.append(
            CoreWork(
                core_id=core_id, 
                output_y_start=0, 
                output_y_stop=0, 
                output_x_start=cursor, 
                output_x_stop=cursor + pixels, 
                output_pixels=pixels, 
                macs=pixels * kernel.macs_per_output_pixel
            )
        )
        cursor += pixels
    return result


def partition_kernel_work(kernel: KernelComputeSpec, num_cores: int, mode: PartitionMode) -> List[CoreWork]:
    if mode == 'ideal_balanced':
        return partition_balanced_output_pixels(kernel, num_cores)
    if kernel.partition_strategy == 'pulp_nn_spatial':
        return partition_pulp_nn_spatial(kernel, num_cores)
    if kernel.partition_strategy == 'balanced_output_pixels':
        return partition_balanced_output_pixels(kernel, num_cores)
    if kernel.partition_strategy == 'single_core':
        return [
            CoreWork(
                core_id=core_id, 
                output_y_start=0, 
                output_y_stop=kernel.output_height, 
                output_x_start=0, 
                output_x_stop=kernel.output_width, 
                output_pixels=kernel.output_pixels if core_id == 0 else 0, 
                macs=kernel.total_macs if core_id == 0 else 0
            ) for core_id in range(num_cores)
        ]
    raise ValueError(f'unsupported partition strategy: {kernel.partition_strategy}')


def leftover_pixels(work: CoreWork) -> int:
    """
    The output pixels of a core that pulp_nn_conv_* computes alone: it pairs the pixels of each output row in the
    matrix multiplication, and computes the last pixel of a row with an odd number of them channel by channel
    """
    rows = work.output_y_stop - work.output_y_start
    columns = work.output_x_stop - work.output_x_start
    return rows * (columns % 2) if rows > 0 else work.output_pixels % 2


def conv_work_for_core(kernel: KernelComputeSpec, work: CoreWork) -> Dict[str, int]:
    """
    The work of one core in pulp_nn_conv_* (Supplementary B.2): its products (MACs, or lookups in a LUT kernel) of the
    pixels computed in pairs and of the leftover pixels computed alone, the im2col rows it copies (one per output pixel
    and kernel row) and its output values
    """
    single = leftover_pixels(work)
    per_pixel = kernel.output_channels * kernel.reduction_size
    return {
        'products': (work.output_pixels - single) * per_pixel,
        'single_products': single * per_pixel,
        'im2col_rows': work.output_pixels * kernel.kernel_height,
        'outputs': work.output_pixels * kernel.output_channels,
    }


def conv_cycles(kernel: KernelComputeSpec, work: Mapping[str, int], cost: KernelCostModel) -> float:
    """
    one core's cycles: its work times the cost per unit, plus the cost of the call (a lookup costs the same whether
    its pixel is paired or not: the lookup routine does not reuse operands across pixels)
    """
    if is_lut(kernel):
        products = (work['products'] + work['single_products']) * lut_product_cycles(kernel, cost)
    else:
        products = (work['products'] * cost.mac('conv', kernel.weight_bits)
                    + work['single_products'] * cost.mac('conv_single', kernel.weight_bits))
    return (products + work['im2col_rows'] * cost.conv_im2col_row + work['outputs'] * cost.conv_output
            + cost.conv_call)


def estimate_grouped_compute_fallback(
    kernel: KernelComputeSpec,
    graph_macs: int,
    hw_spec: Mapping[str, Any],
    execution: ExecutionConfig,
    peak_key: str,
    cost: KernelCostModel,
) -> Dict[str, Any]:
    cluster_peak = float(hw_spec['peak MAC/cycle'][peak_key])
    active_cores = min(execution.num_cores, max(1, kernel.output_channels))
    scaled_peak = cluster_peak * active_cores / max(1, execution.num_cores)
    mac_lower = ceil(graph_macs / max(1e-9, scaled_peak))
    efficiency = cost.grouped_fallback_efficiency
    cycles = ceil(graph_macs / max(1e-9, scaled_peak * efficiency))
    return {
        'model': 'group_aware_mac_fallback',
        'kernel_name': kernel.name,
        'kernel_kind': kernel.kernel_kind,
        'requested_cores': execution.num_cores,
        'active_cores': active_cores,
        'mac_lower_bound_cycles': mac_lower,
        'cycles': cycles,
        'core_results': [],
    }


def estimate_compute(
    kernel: KernelComputeSpec,
    hw_spec: Mapping[str, Any],
    execution: ExecutionConfig,
    cost: KernelCostModel,
    peak_key: str,
    partition_mode: PartitionMode,
) -> Dict[str, Any]:
    if kernel.is_depthwise:
        return estimate_depthwise_compute(kernel, hw_spec, execution, cost, peak_key)
    if kernel.is_grouped:
        return estimate_grouped_compute_fallback(kernel, kernel.total_macs, hw_spec, execution, peak_key, cost)

    lut = is_lut(kernel)
    peak_per_core = get_peak_mac_per_cycle_per_core(hw_spec, peak_key, kernel)
    core_results = []
    for item in partition_kernel_work(kernel, execution.num_cores, partition_mode):
        work = conv_work_for_core(kernel, item) if item.active else {}
        core_results.append({
            "core_id": item.core_id,
            "active": item.active,
            "output_pixels": item.output_pixels,
            "macs": item.macs,
            "output_range": {"y": (item.output_y_start, item.output_y_stop),
                             "x": (item.output_x_start, item.output_x_stop)},
            "work": work,
            "mac_lower_bound_cycles": ceil(item.macs / peak_per_core) if item.active and not lut else 0,
            "cycles": ceil(conv_cycles(kernel, work, cost)) if item.active else 0,
        })

    critical = max(core_results, key=lambda item: item["cycles"])
    return {
        "model": "conv_work_times_unit_costs",
        "implementation": "lut" if lut else "mac",
        "kernel_name": kernel.name,
        "requested_cores": execution.num_cores,
        "active_cores": sum(item["active"] for item in core_results),
        "peak_mac_per_cycle_per_core": peak_per_core,
        "partition_mode": partition_mode,
        "mac_lower_bound_cycles": max(item["mac_lower_bound_cycles"] for item in core_results),
        "lut_lookup_operations": kernel.total_macs if lut else 0,
        "cycles": critical["cycles"],
        "critical_core": critical["core_id"],
        "core_results": core_results,
    }