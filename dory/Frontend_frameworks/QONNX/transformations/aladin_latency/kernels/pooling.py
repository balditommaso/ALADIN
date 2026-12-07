from __future__ import annotations

import re

from math import ceil, log2
from typing import Any, Dict, List, Tuple

from ..config import ExecutionConfig, KernelCostModel
from ..descriptors import PoolKernelSpec


def _pool_partition_counts(work_items: int, num_cores: int) -> List[int]:
    """The rows of each core in pulp_nn_add_* and the two-pass max pool: chunks over the n_cores = min(cores, rows)
    active cores, the remainder tested against NUM_CORES - 1 (the kernels' quirk: 4 rows on 8 cores go to 2 cores)."""
    if work_items <= 0:
        return [0] * num_cores
    n_cores = min(num_cores, work_items)
    log2_cores = int(log2(n_cores)) if n_cores > 1 else 0
    chunk = (work_items >> log2_cores) + int(
        (work_items & (num_cores - 1)) != 0
    )
    counts: List[int] = []
    for core_id in range(num_cores):
        start = min(chunk * core_id, work_items)
        stop = min(start + chunk, work_items)
        counts.append(max(0, stop - start))
    return counts


def _pool_horizontal_values(kernel: PoolKernelSpec, rows: int) -> Tuple[int, int, int]:
    copy_values = 0
    compare_values = 0
    windows = 0
    for _ in range(rows):
        for out_x in range(kernel.output_width):
            nominal_start = out_x * kernel.stride_width - kernel.padding_left
            start = max(0, nominal_start)
            stop = min(kernel.input_width, nominal_start + kernel.kernel_width)
            width = max(0, stop - start)
            if width <= 0:
                continue
            copy_values += kernel.channels
            compare_values += max(0, width - 1) * kernel.channels
            windows += 1
    return copy_values, compare_values, windows


def _pool_vertical_values(kernel: PoolKernelSpec, output_rows: int, start_row: int) -> Tuple[int, int, int]:
    copy_values = 0
    compare_values = 0
    windows = 0
    for out_y in range(start_row, start_row + output_rows):
        nominal_start = out_y * kernel.stride_height - kernel.padding_top
        start = max(0, nominal_start)
        stop = min(kernel.input_height, nominal_start + kernel.kernel_height)
        height = max(0, stop - start)
        if height <= 0:
            continue
        row_values = kernel.output_width * kernel.channels
        copy_values += row_values
        compare_values += max(0, height - 1) * row_values
        windows += 1
    return copy_values, compare_values, windows


def pool_pass_cycles(kernel: PoolKernelSpec, elements: int, windows: int, cost: KernelCostModel) -> float:
    """
    one core's cycles in a pass of the two-pass max pool (Supplementary B.2): the elements it copies or compares and
    its windows times their cost, plus the cost of the call
    """
    per_element = cost.pool_element_8bit if kernel.input_bits >= 8 else cost.pool_element_subbyte
    return elements * per_element + windows * cost.pool_window + cost.pool_call


def _requant_maxpool(kernel: PoolKernelSpec, execution: ExecutionConfig, cost: KernelCostModel) -> Dict[str, Any]:
    """
    pulp_nn_maxpool_<in>_<out> (DORY's RequantPooling: a max pool that requantizes its outputs): output rows over at
    most out_h cores (the kernel's chunks); a core's work is the window elements it compares (the valid ones), the
    window rows it walks, and its output values, each requantized (a global pool runs on a single core). The kernel
    loops over the input bytes of a pixel (channels * bits / 8: a sub-byte byte packs several channels), then the
    window's rows, then their columns: a window row of a byte is a pass of the column loop
    """
    n_cores = min(execution.num_cores, kernel.output_height)
    log2_cores = int(log2(n_cores)) if n_cores > 1 else 0
    chunk = (kernel.output_height >> log2_cores) + int((kernel.output_height & (n_cores - 1)) != 0)
    per_compare = cost.requant_pool_compare_8bit if kernel.input_bits >= 8 else cost.requant_pool_compare_subbyte
    byte_channels = kernel.channels * min(kernel.input_bits, 8) // 8
    core_results = []
    for core_id in range(execution.num_cores):
        start = chunk * core_id
        stop = min(start + chunk, kernel.output_height)
        compares = window_rows = pixels = 0
        for out_y in range(start, max(start, stop)):
            rows = (min(out_y * kernel.stride_height - kernel.padding_top + kernel.kernel_height, kernel.input_height)
                    - max(0, out_y * kernel.stride_height - kernel.padding_top))
            for out_x in range(kernel.output_width):
                columns = (min(out_x * kernel.stride_width - kernel.padding_left + kernel.kernel_width,
                               kernel.input_width) - max(0, out_x * kernel.stride_width - kernel.padding_left))
                compares += kernel.channels * max(0, rows) * max(0, columns)
                window_rows += byte_channels * max(0, rows)
                pixels += 1
        work = {'compares': compares, 'rows': window_rows, 'outputs': pixels * kernel.channels}
        cycles = (work['compares'] * per_compare + work['rows'] * cost.requant_pool_row
                  + work['outputs'] * cost.requant_pool_output + cost.requant_pool_call) if pixels else 0
        core_results.append({'core_id': core_id, 'output_pixels': pixels, 'work': work, 'cycles': ceil(cycles)})
    return {
        'model': 'requant_maxpool_work_times_unit_costs',
        'kernel_name': kernel.name,
        'requested_cores': execution.num_cores,
        'active_cores': sum(item['output_pixels'] > 0 for item in core_results),
        'mac_lower_bound_cycles': 0,
        'cycles': max(item['cycles'] for item in core_results),
        'core_results': core_results,
    }


def estimate_pool_compute(
    kernel: PoolKernelSpec,
    execution: ExecutionConfig,
    cost: KernelCostModel,
) -> Dict[str, Any]:
    # pulp_nn_avgpool_<in>_<out> splits the rows and loops over the windows as the requantizing max pool does
    if re.fullmatch(r'pulp_nn_(max|avg)pool_[ui]\d+_[ui]\d+', kernel.name or ''):
        return _requant_maxpool(kernel, execution, cost)
    horizontal_counts = _pool_partition_counts(kernel.input_height, execution.num_cores)
    vertical_counts = _pool_partition_counts(kernel.output_height, execution.num_cores)
    active_horizontal = sum(count > 0 for count in horizontal_counts)
    active_vertical = sum(count > 0 for count in vertical_counts)

    def pass_results(counts: List[int], horizontal: bool) -> List[Dict[str, Any]]:
        """per core, a pass's rows: the elements copied or compared, the windows and the cycles"""
        results, cursor = [], 0
        for core_id, rows in enumerate(counts):
            if rows <= 0:
                results.append({'core_id': core_id, 'rows': 0, 'elements': 0, 'cycles': 0})
                continue
            copy_values, compare_values, windows = (_pool_horizontal_values(kernel, rows) if horizontal
                                                    else _pool_vertical_values(kernel, rows, cursor))
            results.append({
                'core_id': core_id,
                'rows': rows,
                'row_range': (cursor, cursor + rows),
                'elements': copy_values + compare_values,
                'windows': windows,
                'cycles': ceil(pool_pass_cycles(kernel, copy_values + compare_values, windows, cost)),
            })
            cursor += rows
        return results

    horizontal_results = pass_results(horizontal_counts, True)
    vertical_results = pass_results(vertical_counts, False)
    h_cycles = max(item['cycles'] for item in horizontal_results)
    v_cycles = max(item['cycles'] for item in vertical_results)

    elements = sum(item['elements'] for item in horizontal_results + vertical_results)
    active_max = max(1, active_horizontal, active_vertical)
    operation_lower_bound = ceil(elements / (4 * active_max))

    return {
        'model': 'two_pass_maxpool_work_times_unit_costs',
        'kernel_name': kernel.name,
        'requested_cores': execution.num_cores,
        'active_cores': max(active_horizontal, active_vertical),
        'active_cores_horizontal': active_horizontal,
        'active_cores_vertical': active_vertical,
        'mac_lower_bound_cycles': operation_lower_bound,
        'cycles': h_cycles + v_cycles,
        'horizontal_results': horizontal_results,
        'vertical_results': vertical_results,
    }
