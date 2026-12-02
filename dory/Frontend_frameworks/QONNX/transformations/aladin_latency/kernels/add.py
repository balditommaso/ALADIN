from __future__ import annotations

from math import ceil
from typing import Any, Dict, List

from ..config import ExecutionConfig, KernelCostModel
from ..descriptors import AddKernelSpec
from .pooling import _pool_partition_counts


def add_cycles(kernel: AddKernelSpec, values: int, cost: KernelCostModel) -> float:
    """
    one core's cycles in pulp_nn_add_* (Supplementary B.2): its output values times their cost (higher when an
    operand is sub-byte: its values are extracted from, or packed into, their bytes), plus the cost of the call
    """
    subbyte = any(bits < 8 for bits in (kernel.input1_bits, kernel.input2_bits, kernel.output_bits))
    return values * (cost.add_value_subbyte if subbyte else cost.add_value_8bit) + cost.add_call


def estimate_add_compute(
    kernel: AddKernelSpec,
    execution: ExecutionConfig,
    cost: KernelCostModel,
) -> Dict[str, Any]:
    # The add kernel uses the same height partition and NUM_CORES-mask quirk
    # as the supplied max-pooling implementation.
    row_counts = _pool_partition_counts(kernel.height, execution.num_cores)
    active_cores = sum(rows > 0 for rows in row_counts)

    core_results: List[Dict[str, Any]] = []
    for core_id, rows in enumerate(row_counts):
        values = rows * kernel.width * kernel.channels
        if values <= 0:
            core_results.append({
                'core_id': core_id,
                'active': False,
                'rows': 0,
                'values': 0,
                'operation_lower_bound_cycles': 0,
                'cycles': 0,
            })
            continue

        core_results.append({
            'core_id': core_id,
            'active': True,
            'rows': rows,
            'values': values,
            # the kernel processes four values per iteration and has no scalar loop for the rest
            'ignored_tail': values % 4,
            'operation_lower_bound_cycles': values // 4,
            'cycles': ceil(add_cycles(kernel, values, cost)),
        })

    critical = max(core_results, key=lambda item: item['cycles'])
    ignored_tail = sum(item.get('ignored_tail', 0) for item in core_results)
    return {
        'model': 'add_work_times_unit_costs',
        'kernel_name': kernel.name,
        'requested_cores': execution.num_cores,
        'active_cores': active_cores,
        'out_requant': kernel.out_requant,
        'ignored_tail_values': ignored_tail,
        'mac_lower_bound_cycles': max(
            item['operation_lower_bound_cycles'] for item in core_results
        ),
        'cycles': critical['cycles'],
        'critical_core': critical['core_id'],
        'core_results': core_results,
    }
