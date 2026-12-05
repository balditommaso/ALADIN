from __future__ import annotations

from math import ceil, log2
from typing import Any, Dict, List, Mapping, Tuple

from ..config import ExecutionConfig, KernelCostModel
from ..descriptors import LinearKernelSpec


def _linear_partition_ranges(output_neurons: int, num_cores: int, output_bits: int = 8) -> List[Tuple[int, int]]:
    """the neurons of each core in pulp_nn_linear_*: chunks of ceil(neurons / cores), in whole output bytes with
    sub-byte outputs (chunk += chunk & 1 at 4 bits, (chunk + 3) & ~3 at 2 bits: two cores never write one byte)"""
    if output_neurons <= 0:
        return [(0, 0)] * num_cores
    log2_cores = int(log2(num_cores)) if num_cores > 1 else 0
    chunk = (output_neurons >> log2_cores) + int(
        (output_neurons & (num_cores - 1)) != 0
    )
    if output_bits < 8:
        per_byte = 8 // output_bits
        chunk = -(-chunk // per_byte) * per_byte
    ranges: List[Tuple[int, int]] = []
    for core_id in range(num_cores):
        start = min(chunk * core_id, output_neurons)
        stop = min(start + chunk, output_neurons)
        ranges.append((start, stop))
    return ranges


def linear_work_for_core(kernel: LinearKernelSpec, neurons: int) -> Dict[str, int]:
    """The work of one core in pulp_nn_linear_* (Supplementary B.2): the MACs and the output values of its neurons"""
    return {'products': neurons * kernel.input_features, 'outputs': neurons}


def linear_cycles(kernel: LinearKernelSpec, work: Mapping[str, int], cost: KernelCostModel) -> float:
    """one core's cycles: its work times the cost per unit, plus the cost of the call"""
    return (work['products'] * cost.mac('linear', kernel.weight_bits) + work['outputs'] * cost.linear_output
            + cost.linear_call)


def estimate_linear_compute(
    kernel: LinearKernelSpec,
    hw_spec: Mapping[str, Any],
    execution: ExecutionConfig,
    cost: KernelCostModel,
    peak_key: str,
) -> Dict[str, Any]:
    ranges = _linear_partition_ranges(kernel.output_neurons, execution.num_cores, kernel.output_bits)
    active_cores = sum(stop > start for start, stop in ranges)
    cluster_peak = float(hw_spec['peak MAC/cycle'][peak_key])
    reference_cores = int(hw_spec.get('compute_model', {}).get('reference_cores', 8))
    peak_per_core = cluster_peak / max(1, reference_cores)

    core_results: List[Dict[str, Any]] = []
    for core_id, (start, stop) in enumerate(ranges):
        neurons = max(0, stop - start)
        if neurons <= 0:
            core_results.append({
                'core_id': core_id, 'active': False, 'neuron_range': (start, stop),
                'macs': 0, 'mac_lower_bound_cycles': 0,
                'cycles': 0,
            })
            continue
        work = linear_work_for_core(kernel, neurons)
        core_results.append({
            'core_id': core_id,
            'active': True,
            'neuron_range': (start, stop),
            'neurons': neurons,
            'macs': work['products'],
            'work': work,
            'mac_lower_bound_cycles': ceil(work['products'] / max(1e-9, peak_per_core)),
            'cycles': ceil(linear_cycles(kernel, work, cost)),
        })

    critical = max(core_results, key=lambda item: item['cycles'])
    return {
        'model': 'linear_work_times_unit_costs',
        'kernel_name': kernel.name,
        'requested_cores': execution.num_cores,
        'active_cores': active_cores,
        'peak_mac_per_cycle_per_core': peak_per_core,
        'mac_lower_bound_cycles': max(item['mac_lower_bound_cycles'] for item in core_results),
        'cycles': critical['cycles'],
        'critical_core': critical['core_id'],
        'core_results': core_results,
    }
