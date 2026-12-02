from __future__ import annotations

from typing import Any, Mapping

from .descriptors import KernelComputeSpec


def get_peak_mac_per_cycle_per_core(hw_spec: Mapping[str, Any], peak_key: str, kernel: KernelComputeSpec) -> float:
    if kernel.peak_mac_per_cycle_per_core is not None:
        return kernel.peak_mac_per_cycle_per_core
    peak = float(hw_spec['peak MAC/cycle'][peak_key])
    compute_model = hw_spec.get('compute_model', {})
    scope = str(compute_model.get('peak_scope', 'cluster'))
    if scope == 'core':
        return peak
    if scope == 'cluster':
        reference_cores = int(compute_model.get('reference_cores', 8))
        if reference_cores <= 0:
            raise ValueError('reference_cores must be positive')
        return peak / reference_cores
    raise ValueError(f'unsupported peak scope: {scope}')
