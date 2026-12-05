from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional

from .kernels.data_movement import is_data_movement


def classify_node(node: Any, result: Optional[Mapping[str, Any]] = None) -> str:
    """Classify a node without requiring per-node configuration."""

    if is_data_movement(node):
        return "data_movement"
    op_type = str(getattr(node, "op_type", "")).lower()
    name = str(getattr(node, "name", "")).lower()

    kernel_name = ""
    if result is not None:
        automatic = result.get("automatic_metadata", {})
        kernel_name = str(automatic.get("kernel_name") or "").lower()
        if not kernel_name:
            kernel_name = str(result.get("calibration_key") or "").lower()

    if "pool" in op_type or "pool" in name or "pool" in kernel_name:
        return "pooling"

    if (
        "fullyconnected" in op_type
        or "fully_connected" in op_type
        or "gemm" in op_type
        or "linear" in op_type
        or "fullyconnected" in name
        or "linear" in kernel_name
    ):
        return "fully_connected"

    if (
        'pulp_nn_add_' in kernel_name
        or op_type in ('add', 'sum', 'addition', 'reluadd', 'reluaddition')
        or 'addition' in op_type
        or name.startswith('add')
        or 'reluadd' in name
        or 'addition' in name
    ):
        return 'elementwise_add'

    if "conv" in op_type or "conv" in name or "conv" in kernel_name or "depthwise" in kernel_name:
        group = int(getattr(node, "group", 1) or 1)
        input_channels = int(getattr(node, "input_channels", 0) or 0)
        output_channels = int(getattr(node, "output_channels", 0) or 0)

        if "depthwise" in kernel_name:
            return "depthwise_conv"

        if group > 1:
            if input_channels > 0 and group == input_channels:
                return "depthwise_conv"
            return "grouped_conv"

        # A robust fallback when group metadata was lost: compare the graph MAC
        # count with the dense-convolution MAC count.
        try:
            output_dimensions = list(getattr(node, "output_dimensions"))
            kernel_shape = list(getattr(node, "kernel_shape"))
            graph_macs = int(getattr(node, "MACs"))
            dense_macs = (
                int(output_dimensions[0])
                * int(output_dimensions[1])
                * output_channels
                * input_channels
                * int(kernel_shape[0])
                * int(kernel_shape[1])
            )
            if graph_macs > 0 and dense_macs >= 2 * graph_macs:
                inferred_groups = dense_macs / float(graph_macs)
                if inferred_groups >= 2.0:
                    return "depthwise_conv" if inferred_groups >= input_channels * 0.75 else "grouped_conv"
        except (AttributeError, TypeError, ValueError, IndexError):
            pass

        return "standard_conv"

    return "generic"


def calibration_family(node: Any, result: Optional[Mapping[str, Any]] = None) -> str:
    """
    The family a layer is calibrated with (scripts/calibrate.py): its kernel class (classify_node), LUT kernels apart
    (another kernel), RequantPooling apart from max pooling (likewise). Stride, kernel size and precision are not
    split: the analytical model accounts for them.
    """
    family = classify_node(node, result)
    if str(getattr(node, "implementation", "") or "").lower() == "lut":
        return "lut_" + family
    kernel = str(((result or {}).get("automatic_metadata") or {}).get("kernel_name") or "")
    if family == "pooling" and re.fullmatch(r"pulp_nn_(max|avg)pool_[ui]\d+_[ui]\d+", kernel):
        return "requant_pooling"            # another kernel (RequantPooling, and average pools: same structure)
    return family


def fit_family_factors(rows, quantile: float = 0.95) -> Dict[str, float]:
    """
    Calibration from a family of timing measurements (Supplementary Eq. B.26): rows of (family, estimated cycles,
    measured cycles); per family alpha_f = the `quantile` of measured / estimated, so that a share `quantile` of the
    calibration layers is covered (a pessimistic estimate, for timing feasibility); "*", for the families the
    measurements do not contain, is the median of the families' factors (a wide family does not decide it).
    """
    import numpy as np
    if not 0.5 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0.5, 1]")
    ratios: Dict[str, list] = {}
    for family, estimate, measured in rows:
        if estimate > 0 and measured > 0:
            ratios.setdefault(family, []).append(measured / estimate)
    if not ratios:
        raise ValueError("no calibration measurements")
    factors = {family: float(np.quantile(values, quantile)) for family, values in ratios.items()}
    factors["*"] = float(np.median(list(factors.values())))
    return factors


def calibrate(estimate: float, family: str, factors: Mapping[str, float]) -> int:
    """the calibrated (pessimistic) estimate of a layer: ceil(alpha_f * estimate), alpha of "*" if f was not measured"""
    from math import ceil
    return int(ceil(factors.get(family, factors["*"]) * estimate))
