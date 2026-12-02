"""The product cost of the LUT kernels (standard and depthwise convolution), shared by both."""
from __future__ import annotations

from ..config import KernelCostModel
from ..descriptors import KernelComputeSpec


def is_lut(kernel: KernelComputeSpec) -> bool:
    return str(getattr(kernel, 'implementation', '') or '').lower() == 'lut'


def lut_product_cycles(kernel: KernelComputeSpec, cost: KernelCostModel) -> float:
    """
    The cost of a product of a LUT kernel: the lookup routine tests both operands and skips the lookup and the
    accumulation when either is zero, so a product costs lut_lookup, plus lut_nonzero times the share of products
    whose weight and input are both non-zero (zero fractions of the weights and of the inputs, assumed independent)
    """
    nonzero = (1 - kernel.weight_zero_fraction) * (1 - kernel.input_zero_fraction)
    return cost.lut_lookup + nonzero * cost.lut_nonzero
