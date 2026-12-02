from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Union


@dataclass(frozen=True)
class ExecutionConfig:
    """Build/runtime configuration for one inference run."""
    num_cores: int
    single_core_dma: bool = False
    always_block_dma_transfers: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.num_cores, int) or not 1 <= self.num_cores <= 8:
            raise ValueError('num_cores must be an integer between 1 and 8')

    @property
    def is_power_of_two(self) -> bool:
        return self.num_cores & self.num_cores - 1 == 0


@dataclass(frozen=True)
class LinkModel:
    """
    A transfer link between two memory levels (e.g. L2->L1), Supplementary Eq. B.3: a request of D bytes costs
    ceil(D / bandwidth) + setup; issuing it costs issue_cycles to the core that issues it, waiting for it
    wait_cycles. bandwidth is the effective one (nominal x utilization: measurements cannot separate the two).
    """
    bandwidth_bytes_per_cycle: float
    setup_cycles: int = 0
    issue_cycles: int = 0
    wait_cycles: int = 0

    def __post_init__(self) -> None:
        if self.bandwidth_bytes_per_cycle <= 0:
            raise ValueError('link bandwidth must be positive')
        if self.setup_cycles < 0 or self.issue_cycles < 0 or self.wait_cycles < 0:
            raise ValueError('link cycle costs cannot be negative')


@dataclass(frozen=True)
class ControlCostModel:
    """Software control costs of a layer (paper Eq. 14, C_ctrl), in cycles per event."""
    layer_fixed_overhead_cycles: int = 100
    kernel_launch_cycles: int = 20
    team_barrier_cycles: int = 25
    dma_allocate_cycles: int = 8
    dma_free_cycles: int = 8

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if value < 0:
                raise ValueError(f'{name} cannot be negative')


@dataclass(frozen=True)
class AutoSpecConfig:
    """
    Global rules used to build execution metadata for every graph node.

    No per-node execution-spec mapping is required. If ``generated_code_dir``
    is set, the factory automatically reads ``<node.name>.c`` or
    ``<node.prefixed_name>.c`` and extracts static metadata. Missing metadata is
    inferred conservatively from the HW_node fields.
    """
    generated_code_dir: Union[str, Path, None] = None
    source_suffix: str = '.c'
    parse_generated_code: bool = True
    l1_alignment_bytes: int = 8
    l1_guard_bytes: int = 8
    default_team_barriers_outside_kernel: int = 4
    default_team_barriers_inside_pulp_conv: int = 1
    default_dma_allocations: int = 1
    default_dma_frees: int = 1
    default_kernel_calls: int = 1
    block_dma_and_compute: bool = True

    def __post_init__(self) -> None:
        if self.l1_alignment_bytes <= 0:
            raise ValueError('l1_alignment_bytes must be positive')
        if self.l1_guard_bytes < 0:
            raise ValueError('l1_guard_bytes cannot be negative')


@dataclass(frozen=True)
class TilingModelConfig:
    """Control how regenerated DORY tiles affect latency.

    ``compute_mode='full_layer'`` is the robust default: useful arithmetic is
    estimated once for the complete layer, while tile-dependent DMA startup,
    kernel launches, barriers, and repeated payloads are added separately.

    ``compute_mode='shape_aware'`` re-evaluates every reconstructed tile shape.
    It should only be enabled after checking that the DORY dimension ordering
    and channel-tiling semantics are represented correctly for the target.
    """

    enabled: bool = True
    level_name: str = 'L1'
    compute_mode: Literal['full_layer', 'shape_aware'] = 'full_layer'
    unknown_geometry_dma_redundancy_factor: float = 1.05
    max_dma_redundancy_factor: float = 4.0
    use_generated_tile_count_first: bool = True

    def __post_init__(self) -> None:
        if not self.level_name:
            raise ValueError('level_name cannot be empty')
        if self.compute_mode not in ('full_layer', 'shape_aware'):
            raise ValueError("compute_mode must be 'full_layer' or 'shape_aware'")
        if self.unknown_geometry_dma_redundancy_factor < 1:
            raise ValueError('unknown_geometry_dma_redundancy_factor must be >= 1')
        if self.max_dma_redundancy_factor < 1:
            raise ValueError('max_dma_redundancy_factor must be >= 1')


@dataclass(frozen=True)
class KernelCostModel:
    """
    The computation cost of each kernel family (Supplementary B.2), in cycles. A core's cost is the work the kernel
    assigns to it, counted in a few units (products, outputs, ...), times a cost per unit, plus a fixed cost per kernel
    call. A unit's cost includes everything the kernel executes for it (loads, unpacking, arithmetic, loop control) and
    the L1 contention stalls of its accesses. The cost of a product depends on the weight precision (_w8, _w4, _w2)
    or, for pooling and additions, on whether the operands are sub-byte. A platform's values are fitted on benchmark
    networks measured on it (scripts/characterize.py --kernels) and stored in its characterization file.
    """
    # standard convolution (im2col and matrix multiplication): per MAC of the output pixels computed in pairs, per MAC
    # of a leftover pixel (the last of an odd row, computed alone: no weight reuse across pixels), per im2col row
    # copied (an output pixel and a kernel row), per output value, per call
    conv_mac_w8: float = 0.45
    conv_mac_w4: float = 1.35
    conv_mac_w2: float = 1.7
    conv_single_mac_w8: float = 1.0
    conv_single_mac_w4: float = 3.0
    conv_single_mac_w2: float = 3.5
    conv_im2col_row: float = 150.0
    conv_output: float = 40.0
    conv_call: float = 4500.0
    # LUT kernels (standard and depthwise convolution): per lookup, plus per lookup whose weight and input are both
    # non-zero (the lookup routine skips zero operands)
    lut_lookup: float = 15.0
    lut_nonzero: float = 11.0
    # depthwise convolution: per MAC, per element of the im2col strips (padding rows included), per output column of
    # a channel group (the loop that builds its strips), per output value, per call
    depthwise_mac_w8: float = 1.0
    depthwise_mac_w4: float = 1.1
    depthwise_mac_w2: float = 1.4
    depthwise_strip_element: float = 7.5
    depthwise_column: float = 50.0
    depthwise_output: float = 30.0
    depthwise_call: float = 1500.0
    # fully connected: per MAC, per output neuron, per call
    linear_mac_w8: float = 1.5
    linear_mac_w4: float = 3.3
    linear_mac_w2: float = 3.2
    linear_output: float = 40.0
    linear_call: float = 1500.0
    # two-pass max pooling: per element copied or compared, per window, per call (of each pass)
    pool_element_8bit: float = 2.2
    pool_element_subbyte: float = 4.2
    pool_window: float = 40.0
    pool_call: float = 550.0
    # requantizing max pooling (DORY's RequantPooling): per window element compared, per output value, per call
    requant_pool_compare_8bit: float = 3.9
    requant_pool_compare_subbyte: float = 2.8
    requant_pool_output: float = 33.0
    requant_pool_call: float = 230.0
    # element-wise addition: per output value, per call
    add_value_8bit: float = 20.0
    add_value_subbyte: float = 32.0
    add_call: float = 160.0

    # Not fitted. Data-movement layers (kernels/data_movement.py): a shuffle's permutation, per channel of a pixel
    # (8-bit: a byte load and store; sub-byte: the bit extraction and insertion of the template's loop, 28
    # instructions per 4-bit output byte in the build of 2026-11-14) and per pixel. Kernels without a model: a
    # MAC-count bound scaled by mac_fallback_factor; grouped (not depthwise) convolutions at
    # grouped_fallback_efficiency of the peak.
    shuffle_cycles_per_channel_8bit: float = 4.0
    shuffle_cycles_per_channel_subbyte: float = 14.0
    shuffle_pixel_overhead_cycles: float = 6.0
    mac_fallback_factor: float = 1.25
    grouped_fallback_efficiency: float = 0.45

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if value < 0:
                raise ValueError(f'{name} cannot be negative')

    def mac(self, family: str, weight_bits: int) -> float:
        """the cost of a MAC of `family` (conv, conv_single, depthwise, linear) with `weight_bits`-bit weights"""
        return getattr(self, f'{family}_mac_w{8 if weight_bits >= 8 else 4 if weight_bits >= 4 else 2}')
