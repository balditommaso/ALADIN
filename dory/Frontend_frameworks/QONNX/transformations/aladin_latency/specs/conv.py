from __future__ import annotations

from math import ceil

import numpy as np
from typing import Any, List

from ..descriptors import DMATransferSpec, KernelComputeSpec, NodeExecutionSpec, is_depthwise_conv
from ..utils import nonnegative_int


def make_pulp_conv_kernel_spec(
    node: Any,
    kernel_name: str,
    *,
    flag_relu: bool = True,
    flag_batch_norm: bool = False,
) -> KernelComputeSpec:
    pads = list(getattr(node, 'pads', [0, 0, 0, 0]))
    while len(pads) < 4:
        pads.append(0)
    groups = int(getattr(node, 'group', 1) or 1)
    input_channels = int(node.input_channels)
    output_channels = int(node.output_channels)
    name_lower = kernel_name.lower()
    implementation = str(
        getattr(node, "implementation", "mac") or "mac"
    ).lower()
    is_depthwise = (
        'depthwise' in name_lower
        or is_depthwise_conv(groups, input_channels, output_channels)
    )
    kernel_kind = 'depthwise' if is_depthwise else ('grouped_conv' if groups > 1 else 'standard_conv')
    return KernelComputeSpec(
        name=kernel_name,
        input_height=int(node.input_dimensions[0]),
        input_width=int(node.input_dimensions[1]),
        input_channels=input_channels,
        output_height=int(node.output_dimensions[0]),
        output_width=int(node.output_dimensions[1]),
        output_channels=output_channels,
        kernel_height=int(node.kernel_shape[0]),
        kernel_width=int(node.kernel_shape[1]),
        stride_height=int(node.strides[0]),
        stride_width=int(node.strides[1]),
        padding_top=int(pads[0]),
        implementation=implementation,
        padding_left=int(pads[1]),
        padding_bottom=int(pads[2]),
        padding_right=int(pads[3]),
        groups=groups,
        kernel_kind=kernel_kind,
        input_bits=int(node.input_activation_bits),
        weight_bits=int(node.weight_bits),
        output_bits=int(node.output_activation_bits),
        flag_relu=flag_relu,
        flag_batch_norm=flag_batch_norm,
        has_bias=nonnegative_int(getattr(node, 'bias_memory', 0)) > 0,
        weight_zero_fraction=weight_zero_fraction(node),
        input_zero_fraction=float(getattr(node, 'input_zero_fraction', 0.0) or 0.0),
    )


def weight_zero_fraction(node: Any) -> float:
    """the share of zero weights of the layer, from its packed weights (8 / b_w values per byte, the first in the low
    bits); 0 when the node carries none"""
    weights = getattr(node, 'weights', None)
    if not isinstance(weights, dict) or weights.get('value') is None:
        return 0.0
    packed = np.asarray(weights['value']).astype(np.uint8).ravel()
    bits = int(getattr(node, 'weight_bits', 8) or 8)
    if packed.size == 0:
        return 0.0
    values = np.stack([(packed >> (bits * i)) & ((1 << bits) - 1) for i in range(8 // bits)])
    return float((values == 0).mean())


def make_single_tile_dory_conv_spec(
    node: Any,
    kernel_name: str,
    *,
    flag_relu: bool = True,
    flag_batch_norm: bool = False,
) -> NodeExecutionSpec:

    kernel = make_pulp_conv_kernel_spec(
        node,
        kernel_name,
        flag_relu=flag_relu,
        flag_batch_norm=flag_batch_norm,
    )

    input_pixel_bytes = ceil(
        kernel.input_channels * kernel.input_bits / 8
    )
    output_pixel_bytes = ceil(
        kernel.output_channels * kernel.output_bits / 8
    )
    weight_bytes_per_position = ceil(
        kernel.input_channels * kernel.weight_bits / 8
    )
    weight_stride_output_channel = ceil(
        kernel.reduction_size * kernel.weight_bits / 8
    )

    bias_bytes = nonnegative_int(
        getattr(node, "bias_memory", 0)
    )

    transfers: List[DMATransferSpec] = []

    if bias_bytes:
        transfers.append(
            DMATransferSpec(
                name="bias",
                direction="L2_TO_L1",
                number_of_2d_copies=1,
                number_of_1d_copies=1,
                length_1d_copy=bias_bytes,
                logical_bytes=bias_bytes,
            )
        )

    transfers.extend([
        DMATransferSpec(
            name="input",
            direction="L2_TO_L1",
            number_of_2d_copies=kernel.input_height,
            number_of_1d_copies=kernel.input_width,
            length_1d_copy=input_pixel_bytes,
            stride_2d=kernel.input_width * input_pixel_bytes,
            stride_1d=input_pixel_bytes,
            logical_bytes=nonnegative_int(
                node.input_activation_memory
            ),
        ),

        DMATransferSpec(
            name="weights",
            direction="L2_TO_L1",
            number_of_2d_copies=kernel.output_channels,
            number_of_1d_copies=(
                kernel.kernel_height * kernel.kernel_width
            ),
            length_1d_copy=weight_bytes_per_position,
            stride_2d=weight_stride_output_channel,
            stride_1d=weight_bytes_per_position,
            logical_bytes=nonnegative_int(
                node.weight_memory
            ),
            barrier_calls=2,
        ),
    ])

    # no LUT transfer: core 0 fills the LUT in L1 (layer_L2_c_conv_template.c.t)
    transfers.append(
        DMATransferSpec(
            name="output",
            direction="L1_TO_L2",
            number_of_2d_copies=kernel.output_height,
            number_of_1d_copies=kernel.output_width,
            length_1d_copy=output_pixel_bytes,
            stride_2d=kernel.output_width * output_pixel_bytes,
            stride_1d=output_pixel_bytes,
            logical_bytes=nonnegative_int(
                node.output_activation_memory
            ),
        )
    )

    return NodeExecutionSpec(
        dma_transfers=tuple(transfers),
        compute_kernel=kernel,
        bias_bytes=bias_bytes,
        total_tiles=1,
        team_barriers_outside_kernel=4,
        team_barriers_inside_kernel=1,
        control_events={
            "dma_allocations": 1,
            "dma_frees": 1,
            "kernel_calls": 1,
        },
    )


def make_single_tile_dory_depthwise_spec(
    node: Any,
    kernel_name: str,
    *,
    flag_relu: bool = True,
    flag_batch_norm: bool = False,
) -> NodeExecutionSpec:
    kernel = make_pulp_conv_kernel_spec(
        node,
        kernel_name,
        flag_relu=flag_relu,
        flag_batch_norm=flag_batch_norm,
    )
    transfers: List[DMATransferSpec] = []
    for name, direction, size, barriers in (
        ('input', 'L2_TO_L1', getattr(node, 'input_activation_memory', 0), 1),
        ('weights', 'L2_TO_L1', getattr(node, 'weight_memory', 0), 2),
        ('bias', 'L2_TO_L1', getattr(node, 'bias_memory', 0), 1),
        ('output', 'L1_TO_L2', getattr(node, 'output_activation_memory', 0), 1),
    ):
        size_i = nonnegative_int(size)
        if size_i:
            transfers.append(
                DMATransferSpec(
                    name=name,
                    direction=direction,
                    number_of_2d_copies=1,
                    number_of_1d_copies=1,
                    length_1d_copy=size_i,
                    logical_bytes=size_i,
                    barrier_calls=barriers,
                )
            )

    return NodeExecutionSpec(
        dma_transfers=tuple(transfers),
        compute_kernel=kernel,
        bias_bytes=nonnegative_int(getattr(node, 'bias_memory', 0)),
        total_tiles=1,
        team_barriers_outside_kernel=4,
        team_barriers_inside_kernel=1,
        control_events={
            'dma_allocations': 1,
            'dma_frees': 1,
            'kernel_calls': 1,
        },
    )
