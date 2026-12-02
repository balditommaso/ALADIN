from __future__ import annotations

from math import ceil
from typing import Any, Dict, List, Mapping, Sequence, Union

from .config import (
    AutoSpecConfig,
    ControlCostModel,
    ExecutionConfig,
    KernelCostModel,
    LinkModel,
    TilingModelConfig,
)
from .descriptors import (
    AddKernelSpec,
    ComputeKernelSpec,
    DMATransferSpec,
    KernelComputeSpec,
    LinearKernelSpec,
    NodeExecutionSpec,
    PartitionMode,
    PoolKernelSpec,
)
from .dma import estimate_dma_transfer, link_name
from .dory_l3 import l3_requests, read_network_arrays
from .kernels.data_movement import estimate_data_movement, is_data_movement
from .kernels import (
    estimate_add_compute,
    estimate_compute,
    estimate_grouped_compute_fallback,
    estimate_linear_compute,
    estimate_pool_compute,
)
from .specs.factory import build_execution_spec_automatically
from .tiling import (
    TilePlan,
    build_tile_plan,
    level_is_tiled,
    level_memory_footprint,
    total_role_bytes,
    transfer_repetitions,
)



def _estimate_kernel(
    kernel: Union[ComputeKernelSpec, None],
    *,
    node: Any,
    hw_spec: Mapping[str, Any],
    execution: ExecutionConfig,
    cost: KernelCostModel,
    peak_key: str,
    partition_mode: PartitionMode,
    validate_graph_macs: bool,
    warnings: List[str],
) -> Dict[str, Any]:
    """
    Estimate the compute latency of one kernel.
    """

    cluster_peak = float(
        hw_spec["peak MAC/cycle"][peak_key]
    )

    if isinstance(kernel, KernelComputeSpec):

        node_implementation = str(
            getattr(node, "implementation", "") or ""
        ).lower()

        kernel_implementation = str(
            getattr(kernel, "implementation", "") or ""
        ).lower()

        is_lut = (
            node_implementation == "lut"
            or kernel_implementation == "lut"
        )

        if validate_graph_macs and not is_lut:
            modeled_macs = int(kernel.total_macs)
            graph_macs = int(getattr(node, "MACs", 0) or 0)

            if graph_macs > 0:

                relative_mac_error = (
                    abs(modeled_macs - graph_macs) / float(max(1, graph_macs))
                )

                if relative_mac_error > 0.05:

                    warnings.append(
                        f"kernel descriptor has "
                        f"{modeled_macs} MACs but graph "
                        f"reports {graph_macs}; using "
                        f"the graph-MAC group-aware "
                        f"fallback"
                    )

                    return (
                        estimate_grouped_compute_fallback(
                            kernel,
                            graph_macs,
                            hw_spec,
                            execution,
                            peak_key,
                            cost,
                        )
                    )

        if is_lut:
            geometric_operations = int(kernel.total_macs)
            graph_macs = int(getattr(node, "MACs", 0) or 0)

            if graph_macs == 0:
                warnings.append(
                    "LUT convolution detected: graph MAC "
                    "count is zero by construction; "
                    f"{geometric_operations} geometric "
                    "product positions are modeled as LUT "
                    "lookup/accumulation operations."
                )

        compute = estimate_compute(
            kernel,
            hw_spec,
            execution,
            cost,
            peak_key,
            partition_mode,
        )

        if is_lut:
            compute = dict(compute)
            compute["implementation"] = "lut"
            compute["lut_lookup_operations"] = int(kernel.total_macs)
            compute["graph_macs"] = int(getattr(node, "MACs", 0) or 0)

        return compute

    if isinstance(kernel, PoolKernelSpec):

        return estimate_pool_compute(
            kernel,
            execution,
            cost,
        )

    if isinstance(kernel, LinearKernelSpec):

        if validate_graph_macs:
            graph_macs = int(getattr(node, "MACs", 0) or 0)

            if graph_macs > 0 and kernel.total_macs != graph_macs:
                warnings.append(
                    f"linear descriptor has "
                    f"{kernel.total_macs} MACs "
                    f"but graph reports "
                    f"{graph_macs}"
                )

        return estimate_linear_compute(
            kernel,
            hw_spec,
            execution,
            cost,
            peak_key,
        )

    if isinstance(kernel, AddKernelSpec):

        compute = estimate_add_compute(
            kernel,
            execution,
            cost,
        )

        if compute.get("ignored_tail_values", 0):
            warnings.append(
                "The supplied add kernel processes "
                "values in groups of four and has "
                "no scalar tail loop."
            )

        return compute

    graph_macs = int(
        getattr(node, "MACs", 0) or 0
    )

    mac_lower = ceil(graph_macs / cluster_peak)

    return {
        "model": "mac_only_fallback",
        "mac_lower_bound_cycles": mac_lower,
        "cycles": ceil(mac_lower * cost.mac_fallback_factor),
        "active_cores": execution.num_cores,
        "core_results": [],
    }



def _work_units(kernel: ComputeKernelSpec) -> int:
    if isinstance(kernel, KernelComputeSpec):
        return kernel.total_macs
    if isinstance(kernel, LinearKernelSpec):
        return kernel.total_macs
    if isinstance(kernel, PoolKernelSpec):
        return kernel.output_values
    if isinstance(kernel, AddKernelSpec):
        return kernel.total_values
    return 0



def _estimate_tiled_compute(
    *,
    plan: TilePlan,
    full_compute: Dict[str, Any],
    spec: NodeExecutionSpec,
    node: Any,
    hw_spec: Mapping[str, Any],
    execution: ExecutionConfig,
    cost: KernelCostModel,
    tiling: TilingModelConfig,
    peak_key: str,
    partition_mode: PartitionMode,
    warnings: List[str],
) -> Dict[str, Any]:
    if not plan.enabled:
        return full_compute

    # Robust default. Tiling does not change the number of useful operations in
    # the layer. It changes DMA traffic, launch/barrier overhead, and sometimes
    # core utilization. Reconstructing the latter from generic DORY metadata is
    # target-dependent, so preserve full-layer compute unless explicitly asked
    # for shape-aware tile compute.
    if tiling.compute_mode == 'full_layer':
        result = dict(full_compute)
        result['model'] = 'full_layer_compute_plus_tiled_overhead_' + str(
            full_compute.get('model', 'kernel')
        )
        result['tiling_mode'] = 'full_layer'
        result['tile_groups'] = []
        result['derived_total_tiles'] = plan.derived_total_tiles
        result['runtime_total_tiles'] = plan.runtime_total_tiles
        return result

    if not plan.groups:
        result = dict(full_compute)
        result['model'] = 'tiled_count_only_' + str(full_compute.get('model', 'kernel'))
        result['tiling_mode'] = 'count_only'
        result['tile_groups'] = []
        return result

    cycles = 0.0
    lower = 0.0
    tiled_units = 0
    details: List[Dict[str, Any]] = []

    for group_index, group in enumerate(plan.groups):
        tile_compute = _estimate_kernel(
            group.kernel,
            node=node,
            hw_spec=hw_spec,
            execution=execution,
            cost=cost,
            peak_key=peak_key,
            partition_mode=partition_mode,
            validate_graph_macs=False,
            warnings=warnings,
        )
        multiplicity = int(group.multiplicity)
        cycles += float(tile_compute['cycles']) * multiplicity
        lower += float(tile_compute['mac_lower_bound_cycles']) * multiplicity
        tiled_units += _work_units(group.kernel) * multiplicity
        details.append(
            {
                'group_index': group_index,
                'multiplicity': multiplicity,
                'shape': dict(group.shape),
                'role_bytes': dict(group.role_bytes),
                'cycles_per_tile': int(tile_compute['cycles']),
                'active_cores': int(tile_compute.get('active_cores', execution.num_cores)),
            }
        )

    full_units = _work_units(spec.compute_kernel) if spec.compute_kernel is not None else 0
    # For convolution/linear, force the tile sum to represent exactly the graph
    # arithmetic workload. This protects against incomplete channel metadata.
    if isinstance(spec.compute_kernel, (KernelComputeSpec, LinearKernelSpec)):
        graph_macs = int(getattr(node, 'MACs', 0) or 0)
        target_units = graph_macs if graph_macs > 0 else full_units
        if tiled_units > 0 and target_units > 0:
            scale = target_units / float(tiled_units)
            if abs(scale - 1.0) > 0.05:
                warnings.append(
                    'Tile descriptors cover %d MACs while the graph reports %d; '
                    'tile compute is rescaled by %.3f.'
                    % (tiled_units, target_units, scale)
                )
            cycles *= scale
            lower *= scale

    return {
        'model': 'shape_aware_tiled_' + str(full_compute.get('model', 'kernel')),
        'mac_lower_bound_cycles': ceil(lower),
        'cycles': ceil(cycles),
        'active_cores': max((item['active_cores'] for item in details), default=0),
        'core_results': [],
        'tiling_mode': 'shape_aware',
        'tile_groups': details,
        'derived_total_tiles': plan.derived_total_tiles,
        'runtime_total_tiles': plan.runtime_total_tiles,
    }



def _tile_aware_transfers(
    spec: NodeExecutionSpec,
    plan: TilePlan,
    tiling: TilingModelConfig,
) -> Sequence[DMATransferSpec]:
    if not plan.enabled:
        return spec.dma_transfers

    role_totals = total_role_bytes(plan)
    result: List[DMATransferSpec] = []

    for transfer in spec.dma_transfers:
        base_bytes = max(0, int(transfer.physical_bytes))
        repetitions = transfer_repetitions(plan, transfer.name)

        if plan.groups:
            reconstructed = int(role_totals.get(transfer.name, base_bytes))
            total_bytes = max(base_bytes, reconstructed)

            # Payload reconstruction is still approximate because exact loop
            # ordering and residency are not encoded in HW_node.  Bound only
            # redundant payload; role-specific command counts remain exact with
            # respect to the dimensional loop model.
            if base_bytes > 0:
                total_bytes = min(
                    total_bytes,
                    ceil(base_bytes * tiling.max_dma_redundancy_factor),
                )

            # Useful output data is written once per output tile, not once per
            # input-channel reduction tile.  The role-specific repetition count
            # changes command/startup cost while preserving total output bytes.
            if transfer.name == 'output':
                total_bytes = base_bytes
        else:
            total_bytes = ceil(
                base_bytes * tiling.unknown_geometry_dma_redundancy_factor
            )
            repetitions = max(1, plan.runtime_total_tiles)

        per_submission = max(1, ceil(total_bytes / float(max(1, repetitions))))
        result.append(
            DMATransferSpec(
                name=transfer.name,
                direction=transfer.direction,
                number_of_2d_copies=1,
                number_of_1d_copies=1,
                length_1d_copy=per_submission,
                stride_2d=per_submission,
                stride_1d=per_submission,
                hwc_to_chw=transfer.hwc_to_chw,
                logical_bytes=transfer.logical_bytes,
                submissions=max(1, repetitions),
                barrier_calls=transfer.barrier_calls * max(1, repetitions),
                physical_bytes_override=total_bytes,
            )
        )
    return tuple(result)


def _control_cycles(
    spec: NodeExecutionSpec,
    plan: TilePlan,
    control: ControlCostModel,
) -> Dict[str, int]:
    if spec.compute_kernel is None:
        kernel_calls = 0
    elif plan.enabled:
        kernel_calls = max(1, int(plan.runtime_total_tiles))
    else:
        kernel_calls = 1

    # Source parsing yields call sites, not dynamic executions.  The dynamic
    # kernel count is derived from the dimensional tile loops instead.
    kernel_call_sites = int(spec.control_events.get('kernel_calls', 0))

    # Internal barriers execute once per kernel invocation.  External barriers
    # are kept static unless the generated source parser can prove that they are
    # located inside a runtime tile loop.
    outside_barriers = int(spec.team_barriers_outside_kernel)
    inside_barriers = int(spec.team_barriers_inside_kernel) * kernel_calls
    allocations = int(spec.control_events.get('dma_allocations', 0))
    frees = int(spec.control_events.get('dma_frees', 0))

    total = (
        control.layer_fixed_overhead_cycles
        + kernel_calls * control.kernel_launch_cycles
        + (outside_barriers + inside_barriers) * control.team_barrier_cycles
        + allocations * control.dma_allocate_cycles
        + frees * control.dma_free_cycles
    )
    return {
        'cycles': int(total),
        'runtime_tiles': max(1, int(plan.runtime_total_tiles)) if plan.enabled else 1,
        'kernel_calls': kernel_calls,
        'kernel_call_sites': kernel_call_sites,
        'outside_barriers': outside_barriers,
        'inside_barriers': inside_barriers,
        'dma_allocations': allocations,
        'dma_frees': frees,
    }


def process(
    graph: Sequence[Any],
    hw_spec: Mapping[str, Any],
    execution: ExecutionConfig,
    *,
    links: Mapping[str, LinkModel],
    auto_spec: Union[AutoSpecConfig, None] = None,
    measured_cycles: Union[Mapping[str, int], None] = None,
    kernel_cost: Union[KernelCostModel, None] = None,
    control_cost: Union[ControlCostModel, None] = None,
    tiling: Union[TilingModelConfig, None] = None,
    peak_key: str = '8bits',
    partition_mode: PartitionMode = 'implementation_exact',
) -> List[Dict[str, Any]]:
    """Estimate every graph node (paper Eq. 14: compute + DMA + control), including DORY L1 tile execution."""

    cost = kernel_cost or KernelCostModel()
    control_config = control_cost or ControlCostModel()
    tile_config = tiling or TilingModelConfig()
    auto = auto_spec or AutoSpecConfig()

    results: List[Dict[str, Any]] = []
    # the L3 target's L3 <-> L2 requests of every layer (network.h's arrays: none on an L2-only target)
    network_arrays = read_network_arrays(auto.generated_code_dir)
    layer_l3_requests = (l3_requests(graph, network_arrays, execution.num_cores) if network_arrays
                         else [[] for _ in graph])

    for layer_index, node in enumerate(graph):
        name = str(node.name)
        if is_data_movement(node):          # ChannelShuffle / Copy: their own template, their own model
            moved = estimate_data_movement(node, execution, links, cost, control_config)
            l3_details = [estimate_dma_transfer(t, execution, links) for t in layer_l3_requests[layer_index]]
            l3_cycles = sum(item['cycles'] for item in l3_details)
            results.append({
                'name': name,
                'metadata_source': 'data_movement',
                'automatic_metadata': {'kernel_name': None, 'kernel_kind': 'data_movement',
                                       'effective_total_tiles': moved['tiles']},
                'calibration_key': 'data_movement',
                'num_cores': execution.num_cores,
                'macs': 0,
                'lower_bound_cycles': 0,
                'cycles': ceil(moved['compute']['cycles'] + moved['dma']['cycles'] + l3_cycles
                               + moved['control_cycles']),
                'compute': moved['compute'],
                'dma': moved['dma'],
                'l3': {'transfers': l3_details, 'cycles': l3_cycles},
                'control_cycles': moved['control_cycles'],
                'tiling': {'runtime_total_tiles': moved['tiles']},
                'diagnostics': {},
                'warnings': [],
            })
            continue
        warnings: List[str] = []
        if not execution.is_power_of_two:
            warnings.append(
                f'NUM_CORES={execution.num_cores} is not a power of two; '
                'the generated shift/mask partition may leave cores idle'
            )

        spec, automatic_metadata, automatic_warnings = (
            build_execution_spec_automatically(node, auto)
        )
        warnings.extend(automatic_warnings)
        metadata_source = str(automatic_metadata['source'])

        plan = build_tile_plan(node, spec, automatic_metadata, tile_config)
        warnings.extend(plan.warnings)

        l1_capacity = int(hw_spec.get('memory', {}).get('L1', {}).get('dimension', 0) or 0)
        l2_capacity = int(hw_spec.get('memory', {}).get('L2', {}).get('dimension', 0) or 0)
        l1_footprint = level_memory_footprint(node, 'L1')
        l2_footprint = level_memory_footprint(node, 'L2')
        if l1_capacity > 0 and l1_footprint > l1_capacity:
            warnings.append(
                f'L1 tile footprint {l1_footprint} exceeds configured L1 capacity '
                f'{l1_capacity}; graph/code may not match the hardware configuration.'
            )
        if l2_capacity > 0 and l2_footprint > l2_capacity:
            warnings.append(
                f'L2 tile footprint {l2_footprint} exceeds configured L2 capacity '
                f'{l2_capacity}; graph/code may not match the hardware configuration.'
            )
        if level_is_tiled(node, spec.compute_kernel, 'L2') and network_arrays is None:
            warnings.append(
                'The node is tiled at L2, but the generated network.h was not found: '
                'its L3 <-> L2 traffic is not included and the estimate can remain optimistic.'
            )

        calibration_key = (     # the kernel, read by calibration.classify_node
            spec.compute_kernel.name
            if spec.compute_kernel is not None
            else str(getattr(node, 'op_type', 'generic'))
        )

        full_compute = _estimate_kernel(
            spec.compute_kernel,
            node=node,
            hw_spec=hw_spec,
            execution=execution,
            cost=cost,
            peak_key=peak_key,
            partition_mode=partition_mode,
            validate_graph_macs=True,
            warnings=warnings,
        )
        compute = _estimate_tiled_compute(
            plan=plan,
            full_compute=full_compute,
            spec=spec,
            node=node,
            hw_spec=hw_spec,
            execution=execution,
            cost=cost,
            tiling=tile_config,
            peak_key=peak_key,
            partition_mode=partition_mode,
            warnings=warnings,
        )

        transfers = _tile_aware_transfers(spec, plan, tile_config)
        dma_details = [
            estimate_dma_transfer(transfer, execution, links)
            for transfer in transfers
        ]
        dma_cycles = sum(item['cycles'] for item in dma_details)
        l3_details = [
            estimate_dma_transfer(transfer, execution, links)
            for transfer in layer_l3_requests[layer_index]
        ]
        l3_cycles = sum(item['cycles'] for item in l3_details)

        control = _control_cycles(spec, plan, control_config)
        control_cycles = control['cycles']

        lower_bound = compute['mac_lower_bound_cycles'] + sum(
            ceil(
                item['physical_bytes']
                / links[link_name(item['direction'])].bandwidth_bytes_per_cycle
            )
            for item in dma_details
        )
        total = ceil(compute['cycles'] + dma_cycles + l3_cycles + control_cycles)

        measured = None if measured_cycles is None else measured_cycles.get(name)
        diagnostics: Dict[str, Any] = {
            'measured_cycles': measured,
            'error_cycles': None,
            'ratio_to_measured': None,
        }
        if measured is not None and measured > 0:
            diagnostics.update(
                {
                    'error_cycles': total - measured,
                    'ratio_to_measured': total / measured,
                }
            )

        for item in dma_details:
            difference = item['logical_physical_difference']
            if difference not in (None, 0):
                warnings.append(
                    f"{item['name']} DMA transfers {item['physical_bytes']} bytes "
                    f"while graph metadata reports {item['logical_bytes']} bytes"
                )

        tiling_diagnostics = {
            'enabled': plan.enabled,
            'source': plan.source,
            'level_name': plan.level_name,
            'parent_level_name': plan.parent_level_name,
            'parsed_total_tiles': plan.parsed_total_tiles,
            'derived_total_tiles': plan.derived_total_tiles,
            'runtime_total_tiles': plan.runtime_total_tiles,
            'loop_counts': {
                'output_height': plan.loop_counts.output_height,
                'output_width': plan.loop_counts.output_width,
                'output_channels': plan.loop_counts.output_channels,
                'input_channels': plan.loop_counts.input_channels,
                'channels_coupled': plan.loop_counts.channels_coupled,
                'spatial_tiles': plan.loop_counts.spatial_tiles,
                'kernel_calls': plan.loop_counts.kernel_calls,
            },
            'inner_loop_counts': {
                'output_height': plan.inner_loop_counts.output_height,
                'output_width': plan.inner_loop_counts.output_width,
                'output_channels': plan.inner_loop_counts.output_channels,
                'input_channels': plan.inner_loop_counts.input_channels,
                'channels_coupled': plan.inner_loop_counts.channels_coupled,
            },
            'outer_loop_counts': {
                'output_height': plan.outer_loop_counts.output_height,
                'output_width': plan.outer_loop_counts.output_width,
                'output_channels': plan.outer_loop_counts.output_channels,
                'input_channels': plan.outer_loop_counts.input_channels,
                'channels_coupled': plan.outer_loop_counts.channels_coupled,
            },
            'transfer_repetitions': {
                role: transfer_repetitions(plan, role)
                for role in ('input', 'second_input', 'weights', 'bias', 'constants', 'output')
            },
            'shape_aware': plan.has_explicit_shapes,
            'role_physical_bytes': total_role_bytes(plan),
            'control': control,
        }
        automatic_metadata = dict(automatic_metadata)
        automatic_metadata['effective_total_tiles'] = plan.runtime_total_tiles

        results.append(
            {
                'name': name,
                'metadata_source': metadata_source,
                'automatic_metadata': automatic_metadata,
                'calibration_key': calibration_key,
                'num_cores': execution.num_cores,
                'macs': int(getattr(node, 'MACs', 0) or 0),
                'lower_bound_cycles': lower_bound,
                'cycles': total,
                'compute': compute,
                'dma': {
                    'transfers': dma_details,
                    'cycles': dma_cycles,
                },
                'l3': {
                    'transfers': l3_details,
                    'cycles': l3_cycles,
                },
                'control_cycles': control_cycles,
                'tiling': tiling_diagnostics,
                'diagnostics': diagnostics,
                'warnings': warnings,
            }
        )

    return results

