from typing import Any


CLUSTER_SIZES = (2, 4, 8)       # num_cores: the cores of the PULP cluster the network is generated for


def check_num_cores(num_cores: int) -> None:
    if num_cores not in CLUSTER_SIZES:
        raise ValueError(f"num_cores={num_cores}: the PULP cluster has {', '.join(map(str, CLUSTER_SIZES))} cores")


def l1_stacks_bytes(hw_description: dict, num_cores: int) -> int:
    """
    L1 the cluster stacks take: core 0's plus one per other core of the cluster (num_cores: 2, 4 or 8).
    network.c gives the runtime the same count (cluster_task.nb_cores = NUM_CORES), 
    so the tiles get the L1 minus exactly what the stacks occupy.

    The sizes (HW_description.json, 2026-11-11): every frame is fixed (no VLA/alloca), and the deepest chain on a
    worker core is an L3-tiled layer: L3 wrapper 560 + L2 layer function <= 480 + conv kernel <= 320 + matmul <= 240
    = 1600 B (gcc -fstack-usage, no LTO), so 1664 B with the 64 B guard band; core 0 runs the network loop on top,
    +272 B measured, so 2048 B. Measured on GVSoC (LTO), 17 models x 3 platforms, PULP_gvsoc and PULP_L2: at most
    1288 B and 1560 B. The app checks them after every run (dory_stacks_free in net_utils.c) and stops if a stack
    reached its last 64 B; with VERBOSE it prints the peaks ("DORY stack peak"), to re-measure when kernels change.
    """
    stacks = hw_description["HW specific parameters"]
    return stacks["accelerator core0 stack"] + (num_cores - 1) * stacks["accelerator core1-7 stack"]


class PULPTilerCommon:
    """
    Small reusable helper mixin for PULP tilers.
    """

    def _available_l1_memory(self) -> int:
        hw = self.HW_node.HW_description
        return hw["memory"]["L1"]["dimension"] - l1_stacks_bytes(hw, self.num_cores)


    def _available_l2_memory(self) -> int:
        return (
            self.HW_node.HW_description["memory"]["L2"]["dimension"]
            - self.code_reserved_space
        )


    @staticmethod
    def _bytes_for_bits(bit_count: int) -> int:
        """Concrete ceil(bits / 8)."""
        return (bit_count + 7) // 8


    @staticmethod
    def _symbolic_bytes_for_bits(bit_count_expr: Any) -> Any:
        """Symbolic ceil(bits / 8) for OR-Tools expressions."""
        return (bit_count_expr + 7) // 8
    
    
    @staticmethod
    def _output_dimension(
        input_dimension: int,
        kernel_dimension: int,
        stride: int,
        pad_before: int,
        pad_after: int,
    ) -> int:
        """Compute the output size for a complete spatial axis."""

        return (
            input_dimension
            - (kernel_dimension - 1)
            + pad_before
            + pad_after
            + stride
            - 1
        ) // stride