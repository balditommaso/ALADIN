from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from .characterization import Characterization, load_characterization
from .config import AutoSpecConfig, ControlCostModel, ExecutionConfig, KernelCostModel, LinkModel, TilingModelConfig
from .descriptors import PartitionMode
from .engine import process
from .reporting import print_latencies


@dataclass
class LatencyEstimator:
    """Convenient stateful front end for the analytical latency model.

    The existing functional ``process`` API remains available. This class keeps
    the hardware and global configuration in one place, reducing notebook
    boilerplate and making repeated graph evaluations less error-prone.
    """

    hw_spec: Mapping[str, Any]
    links: Mapping[str, LinkModel]
    execution: ExecutionConfig = field(default_factory=lambda: ExecutionConfig(num_cores=8))
    auto_spec: AutoSpecConfig = field(default_factory=AutoSpecConfig)
    kernel_cost: KernelCostModel = field(default_factory=KernelCostModel)
    control_cost: ControlCostModel = field(default_factory=ControlCostModel)
    tiling: TilingModelConfig = field(default_factory=TilingModelConfig)
    peak_key: str = "8bits"
    partition_mode: PartitionMode = "implementation_exact"

    @classmethod
    def from_characterization(
        cls,
        hw_spec: Mapping[str, Any],
        characterization: Union[str, Path, Characterization],
        *,
        num_cores: int,
        generated_code_dir: Optional[Union[str, Path]] = None,
    ) -> "LatencyEstimator":
        """
        The estimator of a platform instance: hw_spec is DORY's hardware description (memory sizes, peak MAC/cycle),
        characterization its latency-model constants (characterization.py: a name in characterization/, a path, or
        a loaded one); generated_code_dir the generated layer sources, read for kernels, tiles and L1 offsets.
        """
        c = characterization if isinstance(characterization, Characterization) \
            else load_characterization(characterization)
        hw = deepcopy(dict(hw_spec))
        hw.setdefault("compute_model", {}).update({"peak_scope": "cluster", "reference_cores": c.reference_cores})
        return cls(
            hw_spec=hw,
            links=c.links,
            execution=ExecutionConfig(num_cores=num_cores),
            auto_spec=AutoSpecConfig(generated_code_dir=generated_code_dir,
                                     parse_generated_code=generated_code_dir is not None),
            control_cost=c.control,
            kernel_cost=c.kernels,
            tiling=c.tiling,
        )

    def process(
        self,
        graph: Sequence[Any],
        *,
        measured_cycles: Optional[Mapping[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        return process(
            graph=graph,
            hw_spec=self.hw_spec,
            execution=self.execution,
            links=self.links,
            auto_spec=self.auto_spec,
            measured_cycles=measured_cycles,
            kernel_cost=self.kernel_cost,
            control_cost=self.control_cost,
            tiling=self.tiling,
            peak_key=self.peak_key,
            partition_mode=self.partition_mode,
        )

    @staticmethod
    def print(
        results,
        *,
        include_total: bool = False,
        frequency_hz: Optional[float] = None,
    ) -> None:
        print_latencies(
            results,
            include_total=include_total,
            frequency_hz=frequency_hz,
        )
