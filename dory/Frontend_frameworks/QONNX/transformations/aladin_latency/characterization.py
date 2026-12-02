"""
A platform instance's characterization: every constant of the latency model in one JSON file, organized by the
generic concepts of the platform model (Section 3.1), so that another scratchpad-based SoC is another file:

  links       per pair of memory levels ("L2->L1", "L3->L2", ...): effective bandwidth and per-request costs
  control     per-layer, per-kernel-launch, per-barrier and DMA bookkeeping cycles
  kernels     per kernel family, the cycles per unit of work (product, output, ...) and per call (Supplementary B.2)
  tiling      how tile repetitions of unknown geometry are accounted
  cluster     reference_cores: the core count the platform's peak MAC/cycle refers to

Every constant must be in the file: a missing or unknown one is an error, not a default in the code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Mapping, Union

from .config import ControlCostModel, KernelCostModel, LinkModel, TilingModelConfig

DIRECTORY = Path(__file__).parent / "characterization"


@dataclass(frozen=True)
class Characterization:
    links: Dict[str, LinkModel]
    control: ControlCostModel
    kernels: KernelCostModel
    tiling: TilingModelConfig
    reference_cores: int


def _complete(section: str, values: Mapping[str, Any], names) -> Mapping[str, Any]:
    missing, unknown = set(names) - set(values), set(values) - set(names)
    if missing or unknown:
        raise ValueError(f"characterization [{section}]: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return values


def _names(cls) -> tuple:
    return tuple(f.name for f in fields(cls))


def load_characterization(name_or_path: Union[str, Path]) -> Characterization:
    """characterization/<name>.json, or a path to a JSON file"""
    path = Path(name_or_path)
    if path.suffix != ".json":
        path = DIRECTORY / f"{name_or_path}.json"
    data = json.loads(path.read_text())
    _complete("top level", {k: v for k, v in data.items() if k != "description"},
              ("links", "control", "kernels", "tiling", "cluster"))
    reference_cores = int(_complete("cluster", data["cluster"], ("reference_cores",))["reference_cores"])
    return Characterization(
        links={name: LinkModel(**_complete(f"links {name}", link, _names(LinkModel)))
               for name, link in data["links"].items()},
        control=ControlCostModel(**_complete("control", data["control"], _names(ControlCostModel))),
        kernels=KernelCostModel(**_complete("kernels", data["kernels"], _names(KernelCostModel))),
        tiling=TilingModelConfig(**_complete("tiling", data["tiling"], _names(TilingModelConfig))),
        reference_cores=reference_cores,
    )
