"""
Backend adapter (DORY, L3 target): the requests each layer's iteration of network.c issues on the L3 <-> L2 links
(characterization links "L3->L2" / "L2->L3"), each costing ceil(D / B) + setup like any link (Supplementary Eq. B.3):

  network.c (network.c.t)        the L3 -> L2 preload of the layer's weights (allocate_layer), and after the layer
                                 the residual handling: restore of a bypass, save of a branch output, branch change
  L3 wrapper (layer_L3_c_template.c.t), for a layer tiled from L3:
                                 per weight tile (n_tile_W > 1) its weights, k, lambda and bias; the input tiles
                                 (n_tile_x, or 1 with only the input in L3); the output tiles (n_tile_y > 1)

The network.c part replays network.c.t on the arrays of the generated network.h; the wrapper part takes its sizes and
counts from l3_layer_template, the function that fills the template. No overlap with computation is credited, as for
L2 <-> L1 (the wrapper prefetches the next tile during the current one).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .descriptors import DMATransferSpec

NETWORK_ARRAYS = ("allocate_layer", "weights_size", "activations_size", "activations_out_size", "branch_input",
                  "branch_output", "branch_change", "L3_input_layers", "L3_output_layers")


def read_network_arrays(generated_code_dir: Union[str, Path, None]) -> Optional[Dict[str, List[int]]]:
    """network.h's per-layer arrays, next to the sources (app/src -> app/inc); None if absent (an L2-target app)"""
    if generated_code_dir is None:
        return None
    header = Path(generated_code_dir).parent / "inc" / "network.h"
    if not header.is_file():
        return None
    text = header.read_text()
    arrays = {}
    for name in NETWORK_ARRAYS:
        match = re.search(rf"\b{name}\[\d+\]\s*=\s*\{{([^}}]*)\}}", text)
        if match is None:
            return None
        arrays[name] = [int(value) for value in match.group(1).split(",") if value.strip()]
    return arrays


def _request(name: str, direction: str, size: int) -> DMATransferSpec:
    return DMATransferSpec(name=name, direction=direction, number_of_2d_copies=1, number_of_1d_copies=1,
                           length_1d_copy=int(size), barrier_calls=1)


def tiled_from_l3(node: Any) -> bool:
    """DORY generates an L3 wrapper for the layer (C_Parser's condition)"""
    t = getattr(node, "tiling_dimensions", {})
    return "L3" in t and (getattr(node, "L3_input", 0) != 0
                          or t["L3"]["output_dimensions"] != t["L2"]["output_dimensions"]
                          or t["L3"]["weights_dimensions"] != t["L2"]["weights_dimensions"])


def wrapper_requests(node: Any, num_cores: int) -> List[DMATransferSpec]:
    """the requests of the layer's L3 wrapper (layer_L3_c_template.c.t)"""
    if not tiled_from_l3(node):
        return []
    from dory.Utils.Templates_writer.Layer2D_template_writer import l3_layer_template
    tk = l3_layer_template(node, num_cores)
    requests: List[DMATransferSpec] = []
    if tk["n_tile_W"] > 1:
        for _ in range(tk["n_tile_W"]):
            requests.append(_request("l3_weights", "L3_TO_L2", tk["weight_dim"]))
            if tk["k_dim"] != 0:
                requests += [_request("l3_k", "L3_TO_L2", tk["k_dim"]), _request("l3_lambda", "L3_TO_L2", tk["lambda_dim"])]
            if tk["bias_dim"] != 0:
                requests.append(_request("l3_bias", "L3_TO_L2", tk["bias_dim"]))
    if tk["n_tile_x"] > 1 or tk["input_L3"] == 1:
        requests += [_request("l3_input", "L3_TO_L2", tk["dim_in"]) for _ in range(max(1, tk["n_tile_x"]))]
    if tk["n_tile_y"] > 1:
        requests += [_request("l3_output", "L2_TO_L3", tk["dim_out"]) for _ in range(tk["n_tile_y"])]
    return requests


def l3_requests(graph: Sequence[Any], arrays: Dict[str, List[int]], num_cores: int) -> List[List[DMATransferSpec]]:
    """per layer (network order), the L3 <-> L2 requests of its iteration of network.c"""
    a, n = arrays, len(graph)
    requests: List[List[DMATransferSpec]] = [[] for _ in range(n)]
    bypass_dimension = 0                                    # network.c's variable of the same name
    for i, node in enumerate(graph):
        if a["allocate_layer"][i]:
            requests[i].append(_request("l3_weights_preload", "L3_TO_L2", a["weights_size"][i]))
        requests[i] += wrapper_requests(node, num_cores)
        if i < n - 1:
            if a["branch_input"][i + 1]:
                requests[i].append(_request("l3_bypass_restore", "L3_TO_L2", bypass_dimension))
            if a["branch_output"][i] and a["L3_output_layers"][i]:
                bypass_dimension = a["activations_out_size"][i]           # already in L3: no transfer
            elif a["branch_output"][i] or a["branch_change"][i]:
                requests[i].append(_request("l3_branch_save", "L2_TO_L3", a["activations_out_size"][i]))
                bypass_dimension = a["activations_out_size"][i]
            if a["branch_change"][i]:
                requests[i].append(_request("l3_branch_change", "L3_TO_L2", a["activations_size"][i + 1]))
    return requests
