"""
Estimate a measurement campaign again with the current latency model (characterization file, kernel models),
without measuring: for every configuration scripts/experiment.py kept (<campaign>/apps/<model>_p<p>: its generated
sources and generation settings), rebuilds its HW graph and runs the code generator again with the same settings,
into <campaign>/apps/.regenerated (it also changes the graph: layer numbers, the padding of layers tiled from L3, as
experiment.py's estimate sees them), and rewrites STEP2_<model>_platform <p>_latency.csv with the characterization
the campaign was estimated with (generation.json; --characterization replaces it). Run it in the Docker image:

    ./aladin-docker.sh python scripts/estimate.py --campaign output/campaign/gvsoc
    ./aladin-docker.sh python scripts/estimate.py --campaign output/campaign/board
"""
import argparse
import contextlib
import glob
import io
import json
import os
import sys
from copy import deepcopy
from importlib import import_module

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment                       # noqa: E402  (ROOT on sys.path, the estimator, estimate())
from dory.Frontend_frameworks.QONNX.Parser import onnx_manager as frontend  # noqa: E402
from dory.Utils.integer_reference import set_checksums, simulate, write_input  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--characterization", help="name in characterization/ or a path (default: the campaign's, from "
                                                "generation.json: gvsoc, or zcu102 for the board)")
    ap.add_argument("--models-dir", default="./models")
    args = ap.parse_args()
    for kept in sorted(glob.glob(os.path.join(args.campaign, "apps", "*_p*"))):
        model, p = os.path.basename(kept).rsplit("_p", 1)
        with open(os.path.join(kept, "generation.json")) as f:
            generation = json.load(f)
        characterization = args.characterization or generation.get("characterization")
        if characterization is None:        # kept before generation.json recorded it: never guess it
            sys.exit(f"{kept}/generation.json does not say which characterization the campaign was estimated with: "
                     f"pass --characterization (gvsoc, or zcu102 for the board)")
        target = f"dory.Hardware_targets.PULP.{generation['hardware']}"
        regenerated = os.path.join(args.campaign, "apps", ".regenerated")
        model_path = os.path.join(args.models_dir, f"{model}.onnx")
        with contextlib.redirect_stdout(io.StringIO()):
            graph = frontend(model_path, dict(generation["config"])).full_graph_parsing()
            hw_graph = import_module(f"{target}.HW_Parser").onnx_manager(
                deepcopy(graph), config_file=dict(generation["config"]), **generation["platform"]).full_graph_parsing()
            tensors = simulate(graph, write_input(graph, os.path.join(regenerated, "ref"), model_path))
            set_checksums(hw_graph, tensors)        # as experiment.py: each layer's input sparsity
            import_module(f"{target}.C_Parser").C_Parser(
                hw_graph, dict(generation["config"]), verbose_level="Perf_final", perf_layer="Yes",
                precision_library="mixed-sw", app_directory=os.path.join(regenerated, "app"),
                model_dir=os.path.join(regenerated, "ref"), n_inputs=1, **generation["platform"]).full_graph_parsing()
        table = experiment.estimate(hw_graph, generation["hardware"], generation["platform"], characterization,
                                    os.path.join(kept, "src"))
        table.to_csv(os.path.join(args.campaign, f"STEP2_{model}_platform {p}_latency.csv"), index=False)
        print(f"{model}, platform {p}: {len(table)} layers", flush=True)


if __name__ == "__main__":
    main()
