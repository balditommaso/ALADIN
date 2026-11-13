"""
ALADIN's experiment flow (formerly notebooks/aladin.ipynb) for any models x platforms. Run it in the Docker image,
from the host:

    ./aladin-docker.sh python scripts/experiment.py --model "resnet_case 1" --platform 1 2 3
    ./aladin-docker.sh python scripts/experiment.py --model all --run-on board

Per model and platform, into --output (read by notebooks/plot.ipynb, on the host):
  1. implementation-aware model   STEP1_<model>.csv
  2. code generation              ./application (DORY), every layer's checksum from the integer reference
  3. platform-aware model         STEP2_<model>_platform <p>_latency.csv (calibrated on STEP3 when it exists)
  4. measurement                  STEP3_paltform <p>_<model>.csv (GVSoC or the ZCU102; bit-exact check)
A run that fails (e.g. a model that does not fit the L2 without L3) is reported and the next one goes on; the exit
code is 1 if any failed.
"""
import argparse
import csv
import glob
import json
import os
import sys
import traceback
from copy import deepcopy
from importlib import import_module

import numpy as np
import onnx
import pandas as pd
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import dory.Frontend_frameworks.QONNX.transformations.aladin_latency_model as alm
from dory.Frontend_frameworks.QONNX.Parser import onnx_manager as frontend
from dory.Frontend_frameworks.QONNX.transformations.aladin_trace_model import ImplementationAwareTrace
from dory.Utils.gvsoc import measure_code_reserve, measure_program_size, run_board, run_gvsoc
from dory.Utils.integer_reference import check_output, set_checksums, simulate, write_input

PLATFORMS = {       # numbered as in the CSV names
    1: {"num_cores": 8, "L1_capacity": 64000, "L2_capacity": 512000},
    2: {"num_cores": 4, "L1_capacity": 64000, "L2_capacity": 320000},
    3: {"num_cores": 2, "L1_capacity": 64000, "L2_capacity": 256000},
}
APP = "./application"
REF_DIR = "./output/reference"


def step1(model_path, name, out):
    mw = ModelWrapper(onnx.load(model_path)).transform(InferShapes())
    mw.transform(ImplementationAwareTrace(output_path=out, file_name=f"STEP1_{name}", verbose=False))


def generate(graph, tensors, hardware, config, platform, verbose):
    hw_graph = import_module(f"dory.Hardware_targets.PULP.{hardware}.HW_Parser").onnx_manager(
        deepcopy(graph), config_file=config, **platform).full_graph_parsing()
    set_checksums(hw_graph, tensors)        # expected checksum of every layer, printed OK / Failed by the app
    import_module(f"dory.Hardware_targets.PULP.{hardware}.C_Parser").C_Parser(
        hw_graph, config, verbose_level=verbose, perf_layer="Yes", precision_library="mixed-sw", app_directory=APP,
        model_dir=REF_DIR, n_inputs=1, **platform).full_graph_parsing()
    return hw_graph


def step2(model_path, platform, args):
    """Code generation; then measures what the program really takes in L2 and regenerates with it (PULP_L2: the
    "program reserved space" of the build that will run; L3 targets: the "code reserved space", one GVSoC run)."""
    config = {"BNRelu_bits": 32, "code reserved space": 300000 if args.debug else 150000,
              "input_bits": 8, "input_signed": False}
    graph = frontend(model_path, config).full_graph_parsing()
    tensors = simulate(graph, write_input(graph, REF_DIR, model_path))
    hw_graph = generate(graph, tensors, args.hardware, config, platform, args.verbose)
    if not args.no_fit_reserve:
        if args.hardware == "PULP_L2":
            config["program reserved space"] = measure_program_size(
                APP, platform["num_cores"], platform="fpga" if args.run_on == "board" else "gvsoc",
                make_args=args.make_args)
        else:
            config["code reserved space"] = measure_code_reserve(APP, platform["num_cores"], make_args=args.make_args)
        hw_graph = generate(graph, tensors, args.hardware, config, platform, args.verbose)
    return graph, tensors, hw_graph


def rt_family(node, r):
    family = alm.classify_node(node, r)
    if str(getattr(node, "implementation", "")).lower() == "lut":
        return "lut"
    k = list(getattr(node, "kernel_shape", [1, 1]) or [1, 1])
    s = list(getattr(node, "strides", [1, 1]) or [1, 1])
    if family == "standard_conv":
        if k == [1, 1]:
            return "conv_1x1"
        return "conv_spatial_downsample" if any(x > 1 for x in s) else "conv_spatial"
    if family == "depthwise_conv":
        return "depthwise_downsample" if any(x > 1 for x in s) else "depthwise"
    return family


def step3(name, p, hw_graph, platform, args, measured_path):
    """Latency estimate per layer; with measurements of an earlier run, scaled per layer family (x1.02 reserve)."""
    with open(os.path.join(ROOT, "dory", "Hardware_targets", "PULP", args.hardware, "HW_description.json")) as f:
        raw_hw_spec = json.load(f)
    raw_hw_spec["memory"]["L1"]["dimension"] = int(platform["L1_capacity"])
    raw_hw_spec["memory"]["L2"]["dimension"] = int(platform["L2_capacity"])
    # the notebook's path, kept as it was: the generated sources are in ./application/src (left for the latency work)
    estimator = alm.LatencyEstimator.simple(alm.prepare_pulp_hw_spec(raw_hw_spec), num_cores=platform["num_cores"],
                                            generated_code_dir="./application/DORY_network/src")
    estimator.tiling = alm.TilingModelConfig(
        enabled=True, level_name="L1", compute_mode="full_layer", edge_tile_safety_factor=1.0,
        unknown_geometry_compute_factor=1.0, unknown_geometry_dma_redundancy_factor=1.05,
        max_dma_redundancy_factor=2.0, use_generated_tile_count_first=True)
    results = estimator.process(hw_graph)
    if os.path.exists(measured_path):
        measured = pd.read_csv(measured_path).dropna(subset=["layer_name", "num_cycles"])
        measured_cycles = dict(zip(measured["layer_name"].astype(str).str.strip(), measured["num_cycles"].astype(int)))
        ratios = {}
        for node, r in zip(hw_graph, results):
            if r["name"] in measured_cycles:
                family = rt_family(node, r)
                ratio = measured_cycles[r["name"]] / float(r["pessimistic_cycles"])
                ratios[family] = max(ratios.get(family, 0.0), ratio)
        calibrated = []
        for node, r in zip(hw_graph, results):
            family = rt_family(node, r)
            factor = ratios[family] * 1.02 if family in ratios else 1.0
            calibrated.append({**r, "family": family,
                               "calibrated_pessimistic_cycles": int(np.ceil(r["pessimistic_cycles"] * factor))})
        results = calibrated
    pd.DataFrame([{"name": r["name"], "latency": alm.get_pessimistic_cycles(r)} for r in results]).to_csv(
        os.path.join(args.output, f"STEP2_{name}_platform {p}_latency.csv"), index=False)


def tile_bytes(tile):
    return sum((tile["weight_memory"], tile["bias_memory"], tile["constants_memory"],
                tile["input_activation_memory"], tile["output_activation_memory"], tile.get("lut_memory", 0)))


def step4(graph, tensors, platform, args, measured_path):
    if args.run_on == "board":
        stdout = run_board(APP, platform["num_cores"], make_args=args.make_args)
    else:
        stdout = run_gvsoc(APP, platform["num_cores"], timeout=1200 if args.debug else 360, make_args=args.make_args)
    if "Check_all" in args.verbose:
        failures = check_output(stdout, graph, tensors)
        assert not failures, "not bit-exact:\n" + "\n".join(failures)
    with open("./logs/HW_related/json_files/06_DORY_HW_tiled_graph.json") as f:
        tiling = json.load(f)["graph"]
    rows = [line.strip().split(",") for line in stdout.splitlines() if line.startswith("PERF_LOG")]
    with open(measured_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer_name", "MACs", "num_cycles", "MAC_per_cycle", "num_cores", "L1_mem", "L2_mem",
                         "L1_tiling", "L2_tiling"])
        for info, layer in zip((r for r in rows if len(r) == 6), tiling):
            _, layer_name, macs, cycles, perf, cores = info
            writer.writerow([layer_name, int(macs), int(cycles), float(perf), int(cores), platform["L1_capacity"],
                             platform["L2_capacity"], tile_bytes(layer["Tiling_parameters"]["L1"]),
                             tile_bytes(layer["Tiling_parameters"]["L2"])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True,
                    help="model names in --models-dir (with or without .onnx), or all")
    ap.add_argument("--platform", nargs="+", type=int, choices=sorted(PLATFORMS), default=[1],
                    help="1: 8 cores, 512 KB L2; 2: 4 cores, 320 KB; 3: 2 cores, 256 KB; all with 64 KB L1")
    ap.add_argument("--hardware", choices=["PULP_L2", "PULP_gvsoc"], default="PULP_L2",
                    help="PULP_L2: everything in L2 (GVSoC or the board); PULP_gvsoc: L3, GVSoC only")
    ap.add_argument("--run-on", choices=["gvsoc", "board", "none"], default="gvsoc",
                    help="step 4 on GVSoC, on the ZCU102 (PULP_L2 only), or not at all")
    ap.add_argument("--verbose", default="Perf_final",
                    help="Perf_final: only measure (the latency to report); Check_all+Perf_final: also check every "
                         "layer bit-exact (the checks shift the per-layer cycles by up to ~10%%)")
    ap.add_argument("--debug", action="store_true", help="build for the debugger (-O0): not for latency")
    ap.add_argument("--no-fit-reserve", action="store_true", help="skip measuring the program's L2 before step 2")
    ap.add_argument("--models-dir", default="./models")
    ap.add_argument("--output", default="./output")
    args = ap.parse_args()
    args.make_args = "DEBUG=1" if args.debug else ""
    if args.run_on == "board" and args.hardware != "PULP_L2":
        ap.error("--run-on board needs --hardware PULP_L2")

    names = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(args.models_dir, "*.onnx"))) \
        if args.model == ["all"] else [m[:-5] if m.endswith(".onnx") else m for m in args.model]
    os.makedirs(args.output, exist_ok=True)
    failed = []
    for name in names:
        model_path = os.path.join(args.models_dir, f"{name}.onnx")
        for p in args.platform:
            print(f"\n=== {name}, platform {p} ({args.hardware}, {args.run_on})", flush=True)
            measured_path = os.path.join(args.output, f"STEP3_paltform {p}_{name}.csv")   # sic: plot.ipynb's name
            try:
                step1(model_path, name, args.output)
                graph, tensors, hw_graph = step2(model_path, PLATFORMS[p], args)
                step3(name, p, hw_graph, PLATFORMS[p], args, measured_path)
                if args.run_on != "none":
                    step4(graph, tensors, PLATFORMS[p], args, measured_path)
                print(f"=== {name}, platform {p}: done", flush=True)
            except Exception:
                traceback.print_exc()
                failed.append(f"{name}, platform {p}")
    if failed:
        print("\nFAILED:\n  " + "\n  ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
