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
import shutil
import sys
import time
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
from dory.Hardware_targets.PULP.PULP_L2.HW_Parser import NotSchedulable
from dory.Utils.gvsoc import measure_code_reserve, measure_program_size, run_board, run_gvsoc
from dory.Utils.integer_reference import check_output, set_checksums, simulate, write_input

PLATFORMS = {       # numbered as in the CSV names
    1: {"num_cores": 8, "L1_capacity": 64000, "L2_capacity": 512000},
    2: {"num_cores": 4, "L1_capacity": 64000, "L2_capacity": 320000},
    3: {"num_cores": 2, "L1_capacity": 64000, "L2_capacity": 256000},
}
APP = "./application"
REF_DIR = "./output/reference"
TIMING_COLUMNS = ["model", "platform", "generation_s", "estimate_s", "measurement_s", "hardware"]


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
    args.config = config
    if not args.no_fit_reserve:
        if args.hardware == "PULP_L2":
            config["program reserved space"] = measure_program_size(
                APP, platform["num_cores"], platform="fpga" if args.run_on == "board" else "gvsoc",
                make_args=args.make_args)
        else:
            config["code reserved space"] = measure_code_reserve(APP, platform["num_cores"], make_args=args.make_args)
        hw_graph = generate(graph, tensors, args.hardware, config, platform, args.verbose)
    return graph, tensors, hw_graph


def estimate(hw_graph, hardware, platform, characterization, code_dir):
    """the analytical latency estimate of every layer, its calibration family and the target (a STEP2 table)"""
    with open(os.path.join(ROOT, "dory", "Hardware_targets", "PULP", hardware, "HW_description.json")) as f:
        raw_hw_spec = json.load(f)
    raw_hw_spec["memory"]["L1"]["dimension"] = int(platform["L1_capacity"])
    raw_hw_spec["memory"]["L2"]["dimension"] = int(platform["L2_capacity"])
    estimator = alm.LatencyEstimator.from_characterization(raw_hw_spec, characterization,
                                                           num_cores=platform["num_cores"], generated_code_dir=code_dir)
    results = estimator.process(hw_graph)
    return pd.DataFrame([{"name": r["name"], "latency": r["cycles"], "family": alm.calibration_family(node, r),
                          "hardware": hardware} for node, r in zip(hw_graph, results)])


def step3(name, p, hw_graph, platform, args, estimated_path):
    """
    The analytical latency estimate of every layer (no calibration: scripts/calibrate.py fits it on measurements of
    other configurations), with its calibration family and the target; the generated sources and the generation
    settings are kept in <output>/apps/<model>_p<p>, to estimate again later without measuring (scripts/estimate.py).
    """
    characterization = "zcu102" if args.run_on == "board" else "gvsoc"
    estimate(hw_graph, args.hardware, platform, characterization, os.path.join(APP, "src")).to_csv(
        estimated_path, index=False)
    kept = os.path.join(args.output, "apps", f"{name}_p{p}")
    shutil.rmtree(kept, ignore_errors=True)
    for d in ("src", "inc"):
        shutil.copytree(os.path.join(APP, d), os.path.join(kept, d))
    with open(os.path.join(kept, "generation.json"), "w") as f:
        json.dump({"hardware": args.hardware, "config": args.config, "platform": platform,
                   "characterization": characterization}, f, indent=1)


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
    with open(measured_path + ".tmp", "w", newline="") as f:     # complete or absent: renamed once written
        writer = csv.writer(f)
        writer.writerow(["layer_name", "MACs", "num_cycles", "MAC_per_cycle", "num_cores", "L1_mem", "L2_mem",
                         "L1_tiling", "L2_tiling"])
        for info, layer in zip((r for r in rows if len(r) == 6), tiling):
            _, layer_name, macs, cycles, perf, cores = info
            writer.writerow([layer_name, int(macs), int(cycles), float(perf), int(cores), platform["L1_capacity"],
                             platform["L2_capacity"], tile_bytes(layer["Tiling_parameters"]["L1"]),
                             tile_bytes(layer["Tiling_parameters"]["L2"])])
    os.replace(measured_path + ".tmp", measured_path)


def generate_on(model_path, platform, args):
    """step 2 on the requested target; auto: PULP_L2, or PULP_gvsoc (L3) when the model does not fit the L2"""
    args.hardware = args.requested_hardware
    if args.hardware != "auto":
        return step2(model_path, platform, args)
    args.hardware = "PULP_L2"
    try:
        return step2(model_path, platform, args)
    except Exception as l2_error:
        # only a model that does not fit the L2: a schedule that does not fit, or a program the linker found too big
        # (any other error, e.g. a compiler crash, is no reason to measure the model with L3 transfers)
        if args.run_on == "board" or not (isinstance(l2_error, NotSchedulable) or "overflowed" in str(l2_error)):
            raise
        lines = str(l2_error).splitlines()        # the reason: a schedule that does not fit, or the link's overflow
        reason = next((line for line in lines if "overflowed by" in line or "not schedulable" in line), lines[0])
        print(f"PULP_L2: {reason.strip()[:200]} -> PULP_gvsoc (L3)", flush=True)
        args.hardware = "PULP_gvsoc"
        return step2(model_path, platform, args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True,
                    help="model names in --models-dir (with or without .onnx), or all")
    ap.add_argument("--platform", nargs="+", type=int, choices=sorted(PLATFORMS), default=[1],
                    help="1: 8 cores, 512 KB L2; 2: 4 cores, 320 KB; 3: 2 cores, 256 KB; all with 64 KB L1")
    ap.add_argument("--hardware", choices=["auto", "PULP_L2", "PULP_gvsoc"], default="auto",
                    help="PULP_L2: everything in L2 (GVSoC or the board); PULP_gvsoc: L3, GVSoC only; auto: PULP_L2 "
                         "if the model fits, PULP_gvsoc otherwise (on the board: PULP_L2)")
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
    args.requested_hardware = args.hardware
    if args.run_on == "board" and args.hardware == "PULP_gvsoc":
        ap.error("--run-on board needs --hardware PULP_L2 (or auto)")

    names = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(args.models_dir, "*.onnx"))) \
        if args.model == ["all"] else [m[:-5] if m.endswith(".onnx") else m for m in args.model]
    os.makedirs(args.output, exist_ok=True)
    failed = []
    for name in names:
        model_path = os.path.join(args.models_dir, f"{name}.onnx")
        for p in args.platform:
            print(f"\n=== {name}, platform {p} ({args.requested_hardware}, {args.run_on})", flush=True)
            measured_path = os.path.join(args.output, f"STEP3_paltform {p}_{name}.csv")   # sic: plot.ipynb's name
            estimated_path = os.path.join(args.output, f"STEP2_{name}_platform {p}_latency.csv")
            # a run that fails leaves none of its results, not the previous run's next to new ones (the plots pick a
            # campaign by its STEP3 files); without a measurement the previous one stays, estimated again
            for stale in [estimated_path] + ([measured_path] if args.run_on != "none" else []):
                if os.path.exists(stale):
                    os.remove(stale)
            try:
                times = {"model": name, "platform": p}
                started = time.perf_counter()
                step1(model_path, name, args.output)
                graph, tensors, hw_graph = generate_on(model_path, PLATFORMS[p], args)
                times["generation_s"] = time.perf_counter() - started      # frontend, DORY scheduling, code
                print(f"    target: {args.hardware}", flush=True)
                started = time.perf_counter()
                step3(name, p, hw_graph, PLATFORMS[p], args, estimated_path)
                times["estimate_s"] = time.perf_counter() - started        # the latency model (and keeping the app)
                if args.run_on != "none":
                    started = time.perf_counter()
                    step4(graph, tensors, PLATFORMS[p], args, measured_path)
                    times["measurement_s"] = time.perf_counter() - started  # build and run on GVSoC or the board
                times["hardware"] = args.hardware
                timing_path = os.path.join(args.output, "timing.csv")
                # fixed columns: without a measurement, measurement_s is empty, not the next column's value
                pd.DataFrame([times], columns=TIMING_COLUMNS).to_csv(
                    timing_path, mode="a", header=not os.path.exists(timing_path), index=False)
                print(f"=== {name}, platform {p}: done", flush=True)
            except Exception:
                traceback.print_exc()
                failed.append(f"{name}, platform {p}")
    if failed:
        print("\nFAILED:\n  " + "\n  ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
