"""
Kernel characterization (scripts/characterize.py --kernels): the per-family costs of the kernel model
(characterization "kernels": cycles per unit of work and per call) fitted on the synthetic benchmark networks of
kernel_models.py, measured layer by layer on the target. A core's cycles are linear in these costs (work counts x
costs) and a layer takes those of its slowest core, so the fit is a least squares on its linearization: non-negative,
on relative errors (every layer counts alike), and with a small ridge toward the current values, which keeps the
costs that no benchmark layer exercises; repeated a few times, as the slowest core can change. The data-movement
constants (from the disassembly) and the fallback factors are not fitted.
"""
import contextlib
import io
import json
import os
from copy import deepcopy
from dataclasses import fields, replace
from importlib import import_module

import numpy as np

import dory.Frontend_frameworks.QONNX.transformations.aladin_latency_model as alm
from dory.Frontend_frameworks.QONNX.Parser import onnx_manager as frontend
from dory.Utils.gvsoc import run_board, run_gvsoc
from dory.Utils.integer_reference import set_checksums, simulate, write_input

FIXED = ("shuffle_cycles_per_channel_8bit", "shuffle_cycles_per_channel_subbyte", "shuffle_pixel_overhead_cycles",
         "mac_fallback_factor", "grouped_fallback_efficiency")
CONFIG = {"BNRelu_bits": 32, "code reserved space": 150000, "input_bits": 8, "input_signed": False}
L2_DESCRIPTION = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                              "dory", "Hardware_targets", "PULP", "PULP_L2", "HW_description.json")


def measure(models, target, cores, output, reuse=False):
    """every benchmark network on the target (PULP_L2, Perf_final) at each core count: [(hw graph, code dir, cores,
    {layer: cycles}, network)]; reuse: the cycles of an earlier run (<app>/cycles.json) instead of running again"""
    runs = []
    for model in models:
        for n in cores:
            name = os.path.basename(model)[:-5]
            app = os.path.join(output, f"{name}_{target}_{n}cores")
            platform = {"num_cores": n, "L1_capacity": 64000, "L2_capacity": 512000}
            saved = os.path.join(app, "cycles.json")
            cached = None
            if reuse and os.path.exists(saved):     # read before the code generator wipes <app> (Parser_HW_to_C)
                with open(saved) as f:
                    cached = json.load(f)
            with contextlib.redirect_stdout(io.StringIO()):
                graph = frontend(model, dict(CONFIG)).full_graph_parsing()
                tensors = simulate(graph, write_input(graph, os.path.join(app, "ref"), model))
                hw = import_module("dory.Hardware_targets.PULP.PULP_L2.HW_Parser").onnx_manager(
                    deepcopy(graph), config_file=dict(CONFIG), **platform).full_graph_parsing()
                set_checksums(hw, tensors)          # each layer's input sparsity (LUT lookups skip zeros)
                import_module("dory.Hardware_targets.PULP.PULP_L2.C_Parser").C_Parser(
                    hw, dict(CONFIG), verbose_level="Perf_final", perf_layer="Yes", precision_library="mixed-sw",
                    app_directory=app, model_dir=os.path.join(app, "ref"), n_inputs=1, **platform).full_graph_parsing()
            if cached is not None:
                cycles = cached
            else:
                stdout = (run_gvsoc if target == "gvsoc" else run_board)(app, n)
                cycles = {line.split(",")[1]: int(line.split(",")[3]) for line in stdout.splitlines()
                          if line.startswith("PERF_LOG")}
            with open(saved, "w") as f:
                json.dump(cycles, f)
            runs.append((hw, os.path.join(app, "src"), n, cycles, name))
            print(f"  measured {name} on {n} cores: {len(cycles)} layers", flush=True)
    return runs


def _estimate(runs, characterization, constants):
    """the model's cycles of every measured layer with the given kernel constants, in a fixed order"""
    with open(L2_DESCRIPTION) as f:
        spec = json.load(f)
    c = replace(characterization, kernels=alm.KernelCostModel(**constants))
    out = []
    for hw, code, n, cycles, _ in runs:
        estimator = alm.LatencyEstimator.from_characterization(spec, c, num_cores=n, generated_code_dir=code)
        with contextlib.redirect_stdout(io.StringIO()):
            results = estimator.process(hw)
        out += [r["cycles"] for node, r in zip(hw, results) if node.name in cycles]
    return np.asarray(out, dtype=float)


def nnls(a, b, iterations=500):
    """min ||a x - b|| with x >= 0 (Lawson-Hanson)"""
    m, n = a.shape
    x, passive = np.zeros(n), np.zeros(n, dtype=bool)
    w = a.T @ (b - a @ x)
    for _ in range(iterations):
        if passive.all() or w[~passive].max() <= 1e-10:
            break
        passive[np.argmax(np.where(passive, -np.inf, w))] = True
        while True:
            z = np.zeros(n)
            z[passive] = np.linalg.lstsq(a[:, passive], b, rcond=None)[0]
            if (z[passive] > 0).all():
                x = z
                break
            mask = passive & (z <= 0)
            alpha = np.min(x[mask] / (x[mask] - z[mask]))
            x = x + alpha * (z - x)
            passive &= x > 1e-12
        w = a.T @ (b - a @ x)
    return x


def fit(runs, characterization, ridge=0.05, steps=3):
    """the fitted constants (dict) and the measured / before / after cycles of every layer"""
    measured = np.asarray([cycles[node.name] for hw, code, n, cycles, _ in runs for node in hw if node.name in cycles],
                          dtype=float)
    prior = {f.name: getattr(characterization.kernels, f.name) for f in fields(alm.KernelCostModel)}
    names = [k for k in prior if k not in FIXED]
    current = dict(prior)
    before = _estimate(runs, characterization, current)
    for _ in range(steps):
        f0 = _estimate(runs, characterization, current)
        x0 = np.asarray([current[k] for k in names])
        jacobian = np.empty((len(measured), len(names)))
        for j, k in enumerate(names):
            delta = max(0.1 * current[k], 0.05)
            f1 = _estimate(runs, characterization, {**current, k: current[k] + delta})
            jacobian[:, j] = (f1 - f0) / delta
        # relative residuals: (f0 + J (x - x0) - y) / y; ridge toward the prior, scaled by it
        a = jacobian / measured[:, None]
        b = (measured - f0 + jacobian @ x0) / measured
        scale = np.asarray([max(prior[k], 0.25) for k in names])
        a = np.vstack([a, ridge * np.diag(1.0 / scale)])
        b = np.concatenate([b, ridge * np.asarray([prior[k] for k in names]) / scale])
        x = nnls(a, b)
        current = {**current, **{k: float(round(v, 3)) for k, v in zip(names, x)}}
    after = _estimate(runs, characterization, current)
    return current, measured, before, after


def layers(runs):
    """(network, cores, layer, kernel kind) of every measured layer, in _estimate's order"""
    out = []
    for hw, code, n, cycles, network in runs:
        for node in hw:
            if node.name in cycles:
                kind = node.name.rstrip("0123456789")
                if kind.endswith("Convolution"):
                    kind = ("lut_" if getattr(node, "implementation", "") == "lut" else "") + \
                           ("depthwise" if node.group > 1 else f"conv{node.kernel_shape[0]}x{node.kernel_shape[1]}")
                out.append((network, n, node.name, kind))
    return out
