"""
Correctness of the ALADIN flow (QONNX frontend -> PULP_gvsoc with L3, PULP_L2 without, mixed-sw) on every model in
--models (default models/). Run inside the devcontainer, from the repo root:

    pytest -n 8                     # everything, GVSoC included, on 8 parallel workers (pytest-xdist)
    pytest -m "not gvsoc"           # code generation + simulator vs QONNX only (minutes)
    pytest -k "resnet and p0"       # a subset; p0, p1, p2 are the notebook's meta_platforms
    pytest tests --models DIR       # other models (pytest 7 reads conftest options only with `tests` given)

The oracle is dory/Utils/integer_reference.py: its simulation of the frontend graph must agree with QONNX, and
the generated app must reproduce it bit-exact, layer by layer, on GVSoC.
"""
import json
import os
import pathlib
import re
import subprocess
from copy import deepcopy
from importlib import import_module

import numpy as np
import pytest
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.infer_shapes import InferShapes

from dory.Frontend_frameworks.QONNX.Parser import onnx_manager as frontend
from dory.Hardware_targets.PULP.Common.Tiler.tiler_common import l1_stacks_bytes
from dory.Utils.core_utilization import utilization
from dory.Utils.gvsoc import l2_buffer_offset, measure_code_reserve, run_gvsoc
from dory.Utils.integer_reference import check_output, set_checksums, simulate, write_input

# as in notebooks/aladin.ipynb (dory_config, meta_platforms)
CONFIG = {"BNRelu_bits": 32, "code reserved space": 150000, "input_bits": 8, "input_signed": False}
PLATFORMS = [
    {"num_cores": 8, "L1_capacity": 64000, "L2_capacity": 512000},
    {"num_cores": 4, "L1_capacity": 64000, "L2_capacity": 320000},
    {"num_cores": 2, "L1_capacity": 64000, "L2_capacity": 256000},
]
platforms = pytest.mark.parametrize("platform", PLATFORMS, ids=["p0", "p1", "p2"])
BOARD = PLATFORMS[0]        # PULP on the ZCU102: 8 cores, 64 KB L1, 512 KB L2, no L3 (PULP_L2 target)
TARGETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dory", "Hardware_targets", "PULP")

# every requant is exact up to 2^-31 (Jacob et al. fixed point); QONNX computes in float32, so a value within
# its rounding noise of x.5 can round the other way (mobilenet_v1_case 1: one conv element at .500001)
QONNX_TOLERANCE = 1


def generate(model, platform, directory, target="PULP_gvsoc", c_parser=None, config=CONFIG):
    """Notebook cells 9-11 with the checksums: writes <directory>/app, returns (graph, tensors)."""
    hw_parser = import_module(f"dory.Hardware_targets.PULP.{target}.HW_Parser").onnx_manager
    C_Parser = c_parser or import_module(f"dory.Hardware_targets.PULP.{target}.C_Parser").C_Parser
    directory.mkdir(parents=True, exist_ok=True)
    ref = str(directory / "ref")
    try:
        graph = frontend(model, dict(config)).full_graph_parsing()
        hw_graph = hw_parser(
            deepcopy(graph), config_file=dict(config), **platform
        ).full_graph_parsing()
    except NotImplementedError as e:     # rejected on purpose, e.g. outputs that do not fill whole bytes
        pytest.skip(f"not supported: {e}")
    tensors = simulate(graph, write_input(graph, ref, model))   # an op the simulator lacks fails, not skips
    set_checksums(hw_graph, tensors)
    C_Parser(
        hw_graph, dict(config), verbose_level="Check_all+Perf_final", perf_layer="Yes", precision_library="mixed-sw",
        app_directory=str(directory / "app"), model_dir=ref, n_inputs=1, **platform
    ).full_graph_parsing()
    return graph, tensors


def qonnx_output(model, x):
    """Final output of the QONNX model on the integer input x, as integers of its last Quant."""
    mw = ModelWrapper(model)
    for node in mw.graph.node:          # ALADIN's "implementation" attribute is unknown to the QONNX executor
        keep = [a for a in node.attribute if a.name != "implementation"]
        del node.attribute[:]
        node.attribute.extend(keep)
    mw = mw.transform(InferShapes())
    inp, out = mw.graph.input[0].name, mw.graph.output[0].name
    s_in = mw.get_initializer(mw.find_consumer(inp).input[1])
    s_out = mw.get_initializer(mw.find_producer(out).input[1])
    y = execute_onnx(mw, {inp: x[None].astype(np.float32) * s_in})[out]
    return np.round(y / s_out).astype(np.int64).ravel()


def test_simulator_matches_qonnx(model, tmp_path):
    """The integer simulation, the oracle of the GVSoC test, agrees with the QONNX model."""
    graph = frontend(model, dict(CONFIG)).full_graph_parsing()
    x = write_input(graph, str(tmp_path), model)
    sim = simulate(graph, x)[graph[-1].output_index].ravel()
    ref = qonnx_output(model, x)
    assert np.abs(sim - ref).max() <= QONNX_TOLERANCE and sim.argmax() == ref.argmax(), (
        f"simulated {sim.tolist()} vs QONNX {ref.tolist()}"
    )


@platforms
def test_codegen(model, platform, tmp_path):
    """
    The app is generated: tiles fit in L1/L2, kernels and templates are found. Its L1 tile buffer is the L1 minus the
    stacks of the cores it uses, the budget every tiler gets (l1_stacks_bytes), and the runtime is told that count.
    """
    generate(model, platform, tmp_path)
    network_c = (tmp_path / "app" / "src" / "network.c").read_text()
    with open(os.path.join(TARGETS, "PULP_gvsoc", "HW_description.json")) as f:
        hw = json.load(f)
    l1_buffer = int(re.search(r"pmsis_l1_malloc\((\d+)\)", network_c).group(1))
    assert l1_buffer == platform["L1_capacity"] - l1_stacks_bytes(hw, platform["num_cores"])
    assert "cluster_task.nb_cores = NUM_CORES;" in network_c


@pytest.mark.parametrize("num_cores", [1, 3, 16])
def test_cluster_sizes(smallest_model, num_cores):
    """The PULP cluster has 2, 4 or 8 cores: DORY rejects any other num_cores instead of tiling for it."""
    platform = {**PLATFORMS[0], "num_cores": num_cores}
    with pytest.raises(ValueError, match="the PULP cluster has 2, 4, 8 cores"):
        generate(smallest_model, platform, pathlib.Path("app"))


@pytest.mark.gvsoc
@platforms
def test_gvsoc(model, platform, tmp_path):
    """The app runs bit-exact on GVSoC: input, weights and output checksums of every layer, and the final output."""
    graph, tensors = generate(model, platform, tmp_path)
    stdout = run_gvsoc(str(tmp_path / "app"), platform["num_cores"])     # ~30 s normally; a hang fails at 300 s
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


@pytest.mark.gvsoc
def test_measured_code_reserve(model, tmp_path):
    """
    The code reserve measured on GVSoC (measure_code_reserve) holds: regenerated with it on the smallest platform
    (p2), the app is bit-exact and its activation buffer starts within the reserve, i.e. code + startup
    allocations + activation buffer fit the platform's L2_capacity.
    """
    platform = PLATFORMS[2]
    generate(model, platform, tmp_path / "guessed")
    reserve = measure_code_reserve(str(tmp_path / "guessed" / "app"), platform["num_cores"])
    graph, tensors = generate(model, platform, tmp_path / "measured", config={**CONFIG, "code reserved space": reserve})
    stdout = run_gvsoc(str(tmp_path / "measured" / "app"), platform["num_cores"])
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)
    assert l2_buffer_offset(stdout) <= reserve, f"buffer at +{l2_buffer_offset(stdout)} B, reserve {reserve} B"


@pytest.mark.gvsoc
def test_gvsoc_l2(model, tmp_path):
    """
    The L2-only app (PULP_L2, what the ZCU102 runs) is bit-exact on GVSoC, and its static activation buffer is
    exactly the peak the allocator reaches (PULP_L2.C_Parser.l2_activation_peak replays network.c).
    """
    graph, tensors = generate(model, BOARD, tmp_path, "PULP_L2")
    try:
        stdout = run_gvsoc(str(tmp_path / "app"), BOARD["num_cores"])
    except RuntimeError as e:
        if "overflowed" in str(e):          # linker: code + constants + input + activations exceed the L2
            pytest.skip("does not fit the 512 KB L2 without L3")
        raise
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)
    peak, size = map(int, re.search(r"DORY L2 buffer peak: (\d+) of (\d+) bytes", stdout).groups())
    assert peak == size, f"the allocator peaked at {peak} B, DORY sized the buffer to {size} B"


@pytest.mark.gvsoc
def test_l2_out_of_memory(smallest_model, tmp_path):
    """
    One byte less than the computed peak and the allocator stops the app with an error instead of returning NULL
    (which corrupted memory and hung): the peak is tight and the out-of-memory path works.
    """
    l2_parser = import_module("dory.Hardware_targets.PULP.PULP_L2.C_Parser").C_Parser

    class ShortBuffer(l2_parser):
        def l2_buffer_size(self):
            return super().l2_buffer_size() - 1

    generate(smallest_model, BOARD, tmp_path, "PULP_L2", c_parser=ShortBuffer)
    with pytest.raises(RuntimeError, match="DORY L2 buffer out of memory"):
        run_gvsoc(str(tmp_path / "app"), BOARD["num_cores"])


@pytest.mark.gvsoc
def test_debug_build(smallest_model, tmp_path):
    """
    make DEBUG=1 (the build for the debugger) on the board target: bit-exact on GVSoC, in its own build directory,
    with DORY's functions at -O0 (they keep a frame pointer, as only unoptimized code does) and the pulp-nn-mixed
    kernels still at -O2 (they cannot be built at -O0).
    """
    graph, tensors = generate(smallest_model, BOARD, tmp_path, "PULP_L2")
    app = tmp_path / "app"
    stdout = run_gvsoc(str(app), BOARD["num_cores"], make_args="DEBUG=1")
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)

    elf = app / "BUILD" / "PULP" / "GCC_RISCV" / "debug" / "main" / "main"
    disassembly = subprocess.run(["/riscv-nn-toolchain/bin/riscv32-unknown-elf-objdump", "-d", str(elf)],
                                 capture_output=True, text=True, check=True).stdout
    functions = dict(re.findall(r"^[0-9a-f]+ <(\w+)>:\n(.*?)(?=\n\n)", disassembly, re.S | re.M))
    frame_pointer = {name: re.search(r"addi\s+s0,sp,", body) is not None for name, body in functions.items()}
    dory = [name for name in ("network_run_cluster", "dory_stacks_free", "checksum") if name in functions]
    dory += [name for name in functions if re.fullmatch(r"(BNRelu|Requant)\w*\d+", name)]
    kernels = [name for name in functions if name.startswith("pulp_nn_")]
    assert dory and kernels, f"functions not found in {elf}"
    assert all(frame_pointer[name] for name in dory), {name: frame_pointer[name] for name in dory}
    assert not any(frame_pointer[name] for name in kernels), [name for name in kernels if frame_pointer[name]]


@pytest.mark.gvsoc
def test_stack_guard(smallest_model, tmp_path):
    """
    The stack check of network.c (dory_stacks_free) measures exactly and stops in time: run once to read the peaks,
    then regenerate with one stack 4 bytes short of peak + the 64-byte guard band (its deepest write lands in the
    band: the app must stop naming that core), and with every stack at peak + band (bit-exact).
    """
    C_Parser = import_module("dory.Hardware_targets.PULP.PULP_gvsoc.C_Parser").C_Parser
    platform, guard = PLATFORMS[0], 64

    def with_stacks(core0, others):
        class Stacks(C_Parser):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.HW_description["HW specific parameters"].update(
                    {"accelerator core0 stack": core0, "accelerator core1-7 stack": others})
        return Stacks

    generate(smallest_model, platform, tmp_path / "default")
    stdout = run_gvsoc(str(tmp_path / "default" / "app"), platform["num_cores"])
    peak0, _, peak, _ = map(int, re.search(
        r"DORY stack peak: core 0 (\d+) of (\d+) bytes, cores 1-7 (\d+) of (\d+) bytes", stdout).groups())

    for name, sizes, core in (("core0", (peak0 + guard - 4, peak + guard), "0"),
                              ("others", (peak0 + guard, peak + guard - 4), "[1-7]")):
        generate(smallest_model, platform, tmp_path / name, c_parser=with_stacks(*sizes))
        with pytest.raises(RuntimeError, match=f"DORY stack of core {core} used"):
            run_gvsoc(str(tmp_path / name / "app"), platform["num_cores"])

    graph, tensors = generate(smallest_model, platform, tmp_path / "tight", c_parser=with_stacks(peak0 + guard, peak + guard))
    stdout = run_gvsoc(str(tmp_path / "tight" / "app"), platform["num_cores"])
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


@pytest.mark.gvsoc
def test_core_utilization(smallest_model, tmp_path):
    """
    The core count reaches the hardware (core_utilization, from GVSoC's VCD traces): with 8 and 2 cores, same memory,
    every configured core computes for a real share of the inference, the others only wake for the cluster boot,
    and 4x the cores make the app at least 1.5x faster.
    """
    res = {}
    for n in (8, 2):
        generate(smallest_model, {"num_cores": n, "L1_capacity": 64000, "L2_capacity": 512000}, tmp_path / str(n))
        res[n] = utilization(str(tmp_path / str(n) / "app"), n)
        active = {core: share for core, (share, _) in res[n]["cores"].items()}
        assert sorted(active) == list(range(8)), f"cluster cores in the trace: {sorted(active)}"
        assert all(active[c] > 0.1 for c in range(n)), f"{n} cores, active shares: {active}"
        assert all(active[c] < 0.01 for c in range(n, 8)), f"{n} cores, active shares: {active}"
    assert res[2]["cycles"] > 1.5 * res[8]["cycles"], f"cycles: 2 cores {res[2]['cycles']}, 8 cores {res[8]['cycles']}"
