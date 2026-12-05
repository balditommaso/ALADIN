"""
Correctness of the ALADIN flow (QONNX frontend -> PULP_gvsoc with L3, PULP_L2 without, mixed-sw) on every model in
--models (default models/). Run in the Docker image (./aladin-docker.sh pytest ...), from the repo root:

    pytest -n 8                     # everything, GVSoC included, on 8 parallel workers (pytest-xdist)
    pytest -m "not gvsoc"           # code generation + simulator vs QONNX only (minutes)
    pytest -k "resnet and p0"       # a subset; p0, p1, p2 are scripts/experiment.py's platforms 1, 2, 3
    pytest tests --models DIR       # other models (pytest 7 reads conftest options only with `tests` given)
    pytest tests --board -m board   # on the ZCU102 (FPGA programmed, PULP in its boot ROM); not with -n

The oracle is dory/Utils/integer_reference.py: its simulation of the frontend graph must agree with QONNX, and
the generated app must reproduce it bit-exact, layer by layer, on GVSoC.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.infer_shapes import InferShapes

from dory.Frontend_frameworks.QONNX.Parser import onnx_manager as frontend
from dory.Hardware_targets.PULP.Common.memory_plan import check as check_plan, plan_activations
from dory.Hardware_targets.PULP.Common.Tiler.tiler_common import l1_stacks_bytes
from dory.Hardware_targets.PULP.Common.Tiler.tiler_add import Tiler_Add_PULP
from dory.Hardware_targets.PULP.Common.Tiler.tiler_pool2d import Tiler_Pool2D_PULP
from dory.Hardware_targets.PULP.Common.views import DATA_MOVEMENT_LAYERS, resolve_views
from dory.Hardware_targets.PULP.PULP_L2.HW_Parser import NotSchedulable
from dory.Utils.core_utilization import utilization
from dory.Parsers.Parser_HW_to_C import Parser_HW_to_C
from dory.Utils.gvsoc import (
    l2_buffer_offset, l2_footprint, measure_code_reserve, measure_program_size, run_board, run_gvsoc,
)
from dory.Utils.integer_reference import check_output, set_checksums, simulate, write_input
from dory.Utils.Templates_writer.Layer2D_template_writer import depthwise_weight_buffer_bytes, l2_layer_template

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
# model_zoo's untrained toy models for concat / split / shuffle (export_toy.py); kept out of the default --models
TOY_MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "toy")

# every requant is exact up to 2^-31 (Jacob et al. fixed point); QONNX computes in float32, so a value within
# its rounding noise of x.5 can round the other way (mobilenet_v1_case 1: one conv element at .500001)
QONNX_TOLERANCE = 1


def generate(model, platform, directory, target="PULP_gvsoc", c_parser=None, config=CONFIG):
    """
    Notebook cells 9-11 with the checksums: writes <directory>/app, returns (graph, tensors). c_parser: a function
    of the target's C_Parser class returning the one to use (built on whichever target generates the model).
    """
    hw_parser = import_module(f"dory.Hardware_targets.PULP.{target}.HW_Parser").onnx_manager
    C_Parser = import_module(f"dory.Hardware_targets.PULP.{target}.C_Parser").C_Parser
    if c_parser:
        C_Parser = c_parser(C_Parser)
    directory.mkdir(parents=True, exist_ok=True)
    ref = str(directory / "ref")
    try:
        graph = frontend(model, dict(config)).full_graph_parsing()
        hw_graph = hw_parser(
            deepcopy(graph), config_file=dict(config), **platform
        ).full_graph_parsing()
    except NotImplementedError as e:     # rejected on purpose, e.g. outputs that do not fill whole bytes
        if target == "PULP_gvsoc" and "PULP.PULP_L2 only" in str(e):
            # channel concat / split / shuffle (shufflenet): on the L2 target the experiments use for them, not skipped
            # (skipped, shufflenet_case 3's misaligned LUT went unnoticed)
            return generate(model, platform, directory, "PULP_L2", c_parser, config)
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


def test_concat_needs_same_quantization(tmp_path):
    """
    A concat only moves integers when its inputs are quantized the same way: with one input on its own scale the
    frontend refuses it, instead of concatenating integers that mean different values.
    """
    source = os.path.join(TOY_MODELS, "ToyConcat_8bit.onnx")
    if not os.path.exists(source):
        pytest.skip(f"no {source} (model_zoo: export_toy.py)")
    mw = ModelWrapper(source)
    concat = next(n for n in mw.graph.node if n.op_type == "Concat")
    quant = mw.find_producer(concat.input[1])
    assert quant.op_type == "Quant"
    scale = np.asarray(mw.get_initializer(quant.input[1]))
    quant.input[1] = mw.make_new_valueinfo_name()               # its own scale, no longer the shared one
    mw.set_initializer(quant.input[1], (scale * 2).astype(np.float32))
    model = str(tmp_path / "ToyConcat_rescaled.onnx")
    mw.save(model)
    with pytest.raises(NotImplementedError, match="quantized differently"):
        frontend(model, dict(CONFIG)).full_graph_parsing()


def test_relu_before_signed_quant_refused(smallest_model, tmp_path):
    """
    The frontend folds a ReLU into the next Quant, whose clip then does the ReLU's job; a signed Quant would keep the
    negative values, so the frontend refuses it instead of running a network without its ReLU.
    """
    mw = ModelWrapper(smallest_model)
    quant = next((n for n in mw.graph.node if n.op_type == "Quant"
                  and (p := mw.find_producer(n.input[0])) is not None and p.op_type == "Relu"), None)
    if quant is None:
        pytest.skip(f"{smallest_model}: no Relu -> Quant")
    next(a for a in quant.attribute if a.name == "signed").i = 1
    model = str(tmp_path / "relu_signed_quant.onnx")
    mw.save(model)
    with pytest.raises(NotImplementedError, match="the ReLU would be lost"):
        frontend(model, dict(CONFIG)).full_graph_parsing()


def test_frontend_keeps_its_graphs(smallest_model, tmp_path):
    """
    The QONNX frontend's intermediate graphs (A_ to D_) stay in their log folder (in logs/Frontend, DORY's Printer
    deleted them right after), and a log path with a space removes that folder only (an unquoted rm -rf removed
    "logs/with" too).
    """
    (tmp_path / "logs" / "with").mkdir(parents=True)
    (tmp_path / "logs" / "with" / "keep").write_text("not the frontend's")
    frontend(smallest_model, dict(CONFIG)).full_graph_parsing()
    frontend(smallest_model, dict(CONFIG), log="./logs/with space").full_graph_parsing()
    for log in ("QONNX", "with space"):
        assert len(list((tmp_path / "logs" / log / "onnx_files").glob("*.onnx"))) >= 4
    assert (tmp_path / "logs" / "with" / "keep").exists()


def test_rename_links_every_concat_input():
    """
    RenameTensorsSequentially orders the graph and renames its tensors: a Concat comes after all of its producers and
    reads their renamed outputs, also its third input (only the first two were linked and renamed), while a
    third input that no node produces (a conv's bias) keeps its name.
    """
    from onnx import TensorProto, helper
    from dory.Frontend_frameworks.QONNX.transformations.rename_tensors import RenameTensorsSequentially
    nodes = [helper.make_node("Relu", ["x"], ["a"]), helper.make_node("Concat", ["a", "b", "c"], ["y"], axis=1),
             helper.make_node("Relu", ["x"], ["b"]), helper.make_node("Relu", ["x"], ["c"]),
             helper.make_node("Conv", ["y", "w", "bias"], ["z"])]
    value = lambda name, c: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, c, 4, 4])
    graph = helper.make_graph(nodes, "g", [value("x", 2)], [value("z", 2)], initializer=[
        helper.make_tensor("w", TensorProto.FLOAT, [2, 6, 1, 1], [0.0] * 12),
        helper.make_tensor("bias", TensorProto.FLOAT, [2], [0.0] * 2)])
    model = ModelWrapper(helper.make_model(graph)).transform(RenameTensorsSequentially())
    order = [n.op_type for n in model.graph.node]
    concat = next(n for n in model.graph.node if n.op_type == "Concat")
    produced = [o for n in model.graph.node[:order.index("Concat")] for o in n.output]
    assert order.index("Concat") == 3 and sorted(concat.input) == sorted(produced)
    assert next(n for n in model.graph.node if n.op_type == "Conv").input[2] == "bias"


@pytest.mark.parametrize("after", ["Relu", "Add"])
def test_narrow_activation_quant_refused(after, request, tmp_path):
    """
    The kernels clip activations to the full range of their type, the integer reference to the Quant's: a
    narrow-range activation Quant (-127..127) is refused instead of failing the checksums without a reason (after an
    Add, QONNX and the reference would even agree within its tolerance). Narrow weights are fine: folded before.
    """
    models = os.path.abspath(request.config.getoption("--models"))
    source = os.path.join(models, "resnet_case 1.onnx" if after == "Add" else "DummyConv_im2col.onnx")
    if not os.path.exists(source):
        pytest.skip(f"no {source}")
    mw = ModelWrapper(source)
    quant = mw.find_consumer(next(n for n in mw.graph.node if n.op_type == after).output[0])
    if quant.op_type == "Relu":                     # Add -> Relu -> Quant
        quant = mw.find_consumer(quant.output[0])
    assert quant.op_type == "Quant"
    next(a for a in quant.attribute if a.name == "narrow").i = 1
    model = str(tmp_path / "narrow_activation.onnx")
    mw.save(model)
    with pytest.raises(NotImplementedError, match="narrow-range"):
        frontend(model, dict(CONFIG)).full_graph_parsing()


def test_dead_static_quant_refused(smallest_model, tmp_path):
    """A weight Quant whose output nothing reads is a broken graph: the frontend says so (a TypeError before)."""
    mw = ModelWrapper(smallest_model)
    conv = next(n for n in mw.graph.node if n.op_type == "Conv")
    quant = mw.find_producer(conv.input[1])
    conv.input[1] = quant.input[0]                  # the conv reads the float weights: the Quant is left dangling
    model = str(tmp_path / "dead_weight_quant.onnx")
    mw.save(model)
    with pytest.raises(ValueError, match="dead leaf"):
        frontend(model, dict(CONFIG)).full_graph_parsing()


@pytest.mark.parametrize("layer, width, channels, error", [
    ("Addition", 3, 6, "adds 4 values at a time"),                  # 18 values a row: 2 per row left unwritten
    ("Convolution", 1, None, "fills its right padding with the next row"),     # 3x3 depthwise, padding 1
])
def test_writer_refuses_tiles_kernels_cannot_compute(layer, width, channels, error, request):
    """
    The template writer refuses the tiles the kernels compute wrong: an addition whose rows are not a multiple of 4
    values (pulp_nn_add_* has no tail), a left-padded depthwise window that also runs past the input's right edge.
    """
    model = os.path.join(os.path.abspath(request.config.getoption("--models")), "efficientnet_case 2.onnx")
    if not os.path.exists(model):
        pytest.skip(f"no {model}")
    graph, _ = l2_hw_graph(model)
    node = next(n for n in graph if layer in n.name and (layer == "Addition" or (n.group > 1 and n.pads[1] > 0)))
    tile = node.tiling_dimensions["L1"]["input_dimensions"]
    node.tiling_dimensions["L1"]["input_dimensions"] = [channels or tile[0], tile[1], width]
    with pytest.raises(NotImplementedError, match=error):
        l2_layer_template(node, "mixed-sw")


def test_depthwise_weight_buffer_matches_kernels():
    """
    The template writer's L1 check reserves the buffer where the depthwise kernels unpack sub-byte weights: per core,
    what each XpulpV2 pulp_nn_depthwise_* offsets pWtBuffer by, for a 3x3 kernel on 8 cores (8-bit weights: unused).
    """
    kernels = sorted(pathlib.Path(TARGETS, "Backend_Kernels", "pulp-nn-mixed", "XpulpV2", "32bit", "src",
                                  "Depthwise").glob("pulp_nn_depthwise*.c"))
    assert kernels
    for path in kernels:
        source = path.read_text()
        x_bits, y_bits, w_bits = (int(b) for b in re.findall(r"_[ui](\d)", path.stem))
        per_core = 0
        if len(re.findall(r"\bpWtBase\b", source)) > 1:          # the kernel writes the unpacked weights
            shift = re.search(r"pWtBase = pWtBuffer \+ \(core_id \* \(kernel_size << (\d)\)\)", source)
            per_core = 9 << int(shift.group(1))
        assert depthwise_weight_buffer_bytes(8, 3, 3, x_bits, y_bits, w_bits) == 8 * per_core, path.stem


def test_mixed_width_add_refused(request, tmp_path):
    """
    The add templates move both inputs with the first one's tile sizes (only the strides use the second's width), so
    a 4-bit + 8-bit addition read the wrong pixels: code generation refuses it with its reason instead.
    """
    source = os.path.join(os.path.abspath(request.config.getoption("--models")), "resnet_case 1.onnx")
    if not os.path.exists(source):
        pytest.skip(f"no {source}")
    mw = ModelWrapper(source)
    add = next(n for n in mw.graph.node if n.op_type == "Add")
    quant = mw.find_producer(add.input[1])
    assert quant.op_type == "Quant" and int(mw.get_initializer(quant.input[3])) == 4
    quant.input[3] = mw.make_new_valueinfo_name()               # its own bit width, 8, not the shared 4
    mw.set_initializer(quant.input[3], np.array(8.0, dtype=np.float32))
    model = str(tmp_path / "mixed_width_add.onnx")
    mw.save(model)
    with pytest.raises(NotImplementedError, match="addition of 4-bit and 8-bit inputs|addition of 8-bit and 4-bit"):
        generate(model, PLATFORMS[0], tmp_path)


@pytest.mark.parametrize("kind", ["add", "pool"])
def test_l1_tiles_budget_the_layout_gaps(kind):
    """
    The template writer places a layer's L1 buffers with 8-byte gaps, 40 bytes in all: a tiler that budgeted 0
    (additions, a whole pool layer) or 20 (pool tiles) accepted tiles the writer then refused ("the tiler under-counted
    it"). A layer that fits the L1 with 20 bytes to spare, but not with the gaps, must be tiled.
    """
    c, h, w = 16, 16, 16
    out = [c, h, w] if kind == "add" else [c, h // 2, w // 2]       # a 2x2 / 2 max pool
    full = c * h * w * (2 if kind == "add" else 1) + int(np.prod(out))
    node = SimpleNamespace(
        tiling_dimensions={"L2": {"input_dimensions": [c, h, w], "output_dimensions": out, "constants_memory": 0}},
        input_activation_bits=8, second_input_activation_bits=8, output_activation_bits=8, kernel_shape=[2, 2],
        strides=[2, 2], pads=[0, 0, 0, 0], constant_names=[], constant_bits=32,
        HW_description={"memory": {"L1": {"dimension": full + 20}},
                        "HW specific parameters": {"accelerator core0 stack": 0, "accelerator core1-7 stack": 0}})
    tiler = (Tiler_Add_PULP if kind == "add" else Tiler_Pool2D_PULP)(
        SimpleNamespace(HW_node=node, num_cores=8, double_buffering=2))
    _, tile_in, _ = tiler.get_tiling(2)
    assert tile_in != [c, h, w]


@pytest.mark.parametrize("l2, from_l3", [(12000, True), (32000, True), (62000, False)])
def test_pool_l3_input_tiles_cover_output(l2, from_l3):
    """
    A pool tiled at the L3 level runs h_out // rows equal tiles (the L3 template's n_tile_x for an input streamed from
    L3, n_tile_y for an output written to it), so the output rows of a tile must divide h_out: 2x2/s2 on 60x60x16,
    from L3 in 32 KB of L2, took 8-row input tiles (7 tiles of 4 rows); from L2 in 62 KB, 4-row output tiles (7 again):
    output rows 28-29 were never computed.
    """
    c, hw, k, s = 16, 60, 2, 2
    out = (hw - k) // s + 1
    node = SimpleNamespace(kernel_shape=[k, k], strides=[s, s], pads=[0, 0, 0, 0], input_dimensions=[hw, hw],
                           output_dimensions=[out, out], input_channels=c, output_channels=c,
                           input_activation_bits=8, output_activation_bits=8, constant_names=[], constant_bits=32,
                           input_activation_memory=c * hw * hw, output_activation_memory=c * out * out,
                           constants_memory=0, L3_input=0, HW_description={"memory": {"L2": {"dimension": l2}}})
    producer = SimpleNamespace(tiling_dimensions={    # a conv that writes its output to L3 4 rows at a time, or to L2
        "L2": {"output_dimensions": [c, 4 if from_l3 else hw, hw], "output_activation_memory": l2},
        "L3": {"output_dimensions": [c, hw, hw]}})
    tiler = Tiler_Pool2D_PULP(SimpleNamespace(HW_node=node, previous_HW_node=producer, code_reserved_space=0,
                                              num_cores=8))
    _, (_, h_in, _), (_, h_out, _) = tiler.get_tiling(3)
    if from_l3:
        assert node.L3_input == 1 and h_in < hw
        rows = (h_in - (k - 1) + (s - 1)) // s       # Layer2D_template_writer: h_out_L2, n_tile_x = out // rows
        assert out % rows == 0
    else:
        assert node.L3_input == 0 and h_out < out    # the output goes to L3 in tiles: n_tile_y = out // h_out
    assert out % h_out == 0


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
def test_l1_buffer_allocation_fails_loudly(smallest_model, tmp_path):
    """
    Generated for all of the 64 KiB L1 (L1_capacity 65536), the tile buffer and the cluster stacks exceed the L1 the
    runtime has free: the app stops with an error instead of running every layer on a NULL L1 buffer.
    """
    platform = {**PLATFORMS[0], "L1_capacity": 65536}
    generate(smallest_model, platform, tmp_path)
    with pytest.raises(RuntimeError, match="could not allocate its [0-9]+-byte L1 tile buffer"):
        run_gvsoc(str(tmp_path / "app"), platform["num_cores"])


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
    The L2-only app (PULP_L2, what the ZCU102 runs) is bit-exact on GVSoC, with every layer's tensors where the
    static memory plan put them (Common/memory_plan.py; no allocator at run time).
    """
    try:
        graph, tensors = generate(model, BOARD, tmp_path, "PULP_L2")
        stdout = run_gvsoc(str(tmp_path / "app"), BOARD["num_cores"])
    except NotSchedulable as e:             # activations + weights + input exceed the L2, refused before building
        pytest.skip(f"does not fit the 512 KB L2 without L3: {str(e)[:80]}")
    except RuntimeError as e:
        if "overflowed" in str(e):          # linker: code + constants + input + activations exceed the L2
            pytest.skip("does not fit the 512 KB L2 without L3")
        raise
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


def test_memory_plan(model, tmp_path):
    """
    The L2-only target's static memory plan matches the graph, recomputed here: every layer's inputs were produced
    by an earlier layer and are still alive when it runs, its output is born there, the network output lives to the
    end; no two tensors alive together share bytes (memory_plan.check); main.c's buffer is exactly the plan.
    """
    try:
        generate(model, BOARD, tmp_path, "PULP_L2")
    except NotSchedulable as e:
        pytest.skip(f"does not fit the 512 KB L2 without L3: {str(e)[:80]}")
    graph = frontend(model, dict(CONFIG)).full_graph_parsing()
    hw_parser = import_module("dory.Hardware_targets.PULP.PULP_L2.HW_Parser").onnx_manager
    manager = hw_parser(deepcopy(graph), config_file=dict(CONFIG), **BOARD)
    hw = manager.full_graph_parsing()
    plan = plan_activations(hw, manager.views)
    root = lambda t: manager.views[t].root if t in manager.views else t     # channel views live in their root
    for i, node in enumerate(hw):
        out = plan.tensors[root(node.output_index)]
        if node.output_index in manager.views:      # a part of a concat: its root is born at its first part
            assert out.first <= i <= out.last
        else:
            assert out.first == i
        for t in node.input_indexes:
            if root(t) in plan.tensors:     # not the network input, which is outside the buffer
                tensor = plan.tensors[root(t)]
                assert tensor.first < i <= tensor.last, f"layer {i} reads {t}, not alive then"
    assert plan.tensors[hw[-1].output_index].last == len(hw)
    check_plan(plan)
    main_c = (tmp_path / "app" / "src" / "main.c").read_text()
    assert int(re.search(r"l2_buffer\[(\d+)\]", main_c).group(1)) == plan.size


@pytest.mark.gvsoc
def test_program_reserve(smallest_model, tmp_path):
    """
    The schedulability check of the L2-only target accounts for the whole L2:
    - DORY's data as the check counts it (activation plan + weights + input) is exactly what the build puts in L2
      for it (the Weights_*, L2_input_h, l2_buffer arrays of the ELF);
    - with the program measured on a build (measure_program_size) in the config, an L2 one byte smaller than
      activations + weights + input + program is refused before building, and the exact size is accepted.
    """
    generate(smallest_model, BOARD, tmp_path / "build", "PULP_L2")
    used, dory = l2_footprint(str(tmp_path / "build" / "app"), BOARD["num_cores"])
    graph = frontend(smallest_model, dict(CONFIG)).full_graph_parsing()
    hw_parser = import_module("dory.Hardware_targets.PULP.PULP_L2.HW_Parser").onnx_manager
    hw = hw_parser(deepcopy(graph), config_file=dict(CONFIG), **BOARD).full_graph_parsing()
    weights = sum(Parser_HW_to_C.weights_bytes(n).size for n in hw)
    inputs = int(hw[0].tiling_dimensions["L2"]["input_activation_memory"])
    assert dory == hw[0].activation_buffer_size + weights + inputs, f"ELF {dory} B vs the check's DORY data"

    program = measure_program_size(str(tmp_path / "build" / "app"), BOARD["num_cores"], slack=0)
    assert used - dory <= program < used - dory + 1024              # rounded up to 1 KB, no slack
    config = {**CONFIG, "program reserved space": program}
    total = hw[0].activation_buffer_size + weights + inputs + program
    with pytest.raises(NotSchedulable, match=f"program {program} B"):
        generate(smallest_model, {**BOARD, "L2_capacity": total - 1}, tmp_path / "short", "PULP_L2", config=config)
    generate(smallest_model, {**BOARD, "L2_capacity": total}, tmp_path / "exact", "PULP_L2", config=config)


def test_not_schedulable(smallest_model, tmp_path):
    """
    With less L2 than activations + weights + input, generation refuses the network, naming the layer where memory
    is fullest, instead of producing an app that cannot run.
    """
    with pytest.raises(NotSchedulable, match="not schedulable in 16000 B of L2.*fullest at layer"):
        generate(smallest_model, {**BOARD, "L2_capacity": 16000}, tmp_path, "PULP_L2")


# Concat / Split / ChannelShuffle without spare buffers (Common/views.py), on model_zoo's toy models
TOYS = [f"{name}_{bits}" for name in ("ToyConcat", "ToySplit", "ToyShuffle", "ToyShuffleV2", "ToyShuffleNetV2")
        for bits in ("8bit", "4bit")]
# 2 cores and 12 KB of L1: the toys' 32x32 layers no longer fit L1 whole (4-bit ones neither), they move several
# tiles over the views, the shuffles several row tiles
TILED = {"num_cores": 2, "L1_capacity": 12000, "L2_capacity": 256000}


def toy(name):
    path = os.path.join(TOY_MODELS, f"{name}.onnx")
    if not os.path.exists(path):
        pytest.skip(f"no {path} (model_zoo: export_toy.py)")
    return path


def l2_hw_graph(model, platform=BOARD):
    """The PULP_L2 HW graph of a model and its HW parser (whose .views are the channel views)."""
    graph = frontend(model, dict(CONFIG)).full_graph_parsing()
    manager = import_module("dory.Hardware_targets.PULP.PULP_L2.HW_Parser").onnx_manager(
        deepcopy(graph), config_file=dict(CONFIG), **platform)
    return manager.full_graph_parsing(), manager


def test_views():
    """
    ToySplit on PULP_L2: Split and Concat leave the graph. The two halves of the stem output are views of it at
    channels 0 and 8; the branch convs write their outputs into the concat's root at channels 0 and 8, and the
    layers get the root's channel count for their DMA strides; the plan places the roots, with each view at its
    root's address plus its byte offset, and its check (views inside their roots) passes.
    """
    hw, manager = l2_hw_graph(toy("ToySplit_8bit"))
    views, plan = manager.views, plan_activations(hw, manager.views)
    assert not [n.name for n in hw if n.name in ("Concat", "Split")]
    stem, left, right, mix = hw[0], hw[1], hw[2], hw[3]
    halves = [views[t] for t in (left.input_indexes[0], right.input_indexes[0])]
    assert [(v.root, v.offset, v.channels, v.root_channels) for v in halves] == \
           [(stem.output_index, 0, 8, 16), (stem.output_index, 8, 8, 16)]
    parts = [views[n.output_index] for n in (left, right)]
    concat = parts[0].root
    assert [(v.root, v.offset) for v in parts] == [(concat, 0), (concat, 8)] and mix.input_indexes == [concat]
    assert (left.x_root_channels, right.x_root_channels, left.y_root_channels, right.y_root_channels) == (16,) * 4
    assert not hasattr(stem, "y_root_channels") and not hasattr(mix, "x_root_channels")     # whole tensors
    assert right.plan_input_offsets == [plan.offsets[stem.output_index] + 8]                 # 8 channels x 8 bits
    assert right.plan_output_offset == plan.offsets[concat] + 8 and left.plan_output_offset == plan.offsets[concat]
    assert right.view_in == [(8, 16)] and right.view_out == (8, 16) and mix.view_in == [(0, 0)]
    check_plan(plan)
    # the root lives from its first part's layer to its reader
    assert (plan.tensors[concat].first, plan.tensors[concat].last) == (1, 3)


def test_shufflenet_unit_in_place():
    """
    ToyShuffleV2 on PULP_L2, no copy anywhere: both shuffles run in place (their output is their input's bytes),
    and the stride-1 unit runs in the stem's buffer: the split's left half stays where the stem wrote it, the
    branch's last conv writes into the right half (dead once the branch's first conv has read it), the shuffle
    reorders that buffer. The plan's views lie in their roots (check).
    """
    hw, manager = l2_hw_graph(toy("ToyShuffleV2_8bit"))
    views, plan = manager.views, plan_activations(hw, manager.views)
    assert [n.name for n in hw if n.name in DATA_MOVEMENT_LAYERS] == ["ChannelShuffle", "ChannelShuffle"]
    shuffles = [n for n in hw if n.name == "ChannelShuffle"]
    assert all(s.plan_input_offsets == [s.plan_output_offset] for s in shuffles)
    stem, branch_in, branch_out = hw[0], hw[1], hw[3]
    buffer = views[stem.output_index].root
    assert views[branch_in.input_indexes[0]].root == buffer and views[branch_in.input_indexes[0]].offset == 8
    assert views[branch_out.output_index].root == buffer and views[branch_out.output_index].offset == 8
    assert views[shuffles[0].input_indexes[0]].root == buffer
    check_plan(plan)


@pytest.mark.gvsoc
@pytest.mark.parametrize("platform", [BOARD, TILED], ids=["board", "tiled"])
@pytest.mark.parametrize("name", TOYS)
def test_views_gvsoc(name, platform, tmp_path):
    """
    Concat / Split / ChannelShuffle are bit-exact on GVSoC (PULP_L2): every layer's input and output checksum,
    computed on the view's strided bytes, and the final output. On TILED, some layer reading or writing a view, or
    a shuffle, moves several L1 tiles, i.e. the tile addresses in the root and the row tiles are exercised too.
    """
    hw, _ = l2_hw_graph(toy(name), platform)
    involved = [n for n in hw if hasattr(n, "x_root_channels") or hasattr(n, "y_root_channels") or
                n.name in DATA_MOVEMENT_LAYERS]
    assert involved, "no layer reads or writes a channel view, no data movement layer"
    if platform is TILED and all(n.tiling_dimensions["L1"]["output_dimensions"] ==
                                 n.tiling_dimensions["L2"]["output_dimensions"] for n in involved):
        pytest.skip("every layer with a view still fits L1 whole: nothing more than on the board platform")
    graph, tensors = generate(toy(name), platform, tmp_path, "PULP_L2")
    stdout = run_gvsoc(str(tmp_path / "app"), platform["num_cores"])
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


@pytest.mark.gvsoc
@pytest.mark.parametrize("platform", [BOARD, TILED], ids=["board", "tiled"])
@pytest.mark.parametrize("bits", ["8bit", "4bit"])
def test_fallbacks_gvsoc(bits, platform, tmp_path, monkeypatch):
    """
    The fallbacks are bit-exact on GVSoC too: ToyShuffleV2 with every Concat input copied (Copy layers, writing
    into the concat's channels) and every shuffle out of place, forced.
    """
    import dory.Hardware_targets.PULP.PULP_L2.HW_Parser as l2_parser
    graph = frontend(toy(f"ToyShuffleV2_{bits}"), dict(CONFIG)).full_graph_parsing()
    copies = {(n.output_index, p) for n in graph if n.name == "Concat" for p in range(len(n.input_indexes))}
    out_of_place = {n.output_index for n in graph if n.name == "ChannelShuffle"}
    monkeypatch.setattr(l2_parser, "resolve_views", lambda g: resolve_views(g, copies, out_of_place))
    hw, _ = l2_hw_graph(toy(f"ToyShuffleV2_{bits}"), platform)
    assert [n.name for n in hw].count("Copy") == 4
    assert all(s.plan_input_offsets != [s.plan_output_offset] for s in hw if s.name == "ChannelShuffle")
    graph, tensors = generate(toy(f"ToyShuffleV2_{bits}"), platform, tmp_path, "PULP_L2")
    stdout = run_gvsoc(str(tmp_path / "app"), platform["num_cores"])
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


@pytest.mark.gvsoc
@pytest.mark.parametrize("fallbacks", [False, True], ids=["in-place", "fallbacks"])
def test_single_buffer_gvsoc(fallbacks, tmp_path, monkeypatch):
    """
    With no room in L1 for a second tile, ChannelShuffle and Copy run single buffered, one row per tile, and stay
    bit-exact on GVSoC (ToyShuffleV2: in-place shuffles, or every Concat input copied and every shuffle out of place).
    """
    from dory.Hardware_targets.PULP.Common.Tiler.tiler_data_movement import Tiler_DataMovement_PULP
    import dory.Hardware_targets.PULP.PULP_L2.HW_Parser as l2_parser

    def one_row_short_of_double(tiler):         # the L1 for 2 single-buffered rows, minus a byte
        node = tiler.HW_node
        row = node.input_dimensions[1] * node.input_channels * node.input_activation_bits // 8
        return (2 if node.name == "ChannelShuffle" else 1) * 2 * row - 1
    monkeypatch.setattr(Tiler_DataMovement_PULP, "_available_l1_memory", one_row_short_of_double)
    if fallbacks:
        graph = frontend(toy("ToyShuffleV2_8bit"), dict(CONFIG)).full_graph_parsing()
        copies = {(n.output_index, p) for n in graph if n.name == "Concat" for p in range(len(n.input_indexes))}
        out_of_place = {n.output_index for n in graph if n.name == "ChannelShuffle"}
        monkeypatch.setattr(l2_parser, "resolve_views", lambda g: resolve_views(g, copies, out_of_place))
    hw, _ = l2_hw_graph(toy("ToyShuffleV2_8bit"))
    moving = [n for n in hw if n.name in DATA_MOVEMENT_LAYERS]
    assert moving and all(n.double_buffering == 1 for n in moving)
    assert all(n.tiling_dimensions["L1"]["input_dimensions"][1] == 1 for n in moving)
    graph, tensors = generate(toy("ToyShuffleV2_8bit"), BOARD, tmp_path, "PULP_L2")
    stdout = run_gvsoc(str(tmp_path / "app"), BOARD["num_cores"])
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


def _node(name, inputs, output, in_out, bits=8, **attributes):
    """A DORY node as resolve_views sees it: in_out = (input, output) channels, 4x4 pixels."""
    return SimpleNamespace(name=name, input_indexes=inputs, output_index=output, input_channels=in_out[0],
                           output_channels=in_out[1], input_dimensions=[4, 4], output_dimensions=[4, 4],
                           input_activation_bits=bits, output_activation_bits=bits, **attributes)


SPLIT_INTO_CONCAT = [   # ShuffleNetV2's stride-1 unit: one half of a split goes straight into a concat
    _node("Convolution", ["in"], "a", (3, 16)), _node("Split", ["a"], "l", (16, 8), start=0, end=8),
    _node("Split", ["a"], "r", (16, 8), start=8, end=16), _node("Convolution", ["r"], "b1", (8, 8)),
    _node("Convolution", ["b1"], "b", (8, 8)), _node("Concat", ["l", "b"], "c", (8, 16), channels=[8, 8]),
    _node("Convolution", ["c"], "out", (16, 4))]


@pytest.mark.parametrize("graph, copies, placed", [
    # b over the split's right half, dead once the branch's first conv has read it: no copy, one buffer
    (SPLIT_INTO_CONCAT, 0, {"l": ("a", 0), "r": ("a", 8), "b": ("a", 8), "c": ("a", 0)}),
    # ... not with a one-conv branch: that conv would write over the half it is reading
    (SPLIT_INTO_CONCAT[:3] + [_node("Convolution", ["r"], "b", (8, 8))] + SPLIT_INTO_CONCAT[5:],
     1, {"b": ("c", 8), "r": ("a", 8)}),
    # ... nor if the right half is read after b is written: the left half is copied into a buffer of c's own
    (SPLIT_INTO_CONCAT[:6] + [_node("Convolution", ["r"], "r2", (8, 16)), _node("Addition", ["c", "r2"], "out", (16, 16))],
     1, {"b": ("c", 8), "r": ("a", 8)}),
    # one tensor in two concats: the second concat overlaps the first, a copy of a at its end ([a | b | a copy])
    ([_node("Convolution", ["in"], "a", (3, 8)), _node("Convolution", ["a"], "b", (8, 8)),
      _node("Concat", ["a", "b"], "c", (8, 16), channels=[8, 8]), _node("Concat", ["b", "a"], "d", (8, 16), channels=[8, 8]),
      _node("Addition", ["c", "d"], "out", (16, 16))],
     1, {"c": ("buffer d", 0), "d": ("buffer d", 8), "a_copy_d_1": ("buffer d", 16)}),
    # the network input is not in the buffers: copied into the concat
    ([_node("Convolution", ["in"], "a", (3, 3)), _node("Concat", ["in", "a"], "c", (3, 6), channels=[3, 3]),
      _node("Convolution", ["c"], "out", (6, 4))],
     1, {"in_copy_c_0": ("c", 0), "a": ("c", 3)}),
    ([_node("Convolution", ["in"], "a", (3, 8)), _node("Concat", ["a", "a"], "c", (8, 16), channels=[8, 8]),
      _node("Convolution", ["c"], "out", (16, 4))],
     1, {"a": ("c", 0), "a_copy_c_1": ("c", 8)}),
    # a shuffle runs in place...
    ([_node("Convolution", ["in"], "a", (3, 8)), _node("ChannelShuffle", ["a"], "s", (8, 8), groups=2),
      _node("Convolution", ["s"], "out", (8, 4))],
     0, {"s": ("a", 0)}),
    # ... unless its input is read after it
    ([_node("Convolution", ["in"], "a", (3, 8)), _node("ChannelShuffle", ["a"], "s", (8, 8), groups=2),
      _node("Convolution", ["s"], "b", (8, 8)), _node("Addition", ["a", "b"], "out", (8, 8))],
     0, {"s": ("s", 0), "a": ("a", 0)}),
], ids=["split-into-concat", "one-conv-branch", "half-read-later", "two-concats", "network-input",
        "twice-in-a-concat", "shuffle", "shuffle-input-read-later"])
def test_views_resolved(graph, copies, placed):
    """
    Where every tensor lands ((root, first channel)) and how many Copy layers that takes; the result has no two
    writes on the same bytes while the first one's values are still read (the resolver's own check, run again).
    """
    executed, views = resolve_views(graph)
    assert [n.name for n in executed].count("Copy") == copies
    assert {t: (views[t].root, views[t].offset) for t in placed} == placed
    assert not [n.name for n in executed if n.name in ("Concat", "Split")]


@pytest.mark.parametrize("graph, error", [
    # 3 channels of 4 bits: the second part would start in the middle of a byte
    ([_node("Convolution", ["in"], "a", (3, 3), bits=4), _node("Convolution", ["in"], "b", (3, 5), bits=4),
      _node("Concat", ["a", "b"], "c", (3, 8), bits=4, channels=[3, 5]), _node("Convolution", ["c"], "out", (8, 4), bits=4)],
     "whole bytes"),
    ([_node("Split", ["in"], "l", (8, 4), start=0, end=4), _node("Convolution", ["l"], "out", (4, 4))],
     "network input cannot be split"),
    ([_node("Convolution", ["in"], "a", (3, 8)), _node("Convolution", ["in"], "b", (3, 8)),
      _node("Concat", ["a", "b"], "out", (8, 16), channels=[8, 8])],
     "network output must be a layer's own output"),
], ids=["half-byte-offset", "network-input-split", "network-output-concat"])
def test_views_refused(graph, error):
    """What no placement covers is refused, not miscompiled."""
    with pytest.raises(NotImplementedError, match=error):
        resolve_views(graph)


def test_views_l3_refused(tmp_path):
    """The L3 target (PULP_gvsoc) refuses Concat / Split: only PULP_L2 places them as views."""
    with pytest.raises(NotImplementedError, match="PULP.PULP_L2 only"):
        frontend_graph = frontend(toy("ToySplit_8bit"), dict(CONFIG)).full_graph_parsing()
        import_module("dory.Hardware_targets.PULP.PULP_gvsoc.HW_Parser").onnx_manager(
            frontend_graph, config_file=dict(CONFIG), **BOARD).full_graph_parsing()


@pytest.mark.gvsoc
def test_prints_outside_measurements(tmp_path):
    """
    The app prints nothing between two measured layers (network.c keeps the results and prints them after the last
    layer): with every layer checked and a perf line per layer, ToyShuffleNetV2 sums within 0.5% of the cycles of the
    same network measured with no print at all. With the prints between layers it was 0.9% more on GVSoC, 3.2% on the
    board: a printf evicts the layers' code from the instruction cache, and the board's UART transfer overlaps. What
    remains (0.35%, 2026-11-14) is the counter's pause / resume around the checksums, in Check_all builds only: the
    experiments measure Perf_final builds, which have neither checksums nor pauses.
    """
    model = toy("ToyShuffleNetV2_8bit")
    graph = frontend(model, dict(CONFIG)).full_graph_parsing()
    tensors = simulate(graph, write_input(graph, str(tmp_path / "ref"), model))
    C_Parser = import_module("dory.Hardware_targets.PULP.PULP_L2.C_Parser").C_Parser
    cycles = {}
    for verbose, perf in (("Check_all+Perf_final", "Yes"), ("Perf_final", "No")):
        hw, _ = l2_hw_graph(model)
        set_checksums(hw, tensors)
        app = str(tmp_path / f"app_{perf}")
        C_Parser(hw, dict(CONFIG), verbose_level=verbose, perf_layer=perf, precision_library="mixed-sw",
                 app_directory=app, model_dir=str(tmp_path / "ref"), n_inputs=1, **BOARD).full_graph_parsing()
        stdout = run_gvsoc(app, BOARD["num_cores"])
        if perf == "Yes":
            assert not check_output(stdout, graph, tensors)
            cycles[perf] = sum(int(line.split(",")[3]) for line in stdout.splitlines() if line.startswith("PERF_LOG"))
        else:
            assert "PERF_LOG" not in stdout
            cycles[perf] = int(re.findall(r"num cycles: (\d+)", stdout)[-1])     # print_perf("Final", ...)
    assert abs(cycles["Yes"] - cycles["No"]) <= 0.005 * cycles["No"], cycles


@pytest.mark.gvsoc
def test_two_bit_activations(tmp_path):
    """
    2-bit activations compile and run bit-exact: pulp-nn-mixed's pulp_nn_im2col_u2_to_u8 built its leftover with
    bitextu(x, 2, 2 * e) in a loop, and p.extractu's offset is an immediate GCC -O2 cannot fold (it does not unroll 4
    iterations): the build failed. 12 channels x 3 columns = 36 elements per im2col row, 2 words of 16 and a leftover
    of 4; a depthwise layer with 2-bit outputs and a conv reading them.
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts",
                                    "characterize"))
    from kernel_models import build
    model = str(tmp_path / "two_bit.onnx")
    build("two_bit", (3, 16, 16), [("conv", 12, 3, 1, 1, 8, 2, "default"), ("conv", 24, 3, 1, 1, 4, 4, "default"),
                                   ("conv", 24, 3, 1, 0, 4, 2, "default"), ("conv", 32, 3, 2, 1, 4, 8, "default"),
                                   ("pool", 2, 2), ("fc", 10, 8)], model)
    graph, tensors = generate(model, BOARD, tmp_path, "PULP_L2")
    kernels = os.listdir(tmp_path / "app" / "src")
    assert any(k.startswith("pulp_nn_conv_u2_") for k in kernels), kernels      # a conv reading 2-bit activations
    stdout = run_gvsoc(str(tmp_path / "app"), BOARD["num_cores"])
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


@pytest.mark.gvsoc
def test_measured_window(tmp_path):
    """
    A layer's measured cycles are its whole iteration of network.c, everything the layer costs, which is what the
    latency model counts: on the L3 target the L3 -> L2 preload of its weights and the residual save / restore are
    inside the window, the Check_all checksums are paused out (with them and a perf line per layer, the cycles sum
    within 0.5% of the same app with no print at all, as in test_prints_outside_measurements). DummyConv_im2col: on the L3 target its weights are in L3.
    """
    model = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "DummyConv_im2col.onnx")
    if not os.path.exists(model):
        pytest.skip(f"no {model}")
    graph = frontend(model, dict(CONFIG)).full_graph_parsing()
    tensors = simulate(graph, write_input(graph, str(tmp_path / "ref"), model))
    hw_parser = import_module("dory.Hardware_targets.PULP.PULP_gvsoc.HW_Parser").onnx_manager
    C_Parser = import_module("dory.Hardware_targets.PULP.PULP_gvsoc.C_Parser").C_Parser
    cycles = {}
    for verbose, perf in (("Check_all+Perf_final", "Yes"), ("Perf_final", "No")):
        hw = hw_parser(deepcopy(graph), config_file=dict(CONFIG), **BOARD).full_graph_parsing()
        set_checksums(hw, tensors)
        app = tmp_path / f"app_{perf}"
        C_Parser(hw, dict(CONFIG), verbose_level=verbose, perf_layer=perf, precision_library="mixed-sw",
                 app_directory=str(app), model_dir=str(tmp_path / "ref"), n_inputs=1, **BOARD).full_graph_parsing()
        network_c = (app / "src" / "network.c").read_text()
        layers = network_c.index("for (int i = 0; i <", network_c.index("int weight_l_cnt = 0;"))   # the layer loop
        body = network_c[layers:network_c.index("// every layer's results")]
        order = [body.index("pi_perf_start()"), body.index("cl_ram_read(L2_weights"),
                 body.index("execute_layer_fork((void *) &largs)"), body.index("dir = !dir"),
                 body.rindex("pi_perf_read(PI_PERF_CYCLES)")]
        assert order == sorted(order), order
        for at in [m.start() for m in re.finditer(r"checksum_sum\(", body)]:
            assert body.rindex("pi_perf_stop()", 0, at) > body.rindex("pi_perf_start()", 0, at)
        stdout = run_gvsoc(str(app), BOARD["num_cores"])
        if perf == "Yes":
            assert not check_output(stdout, graph, tensors)
            cycles[perf] = sum(int(line.split(",")[3]) for line in stdout.splitlines() if line.startswith("PERF_LOG"))
        else:
            cycles[perf] = int(re.findall(r"num cycles: (\d+)", stdout)[-1])     # print_perf("Final", ...)
    assert abs(cycles["Yes"] - cycles["No"]) <= 0.005 * cycles["No"], cycles


@pytest.mark.gvsoc
def test_experiment_script(smallest_model, tmp_path):
    """
    scripts/experiment.py, the flow the plots read, on one model and two platforms with the default --verbose
    (Perf_final, measurement only: bit-exactness is the other tests' job): writes notebooks/plot.ipynb's CSVs, with
    their names and columns.
    """
    name = os.path.basename(smallest_model)[:-len(".onnx")]
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "experiment.py")
    subprocess.run([sys.executable, script, "--model", name, "--models-dir", os.path.dirname(smallest_model),
                    "--platform", "1", "3", "--output", "out"], check=True, cwd=tmp_path)
    assert {"Op.", "MACs", "Memory", "BOPs", "implementation"} <= set(pd.read_csv(tmp_path / "out" / f"STEP1_{name}.csv"))
    for p in (1, 3):
        estimate = pd.read_csv(tmp_path / "out" / f"STEP2_{name}_platform {p}_latency.csv")
        assert list(estimate) == ["name", "latency", "family", "hardware"]
        assert (tmp_path / "out" / "apps" / f"{name}_p{p}" / "generation.json").exists()
        measured = pd.read_csv(tmp_path / "out" / f"STEP3_paltform {p}_{name}.csv")
        assert list(measured) == ["layer_name", "MACs", "num_cycles", "MAC_per_cycle", "num_cores", "L1_mem",
                                  "L2_mem", "L1_tiling", "L2_tiling"]
        assert len(measured) > 0 and (measured["num_cycles"] > 0).all()
        assert (measured["num_cores"] == PLATFORMS[p - 1]["num_cores"]).all()
        generation = json.loads((tmp_path / "out" / "apps" / f"{name}_p{p}" / "generation.json").read_text())
        assert generation["characterization"] == "gvsoc"        # what scripts/estimate.py estimates it with
    timing = pd.read_csv(tmp_path / "out" / "timing.csv")
    assert list(timing) == ["model", "platform", "generation_s", "estimate_s", "measurement_s", "hardware"]
    assert len(timing) == 2 and timing["measurement_s"].notna().all()
    # scripts/estimate.py estimates the kept configurations again, with the characterization they were estimated with
    estimated = {p: (tmp_path / "out" / f"STEP2_{name}_platform {p}_latency.csv").read_text() for p in (1, 3)}
    script = os.path.join(os.path.dirname(script), "estimate.py")
    subprocess.run([sys.executable, script, "--campaign", "out", "--models-dir", os.path.dirname(smallest_model)],
                   check=True, cwd=tmp_path)
    for p in (1, 3):
        assert (tmp_path / "out" / f"STEP2_{name}_platform {p}_latency.csv").read_text() == estimated[p]


def _experiment():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    return import_module("experiment")


@pytest.mark.parametrize("error, falls_back", [
    (NotSchedulable("not schedulable in 256000 B of L2"), True),
    (RuntimeError("GVSoC: build/run failed. region `L2' overflowed by 1024 bytes"), True),
    (RuntimeError("GVSoC: build/run failed. internal compiler error: Segmentation fault"), False),
])
def test_auto_falls_back_only_when_too_big(error, falls_back, monkeypatch):
    """--hardware auto measures on PULP_gvsoc (L3) only a model that does not fit the L2, not one whose build failed"""
    experiment = _experiment()
    targets = []

    def step2(model_path, platform, args):
        targets.append(args.hardware)
        if args.hardware == "PULP_L2":
            raise error
        return "generated"

    monkeypatch.setattr(experiment, "step2", step2)
    args = SimpleNamespace(requested_hardware="auto", run_on="gvsoc")
    if falls_back:
        assert experiment.generate_on("model.onnx", PLATFORMS[0], args) == "generated"
        assert targets == ["PULP_L2", "PULP_gvsoc"]
    else:
        with pytest.raises(RuntimeError, match="internal compiler error"):
            experiment.generate_on("model.onnx", PLATFORMS[0], args)
        assert targets == ["PULP_L2"]


@pytest.mark.parametrize("run_on", ["gvsoc", "none"])
def test_experiment_leaves_no_stale_results(run_on, tmp_path, monkeypatch):
    """
    A configuration whose measurement fails leaves no STEP3, not the previous run's next to the new STEP2 (the plots
    pick a campaign by its STEP3 files and read its STEP2); without a measurement (--run-on none) the previous STEP3
    stays and only the STEP2 is replaced; timing.csv keeps its six columns, measurement_s empty without one.
    """
    experiment = _experiment()
    out = tmp_path / "out"
    out.mkdir()
    step2_path, step3_path = out / "STEP2_m_platform 1_latency.csv", out / "STEP3_paltform 1_m.csv"
    step2_path.write_text("stale estimate")
    step3_path.write_text("stale measurement")

    def step4(*args):
        raise RuntimeError("GVSoC: no result after 360 s, the app hangs")

    monkeypatch.setattr(experiment, "step1", lambda *args: None)
    monkeypatch.setattr(experiment, "generate_on", lambda *args: (None, None, None))
    monkeypatch.setattr(experiment, "step3", lambda name, p, hw, platform, args, path: open(path, "w").write("new"))
    monkeypatch.setattr(experiment, "step4", step4)
    monkeypatch.setattr(sys, "argv", ["experiment.py", "--model", "m", "--models-dir", str(tmp_path),
                                      "--output", str(out), "--run-on", run_on])
    with pytest.raises(SystemExit) as exit_code:
        experiment.main()
    assert step2_path.read_text() == "new"
    if run_on == "none":
        assert exit_code.value.code == 0 and step3_path.read_text() == "stale measurement"
        timing = pd.read_csv(out / "timing.csv")
        assert list(timing) == experiment.TIMING_COLUMNS and timing["measurement_s"].isna().all()
    else:
        assert exit_code.value.code == 1 and not step3_path.exists() and not (out / "timing.csv").exists()


@pytest.mark.board
def test_board(smallest_model, tmp_path):
    """
    On PULP on the ZCU102, runs back to back without CPU_RESET, all bit-exact: after a run the app returns to the UART
    boot ROM by itself (the next load only works if it did), and network.c resets the cluster before opening it (the
    next program would otherwise wake the cluster cores in the previous program's overwritten runtime loop and hang):
    normal -> debug -> normal (different binaries) -> normal (the same one). Needs pulp-zcu102's bitstream with the
    pulp_soc patch 0002 (cluster->SoC CDC reset).
    """
    graph, tensors = generate(smallest_model, BOARD, tmp_path, "PULP_L2")
    for make_args in ("", "DEBUG=1", "", ""):
        stdout = run_board(str(tmp_path / "app"), BOARD["num_cores"], make_args=make_args)
        failures = check_output(stdout, graph, tensors)
        assert not failures, f"make {make_args}:\n" + "\n".join(failures)


@pytest.mark.board
@pytest.mark.parametrize("name", TOYS)
def test_views_board(name, tmp_path):
    """
    Concat / Split / ChannelShuffle on PULP on the ZCU102, bit-exact layer by layer: strided DMA into and out of
    channel views, in-place shuffles, ShuffleNetV2's unit in one buffer, on the real cluster DMA and L2.
    """
    graph, tensors = generate(toy(name), BOARD, tmp_path, "PULP_L2")
    stdout = run_board(str(tmp_path / "app"), BOARD["num_cores"])
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


@pytest.mark.board
@pytest.mark.parametrize("bits", ["8bit", "4bit"])
def test_fallbacks_board(bits, tmp_path, monkeypatch):
    """The fallbacks on the ZCU102: ToyShuffleV2 with every Concat input copied and every shuffle out of place."""
    import dory.Hardware_targets.PULP.PULP_L2.HW_Parser as l2_parser
    graph = frontend(toy(f"ToyShuffleV2_{bits}"), dict(CONFIG)).full_graph_parsing()
    copies = {(n.output_index, p) for n in graph if n.name == "Concat" for p in range(len(n.input_indexes))}
    out_of_place = {n.output_index for n in graph if n.name == "ChannelShuffle"}
    monkeypatch.setattr(l2_parser, "resolve_views", lambda g: resolve_views(g, copies, out_of_place))
    graph, tensors = generate(toy(f"ToyShuffleV2_{bits}"), BOARD, tmp_path, "PULP_L2")
    stdout = run_board(str(tmp_path / "app"), BOARD["num_cores"])
    failures = check_output(stdout, graph, tensors)
    assert not failures, "\n".join(failures)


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
    platform, guard = PLATFORMS[0], 64

    def with_stacks(core0, others):
        def build(C_Parser):            # on the target generate picks (PULP_L2 for a shufflenet)
            class Stacks(C_Parser):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.HW_description["HW specific parameters"].update(
                        {"accelerator core0 stack": core0, "accelerator core1-7 stack": others})
            return Stacks
        return build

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
