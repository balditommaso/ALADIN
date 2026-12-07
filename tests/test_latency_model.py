"""The latency model's platform characterization (characterization/<name>.json), its generic transfer links, and the
L3 <-> L2 requests of DORY's L3 target (dory_l3.py)."""
import json
import os
import re
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.characterization import (
    DIRECTORY, load_characterization)
from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.config import ExecutionConfig, LinkModel
from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import DMATransferSpec
from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.dma import estimate_dma_transfer, link_name
from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.dory_l3 import (
    l3_requests, read_network_arrays, tiled_from_l3, wrapper_requests)

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
# the kernels mixed-sw compiles, whose work partition the latency model mirrors
KERNEL_SOURCES = os.path.join(os.path.dirname(MODELS), "dory", "Hardware_targets", "PULP", "Backend_Kernels",
                              "pulp-nn-mixed", "XpulpV2", "32bit", "src")


def kernel_sources(directory, pattern=r".*\.c$"):
    """{name: source} of the XpulpV2 kernels in src/<directory> whose file name matches pattern"""
    path = os.path.join(KERNEL_SOURCES, directory)
    return {f[:-2]: open(os.path.join(path, f)).read() for f in sorted(os.listdir(path)) if re.match(pattern, f)}


@pytest.mark.parametrize("name, links", [("gvsoc", {"L2->L1", "L1->L2", "L3->L2", "L2->L3"}),
                                         ("zcu102", {"L2->L1", "L1->L2"})])
def test_characterization(name, links):
    """the shipped characterizations are complete; GVSoC has the L3 links, the ZCU102 (no L3) only L2 <-> L1"""
    c = load_characterization(name)
    assert set(c.links) == links
    assert c.reference_cores == 8


@pytest.mark.parametrize("section, change", [("kernels", "drop"), ("kernels", "add"), ("links", "drop"),
                                             ("top", "add")])
def test_characterization_refuses_incomplete(tmp_path, section, change):
    """a missing or an unknown constant (or section, e.g. the former contention model's) is an error: no default
    hides in the code"""
    data = json.loads((DIRECTORY / "gvsoc.json").read_text())
    target = {"links": data["links"]["L2->L1"], "top": data}.get(section, data.get(section))
    if change == "drop":
        target.pop(next(iter(target)))
    else:
        target["not_a_constant"] = 1.0
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="characterization"):
        load_characterization(path)


def test_link_cost():
    """Supplementary Eq. B.3 on any link: ceil(D / B) + setup per request, plus issue and wait costs"""
    assert link_name("L3_TO_L2") == "L3->L2"
    links = {"L3->L2": LinkModel(bandwidth_bytes_per_cycle=2.0, setup_cycles=100, issue_cycles=3, wait_cycles=5)}
    transfer = DMATransferSpec(name="w", direction="L3_TO_L2", length_1d_copy=1001, number_of_1d_copies=1,
                               number_of_2d_copies=1, stride_1d=1001, stride_2d=1001, barrier_calls=1)
    r = estimate_dma_transfer(transfer, ExecutionConfig(num_cores=8), links)
    assert r["cycles"] == 501 + 100 + 3 + 5


def test_l3_residual_replay():
    """network.c's L3 residual handling, replayed: a branch output saved (written) and restored (read) later"""
    graph = [SimpleNamespace(tiling_dimensions={}) for _ in range(4)]
    arrays = {"allocate_layer": [1, 0, 1, 0], "weights_size": [100, 0, 300, 0],
              "activations_size": [8, 16, 32, 64], "activations_out_size": [16, 32, 64, 8],
              "branch_input": [0, 0, 0, 1], "branch_output": [1, 0, 0, 0], "branch_change": [0, 0, 0, 0],
              "L3_input_layers": [0, 0, 0, 0], "L3_output_layers": [0, 0, 0, 0]}
    requests = l3_requests(graph, arrays, num_cores=8)
    flat = [[(r.name, r.direction, r.length_1d_copy) for r in layer] for layer in requests]
    assert flat == [[("l3_weights_preload", "L3_TO_L2", 100), ("l3_branch_save", "L2_TO_L3", 16)], [],
                    [("l3_weights_preload", "L3_TO_L2", 300), ("l3_bypass_restore", "L3_TO_L2", 16)], []]


def test_l3_requests_match_generated_code(tmp_path):
    """
    dory_l3 against the code DORY generates for vgg_case 3 on platform 3 (256 KB of L2: layers tiled from L3): the
    sizes and counts of each L3 wrapper's requests are those of its pi_cl_ram_read / write calls and loops, the
    weight preloads those of network.h; an L2-target app has no network.h arrays (no L3 traffic)
    """
    model = os.path.join(MODELS, "vgg_case 3.onnx")
    if not os.path.exists(model):
        pytest.skip(f"no {model}")
    from test_models import CONFIG, PLATFORMS, frontend
    platform = PLATFORMS[2]
    graph = frontend(model, dict(CONFIG)).full_graph_parsing()
    hw = import_module("dory.Hardware_targets.PULP.PULP_gvsoc.HW_Parser").onnx_manager(
        deepcopy(graph), config_file=dict(CONFIG), **platform).full_graph_parsing()
    import_module("dory.Hardware_targets.PULP.PULP_gvsoc.C_Parser").C_Parser(
        hw, dict(CONFIG), verbose_level="Perf_final", perf_layer="Yes", precision_library="mixed-sw",
        app_directory=str(tmp_path / "app"), model_dir=str(tmp_path), n_inputs=1, **platform).full_graph_parsing()
    arrays = read_network_arrays(tmp_path / "app" / "src")
    assert arrays is not None
    requests = l3_requests(hw, arrays, platform["num_cores"])
    preload = sum(r.length_1d_copy for layer in requests for r in layer if r.name == "l3_weights_preload")
    assert preload == sum(w for w, a in zip(arrays["weights_size"], arrays["allocate_layer"]) if a)
    wrapped = [node for node in hw if tiled_from_l3(node)]
    assert wrapped
    for node in wrapped:
        source = (tmp_path / "app" / "src" / f"{node.prefixed_name}.c").read_text()
        expected = sorted((name, size) for name, size in
                          ((r.name, r.length_1d_copy) for r in wrapper_requests(node, platform["num_cores"])))
        roles = {"w": "l3_weights", "k": "l3_k", "l": "l3_lambda", "bias": "l3_bias"}
        first = re.findall(r"pi_cl_ram_read\(ram, l3_W[^,]*, db\[i_db_w\]\.(\w+), (\d+),", source)
        tiles_w = re.search(r"for \(int k = 0; k < (\d+); k\+\+\)", source)
        found = [(roles[role], int(size)) for role, size in first] * (int(tiles_w.group(1)) if tiles_w else 0)
        x = re.findall(r"pi_cl_ram_read\(ram, l3_x[^,]*, db\[[^]]*\]\.x, (\d+),", source)
        tiles_x = re.search(r"for \(int j = 0; j < (\d+); j\+\+\)", source)
        if x:
            found += [("l3_input", int(x[0]))] * (int(tiles_x.group(1)) if tiles_x and len(x) > 1 else 1)
        y = re.findall(r"pi_cl_ram_write\(ram, l3_y[^,]*, db\[[^]]*\]\.y, (\d+),", source)
        if y:
            found += [("l3_output", int(y[0]))] * int(tiles_x.group(1))
        assert sorted(found) == expected, node.prefixed_name


def test_data_movement_structure():
    """
    kernels/data_movement.py on a 4-bit shuffle of 24 channels, 16x16, rows of 8: per tile one transfer in, one out;
    the permutation splits each tile's pixels over the cores (14 cycles per sub-byte channel, 6 per pixel); a copy
    has no permutation
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.data_movement import (
        estimate_data_movement)
    c = load_characterization("gvsoc")
    node = SimpleNamespace(name="ChannelShuffle3", input_activation_bits=4, input_channels=24, input_dimensions=[16, 16],
                           view_in=[(0, 0)], view_out=(0, 0), double_buffering=2,
                           tiling_dimensions={"L1": {"input_dimensions": [24, 8, 16]}})
    r = estimate_data_movement(node, ExecutionConfig(num_cores=8), c.links, c.kernels, c.control)
    assert r["tiles"] == 2 and len(r["dma"]["transfers"]) == 4
    assert r["compute"]["cycles"] == 2 * (8 * 16 // 8) * (24 * c.kernels.shuffle_cycles_per_channel_subbyte
                                         + c.kernels.shuffle_pixel_overhead_cycles)
    copy = estimate_data_movement(SimpleNamespace(**{**vars(node), "name": "Copy3"}), ExecutionConfig(num_cores=8),
                                  c.links, c.kernels, c.control)
    assert copy["compute"]["cycles"] == 0 and copy["dma"]["cycles"] == r["dma"]["cycles"]


@pytest.mark.gvsoc
@pytest.mark.parametrize("bits", [8, 4])
def test_data_movement_accuracy(bits, tmp_path):
    """
    The data-movement model before any calibration: every channel shuffle of ToyShuffleNetV2 within 12% of its GVSoC
    cycles (Perf_final build; 2026-11-14: 8 bit -8.0..+4.3%, 4 bit -6.4..-1.2%)
    """
    from dory.Utils.gvsoc import run_gvsoc
    from test_models import BOARD, CONFIG, l2_hw_graph, toy
    import dory.Frontend_frameworks.QONNX.transformations.aladin_latency_model as alm
    hw, _ = l2_hw_graph(toy(f"ToyShuffleNetV2_{bits}bit"))
    import_module("dory.Hardware_targets.PULP.PULP_L2.C_Parser").C_Parser(
        hw, dict(CONFIG), verbose_level="Perf_final", perf_layer="Yes", precision_library="mixed-sw",
        app_directory=str(tmp_path / "app"), model_dir=str(tmp_path), n_inputs=1, **BOARD).full_graph_parsing()
    stdout = run_gvsoc(str(tmp_path / "app"), BOARD["num_cores"])
    measured = {line.split(",")[1]: int(line.split(",")[3]) for line in stdout.splitlines()
                if line.startswith("PERF_LOG")}
    with open(os.path.join(os.path.dirname(MODELS), "dory", "Hardware_targets", "PULP", "PULP_L2",
                           "HW_description.json")) as f:
        spec = json.load(f)
    estimator = alm.LatencyEstimator.from_characterization(spec, "gvsoc", num_cores=BOARD["num_cores"],
                                                           generated_code_dir=str(tmp_path / "app" / "src"))
    shuffles = [(node.name, r["cycles"]) for node, r in zip(hw, estimator.process(hw))
                if node.name.startswith("ChannelShuffle")]
    assert shuffles
    for name, cycles in shuffles:
        assert abs(cycles - measured[name]) <= 0.12 * measured[name], (name, cycles, measured[name])


def _characterize_module(name):
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(MODELS), "scripts", "characterize"))
    return import_module(name)


def test_nnls():
    """kernel_fit's Lawson-Hanson NNLS: recovers a non-negative solution with zeros, and clamps at 0 what would be
    negative"""
    nnls = _characterize_module("kernel_fit").nnls
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, size=(40, 6))
    x = np.array([2.0, 0.0, 0.5, 0.0, 3.0, 1.0])
    assert np.allclose(nnls(a, a @ x), x, atol=1e-8)
    unconstrained = np.linalg.lstsq(a, a @ x - 2 * a[:, 1], rcond=None)[0]
    assert unconstrained[1] < 0 and nnls(a, a @ x - 2 * a[:, 1])[1] == 0


def test_kernel_models_accepted(tmp_path):
    """every benchmark network of the kernel characterization goes through DORY's frontend and the PULP_L2 parser"""
    from test_models import BOARD, CONFIG, frontend
    kernel_models = _characterize_module("kernel_models")
    for name, shape, layers in kernel_models.NETWORKS:
        path = str(tmp_path / f"{name}.onnx")
        kernel_models.build(name, shape, layers, path)
        graph = frontend(path, dict(CONFIG)).full_graph_parsing()
        hw = import_module("dory.Hardware_targets.PULP.PULP_L2.HW_Parser").onnx_manager(
            deepcopy(graph), config_file=dict(CONFIG), **BOARD).full_graph_parsing()
        timed = [layer for layer in layers if layer[0] in ("conv", "pool", "fc")]
        assert len(hw) >= len(timed), name


def test_kernel_cost_model():
    """KernelCostModel.mac: the cost of a MAC by weight precision (8, 4, 2 bits); costs cannot be negative"""
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.config import KernelCostModel
    c = load_characterization("zcu102").kernels
    assert [c.mac("conv", b) for b in (8, 4, 2)] == [c.conv_mac_w8, c.conv_mac_w4, c.conv_mac_w2]
    assert [c.mac("conv_single", b) for b in (8, 4, 2)] == [c.conv_single_mac_w8, c.conv_single_mac_w4,
                                                             c.conv_single_mac_w2]
    assert [c.mac("depthwise", b) for b in (8, 4, 2)] == [c.depthwise_mac_w8, c.depthwise_mac_w4, c.depthwise_mac_w2]
    assert [c.mac("linear", b) for b in (8, 4, 2)] == [c.linear_mac_w8, c.linear_mac_w4, c.linear_mac_w2]
    with pytest.raises(ValueError):
        KernelCostModel(conv_call=-1.0)


@pytest.mark.parametrize("implementation, weight_bits", [("mac", 8), ("mac", 4), ("mac", 2), ("lut", 4)])
@pytest.mark.parametrize("columns", [4, 3])
def test_conv_work_and_cycles(implementation, weight_bits, columns):
    """
    kernels/conv.py (Supplementary B.2): a core's work in pulp_nn_conv_* is its MACs (lookups in a LUT kernel) of the
    pixels it computes in pairs and of the leftover pixels, one per row with an odd number of columns, the im2col
    rows it copies (an output pixel and a kernel row each) and its output values; its cycles are the work times the
    unit costs (a MAC at the weight precision, paired or leftover; a lookup, paired or not, plus its non-zero part,
    scaled by the share of products with both operands non-zero) plus the call
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import CoreWork, KernelComputeSpec
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.conv import conv_cycles, conv_work_for_core
    c = load_characterization("zcu102").kernels
    kernel = KernelComputeSpec(name="k", input_height=4, input_width=4, input_channels=8, output_height=4,
                               output_width=4, output_channels=16, kernel_height=3, kernel_width=3, stride_height=1,
                               stride_width=1, padding_top=1, padding_bottom=1, padding_left=1, padding_right=1,
                               input_bits=8, weight_bits=weight_bits, implementation=implementation,
                               weight_zero_fraction=0.5, input_zero_fraction=0.2)
    pixels, single = 2 * columns, 2 * (columns % 2)                   # two rows of `columns` pixels
    item = CoreWork(core_id=0, output_y_start=0, output_y_stop=2, output_x_start=0, output_x_stop=columns,
                    output_pixels=pixels, macs=pixels * 16 * 72)
    work = conv_work_for_core(kernel, item)
    assert work == {"products": (pixels - single) * 16 * 72, "single_products": single * 16 * 72,
                    "im2col_rows": pixels * 3, "outputs": pixels * 16}
    if implementation == "lut":
        products = pixels * 16 * 72 * (c.lut_lookup + 0.5 * 0.8 * c.lut_nonzero)
    else:
        products = 16 * 72 * ((pixels - single) * c.mac("conv", weight_bits)
                              + single * c.mac("conv_single", weight_bits))
    assert conv_cycles(kernel, work, c) == pytest.approx(
        products + pixels * 3 * c.conv_im2col_row + pixels * 16 * c.conv_output + c.conv_call)


def test_family_calibration():
    """
    calibration.fit_family_factors / calibrate (Supplementary Eq. B.26 with a quantile): per family alpha_f is the
    quantile of measured / estimated, so that share of its calibration layers is covered; a family without
    measurements gets the median of the families' factors
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.calibration import calibrate, fit_family_factors
    rng = np.random.default_rng(1)
    rows = [("conv", 1000.0, 1000.0 * r) for r in rng.uniform(1.0, 1.4, 200)] + \
           [("pool", 100.0, 100.0 * r) for r in rng.uniform(0.6, 0.8, 200)]
    factors = fit_family_factors(rows, quantile=0.9)
    assert factors["conv"] == pytest.approx(np.quantile([m / e for f, e, m in rows if f == "conv"], 0.9))
    assert factors["pool"] < 0.8 < factors["conv"]
    covered = np.mean([calibrate(e, f, factors) >= m for f, e, m in rows])
    assert covered >= 0.9
    assert factors["*"] == pytest.approx(np.median([factors["conv"], factors["pool"]]))
    assert calibrate(10.0, "unseen", factors) == int(np.ceil(10.0 * factors["*"]))
    with pytest.raises(ValueError):
        fit_family_factors([], quantile=0.9)


@pytest.mark.parametrize("bits, group", [((8, 8, 8), 1), ((4, 4, 4), 2), ((8, 2, 8), 4), ((4, 2, 4), 4)])
def test_depthwise_channel_groups(bits, group):
    """
    kernels/depthwise.py: pulp_nn_depthwise_* processes together the G = 8 / min(b_x, b_w, b_y) channels sharing a
    byte, and the cores split groups (the kernel's chunks): 32 channels on 8 cores
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import KernelComputeSpec
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.depthwise import (
        channels_per_group, partition_pulp_nn_depthwise_channels)
    x, w, y = bits
    kernel = KernelComputeSpec(name="k", input_height=8, input_width=8, input_channels=32, output_height=8,
                               output_width=8, output_channels=32, kernel_height=3, kernel_width=3, stride_height=1,
                               stride_width=1, padding_top=1, padding_bottom=1, padding_left=1, padding_right=1,
                               groups=32, kernel_kind="depthwise", input_bits=x, weight_bits=w, output_bits=y)
    assert channels_per_group(kernel) == group
    work = partition_pulp_nn_depthwise_channels(kernel, 8)
    assert sum(item.channel_pairs for item in work) == 32 // group
    assert sum(item.output_values for item in work) == 32 * 64


@pytest.mark.parametrize("groups, c_in, c_out, depthwise", [
    (1, 1, 16, False),          # a grayscale first layer: pulp_nn_conv (DORY: flag_DW = group > 1)
    (1, 3, 16, False),
    (32, 32, 32, True),
    (2, 4, 4, False),           # grouped, two input channels per group
])
def test_depthwise_classification(groups, c_in, c_out, depthwise):
    """the model calls a conv depthwise where DORY does, in its kernel name, its spec and the shared rule"""
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import (
        KernelComputeSpec, is_depthwise_conv)
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.source import infer_pulp_kernel_name
    assert is_depthwise_conv(groups, c_in, c_out) == depthwise
    node = SimpleNamespace(op_type="Conv", group=groups, input_channels=c_in, output_channels=c_out,
                           input_activation_bits=8, output_activation_bits=8, weight_bits=8)
    assert infer_pulp_kernel_name(node).startswith("pulp_nn_depthwise" if depthwise else "pulp_nn_conv")
    kernel = KernelComputeSpec(name="k", input_height=8, input_width=8, input_channels=c_in, output_height=8,
                               output_width=8, output_channels=c_out, kernel_height=3, kernel_width=3,
                               stride_height=1, stride_width=1, padding_top=1, padding_bottom=1, padding_left=1,
                               padding_right=1, groups=groups, kernel_kind="standard_conv")
    assert kernel.is_depthwise == depthwise


@pytest.mark.parametrize("neurons, cores, output_bits, counts", [
    (10, 4, 8, [3, 3, 3, 1]),                       # ceil(10 / 4)
    (10, 4, 4, [4, 4, 2, 0]),                       # 4-bit output: chunk += chunk & 1 (resnet/efficientnet case 3)
    (10, 2, 4, [6, 4]),
    (10, 8, 4, [2, 2, 2, 2, 2, 0, 0, 0]),
    (10, 8, 2, [4, 4, 2, 0, 0, 0, 0, 0]),           # 2-bit output: (chunk + 3) & ~3
    (10, 4, 32, [3, 3, 3, 1]),                      # no requantization (LinearNoQuant)
])
def test_linear_partition(neurons, cores, output_bits, counts):
    """kernels/linear.py: the neurons of each core, as pulp_nn_linear_* splits them"""
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.linear import _linear_partition_ranges
    assert [stop - start for start, stop in _linear_partition_ranges(neurons, cores, output_bits)] == counts


@pytest.mark.parametrize("counts, inputs, weights", [
    (dict(output_height=3, output_channels=2), 6, 2),           # input reloaded for every output-channel tile
    (dict(output_height=2, output_channels=2, input_channels=3), 12, 12),     # nif innermost: weights every step
    (dict(output_channels=4), 1, 4),                            # one input tile: loaded once, before the loop
    (dict(output_channels=2, input_channels=3), 6, 6),          # fully connected, reduction tiled
    (dict(output_height=3, output_channels=2, channels_coupled=True), 6, 2),    # depthwise: channels in one loop
])
def test_tile_loop_repetitions(counts, inputs, weights):
    """
    tiling.py: the transfers of a tiled layer as layer_L2_c_conv_template.c.t issues them: its loop nest is nof, h, w,
    nif, and it loads the next input tile at every step when tile_dim_nif * tile_dim_h * tile_dim_w != 1 (also when
    only the output channels change), the weights, k and lambda when the input or output channels change, and the
    whole bias once, before the loop
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.tiling import TileLoopCounts
    loops = TileLoopCounts(**counts)
    assert loops.repetitions_for_role("input") == inputs
    assert loops.repetitions_for_role("weights") == weights
    assert loops.repetitions_for_role("constants") == weights
    assert loops.repetitions_for_role("bias") == 1


def test_lut_conv_has_no_lut_transfer():
    """the LUT of a LUT convolution is filled in L1 by core 0, so its spec has no LUT transfer (only the bias, input,
    weights and output transfers of the MAC convolution); the conv template issues no LUT DMA"""
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.specs.conv import make_single_tile_dory_conv_spec
    template = open(os.path.join(os.path.dirname(MODELS), "dory", "Hardware_targets", "PULP", "PULP_gvsoc",
                                 "Templates", "layer_templates", "layer_L2_c_conv_template.c.t")).read()
    assert "DMA_copy_lut" not in template and "lut_buffer[" in template
    names = {}
    for implementation in ("mac", "lut"):
        node = SimpleNamespace(input_channels=8, output_channels=16, input_dimensions=[4, 4], output_dimensions=[4, 4],
                               kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], input_activation_bits=4,
                               weight_bits=4, output_activation_bits=8, implementation=implementation, bias_memory=64,
                               input_activation_memory=64, weight_memory=576, output_activation_memory=256,
                               tiling_dimensions={"L1": {"lut_memory": 288}})
        spec = make_single_tile_dory_conv_spec(node, "pulp_nn_conv_u4_u8_i4")
        names[implementation] = [t.name for t in spec.dma_transfers]
    assert names["lut"] == names["mac"] == ["bias", "input", "weights", "output"]


def test_linear_partition_rounding_matches_kernels():
    """
    The model rounds a core's chunk to whole output bytes exactly where the kernels do: every XpulpV2 linear kernel
    with a 4-bit output has chunk += chunk & 1, with a 2-bit output (chunk + 3) & ~3, and the others neither.
    """
    sources = {**kernel_sources("LinearQuant"), **kernel_sources("LinearNoQuant")}
    assert len(sources) > 100
    for name, source in sources.items():
        output_bits = int(re.findall(r"_[ui](\d+)", name)[1])          # pulp_nn_linear[_lut]_<in>_<out>_<weights>
        rounding = ("chunk += chunk & 0x1;" in source, "chunk = (chunk + 3) & ~0x3;" in source)
        assert rounding == (output_bits == 4, output_bits == 2), name


@pytest.mark.parametrize("out_h, out_w, cores, pixels", [
    (8, 8, 8, [8] * 8),                             # one row per core
    (2, 2, 8, [1, 1, 1, 1, 0, 0, 0, 0]),            # rows do not divide: pairs of cores split the width (Section 7.3)
    (2, 2, 4, [1, 1, 1, 1]),
    (2, 2, 2, [2, 2]),                              # one row of two pixels each
    (6, 1, 8, [1, 1, 1, 1, 1, 1, 0, 0]),            # one column: no width split
])
def test_conv_partition(out_h, out_w, cores, pixels):
    """kernels/conv.py: the output pixels of each core as pulp_nn_conv_* splits them (extra_chunk, then width halves)"""
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import KernelComputeSpec
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.conv import partition_pulp_nn_spatial
    kernel = KernelComputeSpec(name="k", input_height=out_h, input_width=out_w, input_channels=8,
                               output_height=out_h, output_width=out_w, output_channels=8, kernel_height=3,
                               kernel_width=3, stride_height=1, stride_width=1, padding_top=1, padding_bottom=1,
                               padding_left=1, padding_right=1)
    assert [work.output_pixels for work in partition_pulp_nn_spatial(kernel, cores)] == pixels


@pytest.mark.parametrize("rows, cores, counts", [
    (4, 8, [2, 2, 0, 0, 0, 0, 0, 0]),       # 2 cores busy: tested against NUM_CORES - 1 (Add24 in Section 7.3)
    (4, 4, [1, 1, 1, 1]),
    (4, 2, [2, 2]),
    (3, 8, [2, 1, 0, 0, 0, 0, 0, 0]),
    (30, 8, [4, 4, 4, 4, 4, 4, 4, 2]),
])
def test_pool_add_partition(rows, cores, counts):
    """kernels/pooling.py, also for additions: the rows of each core in pulp_nn_add_* and the two-pass max pool"""
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.pooling import _pool_partition_counts
    assert _pool_partition_counts(rows, cores) == counts


def test_pool_add_partition_matches_kernels():
    """
    The add kernels and the two-pass max pool test the remainder of their rows against NUM_CORES - 1, not against the
    n_cores - 1 active cores as the requantizing max pool (_requant_maxpool) does: _pool_partition_counts mirrors the
    quirk (n_cores - 1 in the add kernels set off a GCC 7.1.1 LTO crash in resnet_case_2 on 8 cores, so it stays).
    """
    adds = kernel_sources("Add")
    two_pass = kernel_sources(os.path.join("Pooling", "MaxPool"), r"pulp_nn_maxpool_[ui]\d\.c$")
    requant = kernel_sources(os.path.join("Pooling", "MaxPool"), r"pulp_nn_maxpool_[ui]\d_[ui]\d\.c$")
    assert len(adds) > 100 and two_pass and requant
    for source in {**adds, **two_pass}.values():
        assert "((dim_im_in_y & (NUM_CORES-1))!=0);" in source
    assert all("((dim_im_out_y & (n_cores -1))!=0);" in source for source in requant.values())


@pytest.mark.parametrize("implementation, bits, group", [("mac", 8, 1), ("mac", 4, 2), ("lut", 4, 2)])
@pytest.mark.parametrize("height, stride, padding", [(2, 1, 1), (2, 2, 1), (4, 1, 0)])
def test_depthwise_work_and_cycles(implementation, bits, group, height, stride, padding):
    """
    kernels/depthwise.py (Supplementary B.2): a core's work in pulp_nn_depthwise_* is its products (k_h k_w per output),
    the elements of its im2col strips, one of (H_in + p_top + p_bottom) x k_w per channel and output column (the kernel
    writes the padding rows as zeros: a 2 x 2 input padded by 1 fills 4 rows), its output columns per channel group (a
    strip-building iteration) and its outputs; its cycles are the work times the unit costs plus the call
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import DepthwiseCoreWork, KernelComputeSpec
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.depthwise import (
        depthwise_cycles, depthwise_work_for_core)
    c = load_characterization("gvsoc").kernels
    size = (height + 2 * padding - 3) // stride + 1                   # square input, 3 x 3 kernel
    kernel = KernelComputeSpec(name="k", input_height=height, input_width=height, input_channels=64, output_height=size,
                               output_width=size, output_channels=64, kernel_height=3, kernel_width=3,
                               stride_height=stride, stride_width=stride, padding_top=padding,
                               padding_bottom=padding, padding_left=padding, padding_right=padding, groups=64,
                               kernel_kind="depthwise", input_bits=bits, weight_bits=bits, output_bits=bits,
                               implementation=implementation, weight_zero_fraction=0.5, input_zero_fraction=0.2)
    groups = 8 // group                                               # 8 channels on this core
    item = DepthwiseCoreWork(core_id=0, start_pair=0, stop_pair=groups, channel_pairs=groups,
                             output_values=8 * size * size, macs=8 * size * size * 9)
    work = depthwise_work_for_core(kernel, item)
    assert work == {"products": 8 * size * size * 9, "strip_elements": 8 * size * (height + 2 * padding) * 3,
                    "columns": groups * size, "outputs": 8 * size * size}
    product = c.lut_lookup + 0.5 * 0.8 * c.lut_nonzero if implementation == "lut" else c.mac("depthwise", bits)
    assert depthwise_cycles(kernel, work, c) == pytest.approx(
        work["products"] * product + work["strip_elements"] * c.depthwise_strip_element
        + groups * size * c.depthwise_column + work["outputs"] * c.depthwise_output + c.depthwise_call)


@pytest.mark.parametrize("pool", ["max", "avg"])
@pytest.mark.parametrize("input_bits", [8, 4])
def test_requant_pooling(input_bits, pool):
    """
    kernels/pooling.py, DORY's RequantPooling (pulp_nn_maxpool_<in>_<out>): a global pool (one output row) runs on
    a single core; its work is the window values it compares (at the cost of 8-bit or sub-byte inputs), the window
    rows of its input bytes (passes of the column loop: 4 rows of 64 bytes at 8 bits, of 32 at 4 bits, two channels
    a byte) and the output values it requantizes, plus the call; the other cores do nothing.
    pulp_nn_avgpool_<in>_<out> has the same row split and loops (a sum for a compare), so it is costed alike
    """
    from dataclasses import replace
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import PoolKernelSpec
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.pooling import estimate_pool_compute
    c = replace(load_characterization("gvsoc").kernels, requant_pool_row=7.0)     # whatever the file holds
    kernel = PoolKernelSpec(name=f"pulp_nn_{pool}pool_u{input_bits}_i8", input_height=4, input_width=4, channels=64,
                            output_height=1, output_width=1, kernel_height=4, kernel_width=4, stride_height=4,
                            stride_width=4, padding_top=0, padding_bottom=0, padding_left=0, padding_right=0,
                            input_bits=input_bits, output_bits=8)
    r = estimate_pool_compute(kernel, ExecutionConfig(num_cores=8), c)
    assert r["model"] == "requant_maxpool_work_times_unit_costs" and r["active_cores"] == 1
    compare = c.requant_pool_compare_8bit if input_bits == 8 else c.requant_pool_compare_subbyte
    rows = 64 * input_bits // 8 * 4
    assert r["core_results"][0]["work"] == {"compares": 64 * 16, "rows": rows, "outputs": 64}
    assert r["cycles"] == int(np.ceil(64 * 16 * compare + rows * c.requant_pool_row + 64 * c.requant_pool_output
                                      + c.requant_pool_call))
    assert all(core["cycles"] == 0 for core in r["core_results"][1:])


def test_requant_pooling_window_rows():
    """
    RequantPooling's window rows and compares count only the window positions inside the input (the kernel's k_y and
    k_x bounds skip the padded ones), per output pixel and input byte (four 2-bit channels a byte); the 3 rows of a
    3 x 3 output go in chunks of 2 (the kernel's integer log2 of its 3 cores is 1): rows 0-1 on core 0, row 2 on core 1
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import PoolKernelSpec
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.pooling import estimate_pool_compute
    kernel = PoolKernelSpec(name="pulp_nn_maxpool_u2_i8", input_height=5, input_width=5, channels=16, output_height=3,
                            output_width=3, kernel_height=3, kernel_width=3, stride_height=2, stride_width=2,
                            padding_top=1, padding_bottom=1, padding_left=1, padding_right=1, input_bits=2,
                            output_bits=8)
    r = estimate_pool_compute(kernel, ExecutionConfig(num_cores=8), load_characterization("gvsoc").kernels)
    valid = (2, 3, 2)                       # the rows (columns) of the windows of output row (column) 0, 1, 2
    assert [core["work"] for core in r["core_results"][:2]] == [
        {"compares": 16 * sum(rows) * sum(valid), "rows": 16 // 4 * sum(rows) * 3, "outputs": len(rows) * 3 * 16}
        for rows in (valid[:2], valid[2:])]
    assert r["active_cores"] == 2 and all(core["cycles"] == 0 for core in r["core_results"][2:])


def test_requant_pooling_kernel_loops():
    """the loops kernels/pooling.py counts, in every pulp_nn_maxpool_<in>_<out> and pulp_nn_avgpool_<in>_<out>: per
    output pixel, the input bytes (channels >> log2(8 / bits)), then the window's valid rows, then their columns"""
    sources = {**kernel_sources(os.path.join("Pooling", "MaxPool"), r"pulp_nn_maxpool_[ui]\d_[ui]\d\.c$"),
               **kernel_sources(os.path.join("Pooling", "AvgPool"), r"pulp_nn_avgpool_[ui]\d_[ui]\d\.c$")}
    assert len(sources) == 72
    for name, source in sources.items():
        shift = {8: 0, 4: 1, 2: 2}[int(re.search(r"pool_[ui](\d)_", name).group(1))]
        assert f"int ch_im_in_r = ch_im_in >> {shift};" in source, name
        assert re.search(r"for \(i_y = start; i_y < stop; i_y\+\+\)\s*\{\s*for \(i_x = 0; i_x < dim_im_out_x; i_x\+\+\)"
                         r".*for \(int ch_cnt = 0; ch_cnt < ch_im_in_r; ch_cnt\+\+\)"
                         r"[^}]*for \(k_y = k_y_start; k_y < k_y_end; k_y\+\+\)"
                         r"\s*\{\s*for \(k_x = k_x_start; k_x < k_x_end; k_x\+\+\)", source, re.S), name


def test_kernel_models_requant_pool_coverage():
    """
    the benchmark's RequantPooling layers pin down the five costs of their model: their work counts (compares at 8
    and at sub-byte bits, window rows, outputs, the call) have full rank, with windows of 2, 4 and 8 rows on 8-bit
    values, 32 channels to the 768 of the evaluation networks' widest pool at both precisions, and two layers with
    the 4-row window of sub-byte values of ResNet's pool (a single one would be the only data on it)
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import PoolKernelSpec
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.pooling import estimate_pool_compute
    kernel_models = _characterize_module("kernel_models")
    c = load_characterization("gvsoc").kernels
    work, pools = [], []
    for name, (channels, h, w), layers in kernel_models.NETWORKS:
        bits = 8
        for layer in layers:
            if layer[0] == "conv":
                channels, bits, h, w = layer[1], layer[6], (h + layer[3] - 1) // layer[3], (w + layer[3] - 1) // layer[3]
            elif layer[0] == "residual":
                channels, bits = layer[1], layer[3]
            elif layer[0] == "pool":
                h, w = h // layer[2], w // layer[2]
            elif layer[0] == "rpool":
                kernel = PoolKernelSpec(name=f"pulp_nn_maxpool_u{bits}_i8", input_height=h, input_width=w,
                                        channels=channels, output_height=1, output_width=1, kernel_height=h,
                                        kernel_width=w, stride_height=h, stride_width=w, padding_top=0,
                                        padding_bottom=0, padding_left=0, padding_right=0, input_bits=bits,
                                        output_bits=8)
                counts = estimate_pool_compute(kernel, ExecutionConfig(num_cores=8), c)["core_results"][0]["work"]
                work.append([counts["compares"] * (bits == 8), counts["compares"] * (bits < 8), counts["rows"],
                             counts["outputs"], 1])
                pools.append((channels, h, bits))
                h = w = 1
    work = np.asarray(work, dtype=float)
    assert np.linalg.matrix_rank(work / work.max(axis=0)) == 5, pools
    assert {k for _, k, bits in pools if bits == 8} >= {2, 4, 8}
    assert {768} <= {channels for channels, _, bits in pools if bits == 8} & {channels for channels, _, bits in pools
                                                                                if bits < 8}
    assert min(channels for channels, _, _ in pools) <= 32
    assert sum(k == 4 and bits < 8 for _, k, bits in pools) >= 2


def test_kernel_fit_frozen_reference(monkeypatch):
    """
    kernel_fit.fit starts from and pulls toward the reference costs, not the characterization's: the same measurements
    refitted from a file with other costs give the same costs; a cost no layer exercises keeps its reference value; a
    cost missing from the reference (no ridge) is fitted from its default; the fixed constants are the file's; the
    2-bit leftover product follows the 4-bit ratio. On a linear stand-in for the estimator (layer cycles = work x
    costs)
    """
    from dataclasses import fields, replace
    import dory.Frontend_frameworks.QONNX.transformations.aladin_latency_model as alm
    kernel_fit = _characterize_module("kernel_fit")
    base = load_characterization("gvsoc")
    prior = kernel_fit.reference("gvsoc")
    names = [f.name for f in fields(alm.KernelCostModel) if f.name not in kernel_fit.FIXED]
    assert "requant_pool_row" not in prior and set(prior) == set(names) - {"requant_pool_row"}
    rng = np.random.default_rng(0)
    work = (rng.uniform(0, 1, size=(3 * len(names), len(names)))   # every exercised cost weighs in the layer cycles
            * np.asarray([(k not in ("linear_output", *kernel_fit.DERIVED)) / max(prior.get(k, 6.0), 0.25)
                          for k in names]))
    truth = {k: prior.get(k, 6.0) * rng.uniform(0.9, 1.1) for k in names}
    measured = work @ np.asarray([truth[k] for k in names])
    nodes = [SimpleNamespace(name=f"layer{i}") for i in range(len(measured))]
    runs = [(nodes, None, 8, {node.name: m for node, m in zip(nodes, measured)}, "net")]
    monkeypatch.setattr(kernel_fit, "_estimate", lambda runs, characterization, costs:
                        work @ np.asarray([costs[k] for k in names]))
    drifted = replace(base, kernels=replace(base.kernels, **{k: 3 * getattr(base.kernels, k) + 1 for k in names}))
    fitted, _, _, after = kernel_fit.fit(runs, base, prior)
    assert kernel_fit.fit(runs, drifted, prior)[0] == fitted
    assert fitted["linear_output"] == prior["linear_output"]
    assert all(fitted[k] == getattr(base.kernels, k) for k in kernel_fit.FIXED)
    assert fitted["conv_single_mac_w2"] == round(fitted["conv_mac_w2"] * fitted["conv_single_mac_w4"]
                                                 / fitted["conv_mac_w4"], 3)
    assert fitted["requant_pool_row"] == pytest.approx(truth["requant_pool_row"], rel=0.02)
    assert np.abs(after / measured - 1).max() < 0.02


def test_requant_pooling_family():
    """calibration_family: RequantPooling (another kernel) is calibrated apart from max pooling"""
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.calibration import calibration_family
    node = SimpleNamespace(name="RequantPooling6", op_type="Pooling", implementation="default")
    assert calibration_family(node, {"automatic_metadata": {"kernel_name": "pulp_nn_maxpool_u4_i8"}}) == "requant_pooling"
    assert calibration_family(node, {"automatic_metadata": {"kernel_name": "pulp_nn_maxpool_u4"}}) == "pooling"
    assert calibration_family(node, {"automatic_metadata": {"kernel_name": "pulp_nn_avgpool_u8_u8"}}) == "requant_pooling"


def test_characterize_constants():
    """
    scripts/characterize.py's constants(): the costs are the measured cycles minus the timer's; once per layer
    (dispatch, DMA id allocation) from the cold first repetition, per tile (kernel call, issue, wait) from the warm
    median of the others; a link's setup is the fit's intercept minus the timer, the issue and the wait; the blocking
    L3 links have no issue or wait
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("characterize", os.path.join(os.path.dirname(MODELS), "scripts",
                                                                               "characterize.py"))
    characterize = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(characterize)
    timer = {"cold": 20, "warm": 10}
    lines = [f"BENCH,L2->L1,{size},{size // 8 + 70}" for size in (16, 1024, 16384) for _ in range(4)]
    lines += [f"BENCH,L3->L2,{size},{size + 830}" for size in (16, 1024, 16384) for _ in range(4)]
    measured = {"timer": (20, 10, 10, 10), "layer_dispatch": (420, 200, 200, 200), "fork": (60, 50, 50, 50),
                "fork_barriers": (380, 370, 370, 370), "dma_allocate": (40, 25, 25, 25), "dma_free": (45, 30, 30, 30),
                "kernel_call": (90, 45, 40, 50), "issue L2->L1": (130, 46, 46, 46), "wait L2->L1": (40, 25, 25, 25)}
    lines += [f"CONTROL,{name},{cycles}" for name, values in measured.items() for cycles in values]
    _, _, links, control, _ = characterize.constants("\n".join(lines))
    assert control == {"layer_fixed_overhead_cycles": 400, "kernel_launch_cycles": 35, "team_barrier_cycles": 20,
                       "dma_allocate_cycles": 20, "dma_free_cycles": 25}
    assert links["L2->L1"] == {"bandwidth_bytes_per_cycle": 8.0, "setup_cycles": 70 - timer["warm"] - 36 - 15,
                               "issue_cycles": 36, "wait_cycles": 15}
    assert links["L3->L2"] == {"bandwidth_bytes_per_cycle": 1.0, "setup_cycles": 830 - timer["warm"],
                               "issue_cycles": 0, "wait_cycles": 0}


def test_every_kernel_costs_its_work(tmp_path, monkeypatch):
    """
    Supplementary B.2: every kernel model gives each core its work times the unit costs of its family plus the call,
    and the layer the cycles of its slowest core (of each pass, for the two-pass max pool): the conv, depthwise and
    LUT kernels, the fully connected layer, max pooling and the addition, checked on the estimator's own calls over
    benchmark networks (without generated code, a requantizing pooling is estimated as a max pooling, so
    test_requant_pooling covers it)
    """
    from test_models import BOARD, CONFIG, frontend
    import dory.Frontend_frameworks.QONNX.transformations.aladin_latency.engine as engine
    import dory.Frontend_frameworks.QONNX.transformations.aladin_latency_model as alm
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.add import add_cycles
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.conv import conv_cycles
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.depthwise import depthwise_cycles
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.linear import linear_cycles
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.kernels.pooling import pool_pass_cycles
    c = load_characterization("gvsoc").kernels
    results = []
    original = engine._estimate_kernel

    def recording(kernel, **kwargs):
        result = original(kernel, **kwargs)
        results.append((kernel, result))
        return result

    monkeypatch.setattr(engine, "_estimate_kernel", recording)
    kernel_models = _characterize_module("kernel_models")
    with open(os.path.join(os.path.dirname(MODELS), "dory", "Hardware_targets", "PULP", "PULP_L2",
                           "HW_description.json")) as f:
        spec = json.load(f)
    for name, shape, layers in kernel_models.NETWORKS:
        if name not in ("kb_lut", "kb_extra", "kb_residual", "kb_im2col_mixed", "kb_rpool_8bit"):
            continue
        path = str(tmp_path / f"{name}.onnx")
        kernel_models.build(name, shape, layers, path)
        graph = frontend(path, dict(CONFIG)).full_graph_parsing()
        hw = import_module("dory.Hardware_targets.PULP.PULP_L2.HW_Parser").onnx_manager(
            deepcopy(graph), config_file=dict(CONFIG), **BOARD).full_graph_parsing()
        alm.LatencyEstimator.from_characterization(spec, "gvsoc", num_cores=8).process(hw)
    costs = {"conv_work_times_unit_costs": conv_cycles, "depthwise_work_times_unit_costs": depthwise_cycles,
             "linear_work_times_unit_costs": linear_cycles}
    seen = set()
    for kernel, result in results:
        model = result.get("model")
        if model in costs:
            seen.add((model, "lut" if getattr(kernel, "implementation", "") == "lut" else "mac"))
            for core in result["core_results"]:
                if core["active"]:
                    assert core["cycles"] == int(np.ceil(costs[model](kernel, core["work"], c)))
            assert result["cycles"] == max(core["cycles"] for core in result["core_results"])
        elif model == "two_pass_maxpool_work_times_unit_costs":
            seen.add((model, "mac"))
            for key in ("horizontal_results", "vertical_results"):
                for core in result[key]:
                    if core["rows"]:
                        assert core["cycles"] == int(np.ceil(pool_pass_cycles(kernel, core["elements"],
                                                                              core["windows"], c)))
            assert result["cycles"] == (max(core["cycles"] for core in result["horizontal_results"])
                                        + max(core["cycles"] for core in result["vertical_results"]))
        elif model == "add_work_times_unit_costs":
            seen.add((model, "mac"))
            for core in result["core_results"]:
                if core["active"]:
                    assert core["cycles"] == int(np.ceil(add_cycles(kernel, core["values"], c)))
    assert {("conv_work_times_unit_costs", "mac"), ("conv_work_times_unit_costs", "lut"),
            ("depthwise_work_times_unit_costs", "mac"), ("depthwise_work_times_unit_costs", "lut"),
            ("linear_work_times_unit_costs", "mac"), ("two_pass_maxpool_work_times_unit_costs", "mac"),
            ("add_work_times_unit_costs", "mac")} <= seen, seen
