"""
The pulp-nn-mixed kernels that mixed-sw compiles (XpulpV2/32bit), called directly on GVSoC and on PULP on the ZCU102
on shapes the networks may not reach: every buffer lives in L1 followed by guard bytes, the outputs must match Python's
integer computation byte for byte, and no guard byte may change (a kernel writing past its buffer). Run in the Docker
image (the board variants only with --board, alone, the FPGA programmed and PULP in its boot ROM):

    pytest tests/test_kernels.py
    pytest tests/test_kernels.py --board -m board
"""
import os
import re
import subprocess
from collections import namedtuple

import numpy as np
import pytest
from mako.template import Template

from dory.Hardware_targets.PULP.Common.Tiler.tiler_common import depthwise_im2col_bytes
from dory.Utils.gvsoc import run_board, run_gvsoc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNELS = os.path.join(ROOT, "dory", "Hardware_targets", "PULP", "Backend_Kernels", "pulp-nn-mixed", "XpulpV2", "32bit")

# a buffer of the test, in L1: its initial bytes and, for an output, the bytes the kernel must leave in it
Buffer = namedtuple("Buffer", "name data expected", defaults=(None,))
# every test runs on GVSoC and, with --board, on PULP on the ZCU102
TARGETS = [pytest.param("gvsoc", marks=pytest.mark.gvsoc), pytest.param("board", marks=pytest.mark.board)]

MAIN = r"""
#include "pmsis.h"
#include "pulp_nn_kernels.h"

#define GUARD 16
#define GUARD_BYTE 0xA5
% for b in buffers:
static const uint8_t ${b.name}_init[${len(b.data)}] = {${", ".join(map(str, b.data))}};
% if b.expected is not None:
static const uint8_t ${b.name}_expected[${len(b.data)}] = {${", ".join(map(str, b.expected))}};
% endif
static uint8_t *${b.name};
% endfor
static int errors;

#if __PLATFORM__ == ARCHI_PLATFORM_FPGA
// ZCU102: back to the UART boot ROM after the run, as DORY's main.c does (Common/Templates/main.c.t)
static void return_to_bootrom(void)
{
  while (*(volatile uint32_t *)0x1A102098 & (3 << 4))        // uDMA UART TX channel enabled or pending
    ;
  for (int idle = 0; idle < 32;)
    idle = (*(volatile uint32_t *)0x1A1020A0 & 1) ? 0 : idle + 1;
  __asm__ volatile("csrci mstatus, 8\n\tfence\n\tjr %0" : : "r"(0x1A000080) : "memory");
  __builtin_unreachable();
}
#endif

static void kernel(void *arg)
{
  ${call};
}

// on the cluster controller: the buffers, then the kernel on every core, then the checks
static void test(void *arg)
{
% for b in buffers:
  ${b.name} = pmsis_l1_malloc(${(len(b.data) + 3) // 4 * 4} + GUARD);
  for (int i = 0; i < ${len(b.data)}; i++)
    ${b.name}[i] = ${b.name}_init[i];
  for (int i = ${len(b.data)}; i < ${(len(b.data) + 3) // 4 * 4} + GUARD; i++)
    ${b.name}[i] = GUARD_BYTE;
% endfor
  pi_cl_team_fork(NUM_CORES, kernel, 0);
% for b in buffers:
% if b.expected is not None:
  for (int i = 0; i < ${len(b.data)}; i++)
    if (${b.name}[i] != ${b.name}_expected[i])
    {
      printf("MISMATCH,${b.name},%d,%d,%d\n", i, ${b.name}[i], ${b.name}_expected[i]);
      errors++;
    }
% endif
  for (int i = ${len(b.data)}; i < ${(len(b.data) + 3) // 4 * 4} + GUARD; i++)
    if (${b.name}[i] != GUARD_BYTE)
    {
      printf("GUARD,${b.name},%d\n", i - ${len(b.data)});
      errors++;
    }
% endfor
}

static void application(void *arg)
{
  struct pi_device cluster_dev = {0};
  struct pi_cluster_conf conf;
  struct pi_cluster_task task = {0};
  pi_cluster_conf_init(&conf);
  conf.id = 0;
  pi_open_from_conf(&cluster_dev, &conf);
#if __PLATFORM__ == ARCHI_PLATFORM_FPGA
  {                     // ZCU102: reset the cluster before opening it, as DORY's network.c does
    volatile uint32_t *cluster_ctrl = (volatile uint32_t *)(ARCHI_APB_SOC_CTRL_ADDR + 0x70);
    uint32_t ctrl = *cluster_ctrl;
    *cluster_ctrl = ctrl & ~(1u << 3);
    for (volatile int i = 0; i < 32; i++)
      ;
    *cluster_ctrl = ctrl | (1u << 3);
    for (volatile int i = 0; i < 32; i++)
      ;
  }
#endif
  if (pi_cluster_open(&cluster_dev))
  {
    printf("ERROR: cluster\n");
    pmsis_exit(-1);
  }
  pi_cluster_task(&task, test, 0);
  task.nb_cores = NUM_CORES;
  pi_cluster_send_task_to_cl(&cluster_dev, &task);
  pi_cluster_close(&cluster_dev);
  printf("KERNEL_TEST,%d\n", errors);
  printf("DORY: end of run\n");          // the board run stops reading the UART here
#if __PLATFORM__ == ARCHI_PLATFORM_FPGA
  return_to_bootrom();
#endif
}

int main()
{
  pmsis_kickoff((void *)application);
  return 0;
}
"""


def write_makefile(app, num_cores):
    """DORY's app Makefile (L2 only, pulp-sdk) and an empty vars.mk in app"""
    with open(os.path.join(app, "Makefile"), "w") as f:
        f.write(Template(filename=os.path.join(ROOT, "dory", "Hardware_targets", "PULP", "Common", "Templates",
                                               "Makefile.t")).render(
            num_cores=num_cores, sdk="pulp-sdk", do_flash=False, blocking_dma=False, single_core_dma=False, prefix="",
            aladin_root=ROOT))
    open(os.path.join(app, "vars.mk"), "w").close()


def run_kernel(directory, sources, buffers, call, target, num_cores=8):
    """builds an app that runs `call` (a C statement on the buffers) on num_cores cores on the target (gvsoc or
    board); fails on a wrong output byte or a changed guard byte, listing them"""
    app = os.path.join(str(directory), "app")
    for d in ("src", "inc"):
        os.makedirs(os.path.join(app, d), exist_ok=True)
    for source in sources:
        with open(os.path.join(KERNELS, "src", source)) as f, \
                open(os.path.join(app, "src", os.path.basename(source)), "w") as g:
            g.write(f.read())
    for header in ("pulp_nn_kernels.h", "pulp_nn_utils.h"):
        with open(os.path.join(KERNELS, "include", header)) as f, open(os.path.join(app, "inc", header), "w") as g:
            g.write(f.read())
    with open(os.path.join(app, "src", "main.c"), "w") as f:
        f.write(Template(MAIN).render(buffers=buffers, call=call))
    write_makefile(app, num_cores)
    stdout = (run_gvsoc if target == "gvsoc" else run_board)(app, num_cores)
    errors = re.search(r"^KERNEL_TEST,(\d+)", stdout, re.M)
    assert errors, f"the test app did not finish:\n{stdout[-2000:]}"
    report = [line for line in stdout.splitlines() if line.startswith(("MISMATCH", "GUARD"))]
    assert int(errors.group(1)) == 0, "\n".join(report[:40])


@pytest.mark.gvsoc
def test_makefile_libc_without_lto(tmp_path):
    """
    DORY's app Makefile compiles pulp-sdk's libc (printf & co.) without -flto: GCC 7.1.1 crashes compiling
    pos_libc_prf at link time in some apps (mobilenet_v1_case 1, platform 2). Every other source, DORY's code and
    the kernels included, keeps -flto, and so does the link.
    """
    app = str(tmp_path)
    os.makedirs(os.path.join(app, "src"))
    open(os.path.join(app, "src", "main.c"), "w").close()
    write_makefile(app, 8)
    lines = subprocess.run(["make", "-n", "-C", app, "all", "platform=gvsoc"], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    compiles = {re.search(r" -c (\S+)", line).group(1): line.split() for line in lines if " -c " in line}
    libc = [source for source in compiles if "/lib/libc/minimal/" in source]
    others = [source for source in compiles if source not in libc]
    assert any(source.endswith("/prf.c") for source in libc), sorted(compiles)
    assert [source for source in libc if "-flto" in compiles[source]] == []
    assert "src/main.c" in others
    assert [source for source in others if "-flto" not in compiles[source]] == []
    link = [line.split() for line in lines if " -c " not in line and re.search(r"gcc\b.* -o \S+/main/main\s", line)]
    assert len(link) == 1 and "-flto" in link[0]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("neurons", [10, 11, 20])
@pytest.mark.parametrize("output", ["i32", "u8"])
def test_linear_last_core_leftover(output, neurons, tmp_path, target):
    """
    pulp_nn_linear_* computes the neurons of a core in pairs, plus a leftover one when the core's count is odd: the
    count of the core, not the nominal chunk (on 8 cores, 11 neurons: chunk 2, the last core owns 1 and also wrote
    neuron 11, past the output; 20 neurons: chunk 3, the last core owns 2 and also wrote neuron 20).
    """
    rng = np.random.default_rng(neurons)
    dim = 16
    x = rng.integers(0, 256, dim, dtype=np.uint8)
    w = rng.integers(-128, 128, (neurons, dim), dtype=np.int8)
    b = rng.integers(-1000, 1000, neurons, dtype=np.int32)
    acc = b.astype(np.int64) + w.astype(np.int64) @ x.astype(np.int64)
    if output == "i32":
        y = acc.astype(np.int32)
        source, call = "LinearNoQuant/pulp_nn_linear_u8_i32_i8.c", \
            f"pulp_nn_linear_u8_i32_i8(x, (int8_t *) b, (int8_t *) y, (int8_t *) w, {dim}, {neurons})"
    else:       # no batch norm, no ReLU: clip8(sum >> out_shift)
        y = np.clip(acc >> 8, 0, 255).astype(np.uint8)
        source, call = "LinearQuant/pulp_nn_linear_u8_u8_i8.c", \
            f"pulp_nn_linear_u8_u8_i8(x, (int8_t *) b, y, (int8_t *) w, NULL, NULL, 1, 8, {dim}, {neurons}, 0, 0)"
    buffers = [Buffer("x", x.tobytes()), Buffer("w", w.tobytes()), Buffer("b", b.tobytes()),
               Buffer("y", bytes(y.nbytes), y.tobytes())]
    run_kernel(tmp_path, [source], buffers, call, target)


def pack(values, bits):
    """sub-byte values packed as the kernels read them: 8 / bits per byte, the first in the lowest bits"""
    v = (np.asarray(values, dtype=np.int64).ravel() & ((1 << bits) - 1)).reshape(-1, 8 // bits)
    return (v << (np.arange(8 // bits) * bits)).sum(axis=1).astype(np.uint8).tobytes()


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("neurons", [8, 16], ids=["one-per-core", "pairs"])
@pytest.mark.parametrize("x_bits, w_bits, dim", [(8, 4, 12), (8, 2, 24), (4, 8, 12)])
def test_linear_sub_byte_remainder(x_bits, w_bits, dim, neurons, tmp_path, target):
    """
    After its SIMD blocks (8 values with a 4-bit operand, 16 with a 2-bit one), pulp_nn_linear_* adds the remaining
    values 2 or 4 per pass: dim % 8 values are dim % 8 / 2 passes, not dim % 8 (12 inputs with 4-bit weights summed
    inputs 8..15, past the input and into the next neuron's weights). On 8 cores: one neuron per core (the leftover
    loop) and pairs (the main loop).
    """
    rng = np.random.default_rng(dim * neurons + w_bits)
    x = rng.integers(0, 1 << x_bits, dim)
    w = rng.integers(-(1 << (w_bits - 1)), 1 << (w_bits - 1), (neurons, dim))
    b = rng.integers(-1000, 1000, neurons, dtype=np.int32)
    y = (b + w @ x).astype(np.int32)
    name = f"pulp_nn_linear_u{x_bits}_i32_i{w_bits}"
    buffers = [Buffer("x", pack(x, x_bits) if x_bits < 8 else x.astype(np.uint8).tobytes()),
               Buffer("w", pack(w, w_bits) if w_bits < 8 else w.astype(np.int8).tobytes()),
               Buffer("b", b.tobytes()), Buffer("y", bytes(y.nbytes), y.tobytes())]
    run_kernel(tmp_path, [f"LinearNoQuant/{name}.c"], buffers,
               f"{name}(x, (int8_t *) b, (int8_t *) y, (int8_t *) w, {dim}, {neurons})", target)


@pytest.mark.parametrize("target", TARGETS)
def test_linear_2bit_output_weights(tmp_path, target):
    """
    pulp_nn_linear_u2_u2_i4 computes four neurons at a time, one 2-bit output byte, on blocks of 16 2-bit inputs, and
    unpacks each neuron's 4-bit weights of a block in two halves: the second half of neurons 3 and 4 came from neurons
    1 and 2 (pB, pB2 instead of pB3, pB4). With 8-bit inputs the blocks are of 8 values, unpacked right.
    """
    x_bits = 2
    rng = np.random.default_rng(x_bits)
    dim, neurons = 32, 32                   # two blocks of 16 values; 4 neurons per core on 8 cores
    x = rng.integers(0, 1 << x_bits, dim)
    w = rng.integers(-8, 8, (neurons, dim))
    b = rng.integers(-100, 100, neurons, dtype=np.int32)
    acc = b + w @ x
    shift = max(0, int(np.log2(np.std(acc))) - 1)      # outputs spread over 0..3, not all clipped
    y = np.clip(acc >> shift, 0, 3)         # no batch norm, no ReLU: clip2(sum >> out_shift)
    name = f"pulp_nn_linear_u{x_bits}_u2_i4"
    buffers = [Buffer("x", pack(x, x_bits) if x_bits < 8 else x.astype(np.uint8).tobytes()),
               Buffer("w", pack(w, 4)), Buffer("b", b.tobytes()), Buffer("y", bytes(neurons // 4), pack(y, 2))]
    run_kernel(tmp_path, [f"LinearQuant/{name}.c"], buffers,
               f"{name}(x, (int8_t *) b, y, (int8_t *) w, NULL, NULL, 1, {shift}, {dim}, {neurons}, 0, 0)", target)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("rows", [3, 4, 5, 7, 16])
def test_add_rows_on_fewer_cores(rows, tmp_path, target):
    """
    pulp_nn_add_* splits the rows over the n_cores = min(cores, rows) active cores, the remainder tested against
    NUM_CORES - 1 (4 rows on 8 cores go to 2 cores, the quirk the latency model mirrors): every row is added, once.
    HWC, 8 channels x 3 columns a row (a multiple of the 4 values the kernel adds at a time), no requantization.
    """
    rng = np.random.default_rng(rows)
    shape = (rows, 3, 8)
    x1, x2 = rng.integers(0, 256, shape), rng.integers(0, 256, shape)
    y = np.clip(x1 + x2, 0, 255)            # in_rq = (x * 1 + 0) >> 0, out = clip8(clip8(in1) + clip8(in2))
    buffers = [Buffer("x1", x1.astype(np.uint8).tobytes()), Buffer("x2", x2.astype(np.uint8).tobytes()),
               Buffer("y", bytes(y.size), y.astype(np.uint8).tobytes())]
    run_kernel(tmp_path, ["Add/pulp_nn_add_u8_u8_u8.c"], buffers,
               f"pulp_nn_add_u8_u8_u8(x1, x2, y, 1, 0, 0, 1, 0, 0, 1, 0, 0, 3, {rows}, 8, 0)", target)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("ky, kx, pad", [(1, 3, 0), (3, 1, 0), (1, 1, 0), (3, 3, 0), (3, 3, 1), (2, 2, 1)])
def test_depthwise_kernels(ky, kx, pad, tmp_path, target):
    """
    pulp_nn_depthwise_u8_u8_i8 on 8 channels, one per core (CHW input, HWC output), in the im2col DORY reserves:
    - fewer than 4 taps: the products are summed 4 at a time, then the kernel_size % 4 others, and the 4 at a time ran
      once anyway (a do-while): a 1x3 kernel summed 7 products, from the next channel's weights and im2col row;
    - 1 wide: a core's im2col region ended kernel_w bytes after its last row, but the 4-byte stores that fill a row
      run 3 bytes past it: the cores wrote into each other's regions (right on 1 core, wrong on 8);
    - padded (3x3, 2x2): the first column's stores also run the left padding past the row.
    """
    rng = np.random.default_rng(ky * 4 + kx + 16 * pad)
    c, h, w_in = 8, 4, 6
    h_out, w_out = h + 2 * pad - ky + 1, w_in + 2 * pad - kx + 1
    x = rng.integers(0, 256, (c, h, w_in))
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    w = rng.integers(-128, 128, (c, ky, kx))
    b = rng.integers(-1000, 1000, c, dtype=np.int32)
    acc = np.array([[[b[ch] + (xp[ch, oy:oy + ky, ox:ox + kx] * w[ch]).sum() for ch in range(c)]
                     for ox in range(w_out)] for oy in range(h_out)])
    shift = max(0, int(np.log2(np.std(acc))) - 6)
    y = np.clip(acc >> shift, 0, 255).astype(np.uint8)          # clip8(sum >> out_shift), HWC
    buffers = [Buffer("x", x.astype(np.uint8).tobytes()), Buffer("w", w.astype(np.int8).tobytes()),
               Buffer("b", b.tobytes()), Buffer("im2col", bytes(depthwise_im2col_bytes(8, kx, h, pad, pad, pad, 1))),
               Buffer("wt", bytes(8 * ky * kx)), Buffer("y", bytes(y.nbytes), y.tobytes())]
    run_kernel(tmp_path, ["Depthwise/pulp_nn_depthwise_u8_u8_i8.c"], buffers,
               f"pulp_nn_depthwise_u8_u8_i8(x, im2col, (int8_t *) b, y, (int8_t *) w, (int8_t *) wt, NULL, NULL, "
               f"1, {shift}, {w_in}, {h}, {c}, {w_out}, {h_out}, {c}, {kx}, {ky}, {pad}, {pad}, {pad}, {pad}, 1, 1, 0, 0)",
               target)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("pads", [(1, 0, 1, 0), (0, 1, 0, 1), (1, 1, 1, 1)], ids=["first-tile", "last-tile", "whole"])
def test_avgpool_padding(pads, tmp_path, target):
    """
    pulp_nn_avgpool_*: DORY pads a row tile only on the sides it has (top on the first tile, bottom on the last), so
    the kernel's window of output (y, x) starts at y * stride - padding_t (x * stride - padding_l) and ends kernel_h
    (kernel_w) later: it started at padding_b and ended at padding_r, wrong whenever the two differ. 3x3, stride 1,
    8 channels (HWC), no requantization: out = sum of the window's valid values / 9 (the padding counts as zeros).
    """
    top, bottom, left, right = pads
    rng = np.random.default_rng(sum(p << i for i, p in enumerate(pads)))
    c, h, w, k = 8, 5, 5, 3
    h_out, w_out = h + top + bottom - k + 1, w + left + right - k + 1
    x = rng.integers(0, 256, (h, w, c))
    xp = np.pad(x, ((top, bottom), (left, right), (0, 0)))
    y = np.array([[xp[oy:oy + k, ox:ox + k].sum(axis=(0, 1)) // (k * k) for ox in range(w_out)]
                  for oy in range(h_out)])
    buffers = [Buffer("x", x.astype(np.uint8).tobytes()), Buffer("y", bytes(y.size), y.astype(np.uint8).tobytes())]
    run_kernel(tmp_path, ["Pooling/AvgPool/pulp_nn_avgpool_u8_u8.c"], buffers,
               f"pulp_nn_avgpool_u8_u8(x, y, 1, 0, 0, {w}, {h}, {c}, {w_out}, {h_out}, {k}, {k}, "
               f"{top}, {bottom}, {left}, {right}, 1, 1, 0)", target)
