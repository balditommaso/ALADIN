"""
Characterize the transfer links of a platform instance for ALADIN's latency model: runs scripts/characterize/bench.c
(one request of D bytes per link, D from 16 B to 16 KB) and fits, per link, cycles = D / B + C (Supplementary
Eq. B.3): B the effective bandwidth, C the cost of a request. Run it in the Docker image, from the host:

    ./aladin-docker.sh python scripts/characterize.py --target gvsoc          # L2 <-> L1 and L3 <-> L2 (HyperRAM)
    ./aladin-docker.sh python scripts/characterize.py --target board          # L2 <-> L1 (the ZCU102 has no L3)
    ./aladin-docker.sh python scripts/characterize.py --target gvsoc --kernels  # the kernel constants (kernel_fit.py)

Writes output/characterize/<target>.csv (every measurement) and prints each link's fit; --write also stores the fits
in the characterization file (aladin_latency/characterization/<name>.json, --characterization), links not measured
left as they are, and the measured control costs. In the model a request costs ceil(D / B) + setup + issue + wait; the
benchmark measures their sum from the issuing core, and also times the issue (dory_dma_memcpy_async) and a wait
(dory_dma_barrier) alone, so a link's setup is the fitted C minus its issue and wait cycles (constants()).
Control costs paid once per layer, from the first (cold) repetition: in an inference each layer runs its dispatch and
code once, after the other layers filled the instruction cache (GVSoC 2026-11-14: a dispatch 410 cycles cold, 179
warm): layer_fixed_overhead_cycles a layer's dispatch (L1 buffer, fork, free), team_barrier_cycles (fork with 16
barriers - empty fork) / 16, dma_allocate_cycles and dma_free_cycles. Paid per tile, from the other (warm)
repetitions: kernel_launch_cycles (a call with the arguments of pulp_nn_conv_*), and the issue and wait of a request.
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np
from mako.template import Template

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.characterization import DIRECTORY
from dory.Utils.gvsoc import run_board, run_gvsoc

UTILS = os.path.join(ROOT, "dory", "Hardware_targets", "PULP", "Common", "Utils")


def build(app, with_l3):
    """the benchmark as a DORY app: its Makefile rendered from DORY's template, DORY's DMA (and L3) sources"""
    shutil.rmtree(app, ignore_errors=True)
    for d in ("src", "inc", "hex"):
        os.makedirs(os.path.join(app, d))
    shutil.copy(os.path.join(ROOT, "scripts", "characterize", "bench.c"), os.path.join(app, "src"))
    sources = ["dory_dma.c"] + (["mem.c"] if with_l3 else [])
    for f in sources:
        shutil.copy(os.path.join(UTILS, f), os.path.join(app, "src"))
    for f in ("dory_dma.h", "mchan.h", "dory_debug.h", "mem.h"):
        shutil.copy(os.path.join(UTILS, f), os.path.join(app, "inc"))
    makefile = Template(filename=os.path.join(ROOT, "dory", "Hardware_targets", "PULP", "Common", "Templates",
                                              "Makefile.t")).render(
        num_cores=8, sdk="pulp-sdk", do_flash=with_l3, blocking_dma=False, single_core_dma=False, prefix="",
        aladin_root=ROOT)
    if with_l3:         # before the SDK rules, which read APP_CFLAGS when included
        makefile = makefile.replace("include vars.mk", "APP_CFLAGS += -DBENCH_L3\ninclude vars.mk")
    with open(os.path.join(app, "Makefile"), "w") as f:
        f.write(makefile)
    with open(os.path.join(app, "vars.mk"), "w") as f:      # mem_init mounts a file system: one file in it
        f.write("FLASH_FILES += hex/dummy.hex\nREADFS_FILES := $(FLASH_FILES)\n" if with_l3 else "")
    with open(os.path.join(app, "hex", "dummy.hex"), "wb") as f:
        f.write(bytes(64))


def fit(rows):
    """per link: least squares of the median cycles of each size, cycles = D / B + C -> (B, C, worst residual)"""
    out = {}
    for link in dict.fromkeys(r[0] for r in rows):
        sizes = sorted({r[1] for r in rows if r[0] == link})
        median = [float(np.median([r[2] for r in rows if r[0] == link and r[1] == s])) for s in sizes]
        slope, intercept = np.polyfit(sizes, median, 1)
        residual = max(abs(m - (slope * s + intercept)) for s, m in zip(sizes, median))
        out[link] = (1.0 / slope, intercept, residual)
    return out


def constants(stdout, barriers=16):
    """
    the platform constants from the benchmark's output: (rows, fits, links, control, measured). Every cost is its
    cycles minus those of an empty measurement ("timer"). The costs a layer pays once (dispatch, DMA id allocation
    and release, barriers) from the first, cold repetition; those it pays per tile (kernel call, a request's issue
    and wait) from the median of the others, warm. A link's setup is its request cost (fit intercept) minus its issue
    and wait; the L3 links (cl_ram_read / cl_ram_write, blocking) have none: their setup is the whole request.
    """
    rows, measured = [], {}
    for line in stdout.splitlines():
        if line.startswith("BENCH,"):
            link, size, cycles = line.split(",")[1:]
            rows.append((link, int(size), int(cycles)))
        elif line.startswith("CONTROL,"):
            _, name, cycles = line.split(",")
            measured.setdefault(name, []).append(int(cycles))
    cold = {name: float(values[0]) for name, values in measured.items()}
    warm = {name: float(np.median(values[1:])) for name, values in measured.items()}
    once = lambda name: round(cold[name] - cold["timer"])
    per_tile = lambda name: round(warm[name] - warm["timer"])
    control = {"layer_fixed_overhead_cycles": once("layer_dispatch"),
               "kernel_launch_cycles": per_tile("kernel_call"),
               "team_barrier_cycles": round((cold["fork_barriers"] - cold["fork"]) / barriers),
               "dma_allocate_cycles": once("dma_allocate"), "dma_free_cycles": once("dma_free")}
    fits = fit(rows)
    links = {}
    for link, (bandwidth, request, _) in fits.items():
        issue = per_tile(f"issue {link}") if f"issue {link}" in warm else 0
        wait = per_tile(f"wait {link}") if f"wait {link}" in warm else 0
        links[link] = {"bandwidth_bytes_per_cycle": round(float(bandwidth), 3),
                       "setup_cycles": max(0, round(request - warm["timer"]) - issue - wait),
                       "issue_cycles": issue, "wait_cycles": wait}
    return rows, fits, links, control, measured


def requests_3d(stdout, measured, link_constants):
    """
    the benchmark's 3D requests (every core pushes its share of the 2D copies, then waits), measured (warm median,
    minus the timer and the closing team barrier) and as the model costs them with link_constants ({"L2->L1": ...}):
    [(copies, bytes, measured, model)]
    """
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.config import ExecutionConfig, LinkModel
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.descriptors import DMATransferSpec
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.dma import estimate_dma_transfer
    runs = {}
    for line in stdout.splitlines():
        if line.startswith("REQUEST3D,"):
            copies, rows, row_bytes, cycles = map(int, line.split(",")[1:])
            runs.setdefault((copies, rows, row_bytes), []).append(cycles)
    overhead = np.median(measured["timer"][1:]) + (np.median(measured["fork_barriers"][1:])
                                                   - np.median(measured["fork"][1:])) / 16
    links = {"L2->L1": LinkModel(**link_constants["L2->L1"])}
    out = []
    for (copies, rows, row_bytes), cycles in runs.items():
        transfer = DMATransferSpec(name="3d", direction="L2_TO_L1", number_of_2d_copies=copies,
                                   number_of_1d_copies=rows, length_1d_copy=row_bytes, stride_1d=2 * row_bytes,
                                   stride_2d=2 * rows * row_bytes, barrier_calls=1)
        model = estimate_dma_transfer(transfer, ExecutionConfig(num_cores=8), links)["cycles"]
        out.append((copies, copies * rows * row_bytes, float(np.median(cycles[1:]) - overhead), model))
    return out


def kernels(args):
    """the kernel constants, fitted on scripts/characterize/kernel_models.py's networks measured on the target"""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "characterize"))
    import kernel_fit
    import kernel_models
    from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.characterization import load_characterization
    name = "gvsoc" if args.target == "gvsoc" else "zcu102"
    path = args.characterization or os.path.join(DIRECTORY, f"{name}.json")
    directory = os.path.join(args.output, "kernel_models")
    os.makedirs(directory, exist_ok=True)
    models = []
    for net, shape, layers in kernel_models.NETWORKS:
        models.append(os.path.join(directory, f"{net}.onnx"))
        kernel_models.build(net, shape, layers, models[-1])
    cores = (8, 4, 2)               # the board runs Platforms 2-3 on 4 and 2 of its cores, as GVSoC does
    runs = kernel_fit.measure(models, args.target, cores, directory, reuse=args.reuse)
    constants, measured, before, after = kernel_fit.fit(runs, load_characterization(path), kernel_fit.reference(name))
    for label, estimate in (("before", before), ("after", after)):
        error = 100 * (estimate - measured) / measured
        print(f"{label}: error per layer median {np.median(error):+.1f}%, |error| median {np.median(abs(error)):.1f}%, "
              f"range {error.min():+.1f}% .. {error.max():+.1f}% ({len(error)} layers)")
    with open(os.path.join(args.output, f"kernels_{args.target}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("network", "cores", "layer", "kind", "measured", "before", "after")] +
                                [(*layer, int(m), int(b), int(a)) for layer, m, b, a in
                                 zip(kernel_fit.layers(runs), measured, before, after)])
    print("constants:", json.dumps(constants))
    if args.write:
        with open(path) as f:
            data = json.load(f)
        data["kernels"].update(constants)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(f"written: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["gvsoc", "board"], required=True)
    ap.add_argument("--characterization", help="file to --write (default: gvsoc.json / zcu102.json)")
    ap.add_argument("--write", action="store_true", help="store the fitted links in the characterization file")
    ap.add_argument("--output", default=os.path.join(ROOT, "output", "characterize"))
    ap.add_argument("--reuse", action="store_true", help="--kernels: the cycles measured by an earlier run")
    ap.add_argument("--kernels", action="store_true",
                    help="fit the kernel constants on the benchmark networks (kernel_fit.py) instead of the links")
    args = ap.parse_args()
    if args.kernels:
        return kernels(args)
    with_l3 = args.target == "gvsoc"
    app = os.path.join(args.output, f"app_{args.target}")
    build(app, with_l3)
    stdout = (run_gvsoc if args.target == "gvsoc" else run_board)(app, 8)
    if "BENCH," not in stdout:
        sys.exit("no BENCH lines in the output:\n" + stdout[-3000:])
    rows, fits, links, control, measured = constants(stdout)
    with open(os.path.join(args.output, f"{args.target}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("link", "bytes", "cycles")] + rows)
    for link, (bandwidth, request, residual) in fits.items():
        print(f"{link}: {bandwidth:.3f} B/cycle, {request:.1f} cycles per request (worst residual {residual:.1f}) "
              f"-> {links[link]}")
    print("control:", control)
    print("measured (every repetition):", measured)
    path = args.characterization or os.path.join(DIRECTORY, "gvsoc.json" if with_l3 else "zcu102.json")
    with open(path) as f:
        stored = json.load(f)["links"]
    print("3D requests, every core pushing its share (copies, bytes: measured | model with the stored constants | "
          "model with these):")
    for (copies, size, measured_3d, before), (_, _, _, after) in zip(requests_3d(stdout, measured, stored),
                                                                     requests_3d(stdout, measured, links)):
        print(f"  {copies:4d} copies {size:6d} B: {measured_3d:7.1f} | {before:6d} | {after:6d}")
    if args.write:
        with open(path) as f:
            data = json.load(f)
        data["links"].update(links)
        data["control"].update(control)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(f"written: {path}")


if __name__ == "__main__":
    main()
