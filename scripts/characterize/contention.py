"""
TCDM contention of the benchmark networks (kernel_models.py), from the cores' hardware counters: per layer and per
core, the active cycles, the loads, the stores, and the cycles stalled on TCDM contention. It copies the apps that
scripts/characterize.py --kernels generated (<kernel_models>/<net>_<target>_<n>cores), wraps each layer's team fork in
network.c so that every core counts its own events over the layer, and runs them on the target (one at a time). Run it
in the Docker image, from the host:

    ./aladin-docker.sh python scripts/characterize/contention.py --target board --cores 8 4 2
    ./aladin-docker.sh python scripts/characterize/contention.py --target gvsoc --cores 8 4 2

Writes <output>/<app>/counters.json: {layer: {cycles, loads, stores, contention: [one value per core]}}.

The latency model does not read these counters: the per-family costs of its kernel model include the stalls
(Supplementary B.2). They measure how large the stalls are.
"""
import argparse
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from dory.Utils.gvsoc import run_board, run_gvsoc  # noqa: E402

EVENTS = {"cycles": "PI_PERF_ACTIVE_CYCLES", "loads": "PI_PERF_LD", "stores": "PI_PERF_ST",
          "contention": "PI_PERF_TCDM_CONT"}
MARKER = "  // copy the network output to the caller's L2 buffer"
FORK = re.compile(r"case (\d+):(\s*)pi_cl_team_fork\(NUM_CORES, \(void \*\)(\w+), args\);")


def instrument(source, copy):
    """copy the app and wrap each layer's fork: every core configures, resets and starts its counters, runs the layer,
    stops them and stores its counts; the counts are printed (COUNT,<layer>,<event>,<core>,<value>) after the run.
    Returns {layer index: layer function}"""
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("BUILD", "*.log", "cycles.json", "counters.json"))
    path = os.path.join(copy, "src", "network.c")
    with open(path) as f:
        text = f.read()
    layers = {int(i): name for i, _, name in FORK.findall(text)}
    assert layers and MARKER in text, path
    ids = ", ".join(EVENTS.values())
    counters = (f"\n#define AL_LAYERS {max(layers) + 1}\n#define AL_N {len(EVENTS)}\n"
                "static volatile unsigned int al_counts[AL_LAYERS][AL_N][NUM_CORES];\n"
                f"static const int al_ids[AL_N] = {{{ids}}};\n"
                "static void (*al_fn)(void *);\nstatic int al_layer;\n"
                "static void al_wrap(void *args)\n{\n"
                "  unsigned int mask = 0;\n"
                "  for (int e = 0; e < AL_N; e++) mask |= 1u << al_ids[e];\n"
                "  pi_perf_conf(mask);\n  pi_perf_reset();\n  pi_perf_start();\n"
                "  al_fn(args);\n"
                "  pi_perf_stop();\n"
                "  for (int e = 0; e < AL_N; e++) al_counts[al_layer][e][pi_core_id()] = pi_perf_read(al_ids[e]);\n"
                "}\n")
    includes = list(re.finditer(r"^#include .*$", text, re.M))
    text = text[:includes[-1].end()] + counters + text[includes[-1].end():]
    text = FORK.sub(lambda m: f"case {m[1]}:{m[2]}al_fn = (void (*)(void *)){m[3]};{m[2]}al_layer = {m[1]};"
                              f"{m[2]}pi_cl_team_fork(NUM_CORES, (void *)al_wrap, args);", text)
    dump = ("  for (int l = 0; l < AL_LAYERS; l++)\n    for (int e = 0; e < AL_N; e++)\n"
            "      for (int c = 0; c < NUM_CORES; c++)\n"
            "        printf(\"COUNT,%d,%d,%d,%u\\n\", l, e, c, al_counts[l][e][c]);\n")
    text = text.replace(MARKER, dump + MARKER, 1)
    with open(path, "w") as f:
        f.write(text)
    return layers


def parse(stdout, layers, cores):
    """the COUNT lines as {layer function: {event: [value per core]}}"""
    names = list(EVENTS)
    counts = {name: {event: [0] * cores for event in names} for name in layers.values()}
    for line in stdout.splitlines():
        if line.startswith("COUNT,"):
            _, layer, event, core, value = line.strip().split(",")
            if int(layer) in layers:
                counts[layers[int(layer)]][names[int(event)]][int(core)] = int(value)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=("board", "gvsoc"), required=True)
    ap.add_argument("--cores", type=int, nargs="+", required=True, help="the core counts to measure")
    ap.add_argument("--apps", default=os.path.join(ROOT, "output", "characterize", "kernel_models"),
                    help="the apps of scripts/characterize.py --kernels")
    ap.add_argument("--output", default=os.path.join(ROOT, "output", "characterize", "contention"))
    ap.add_argument("--networks", nargs="*", help="only these benchmark networks (default: all)")
    args = ap.parse_args()
    run = run_board if args.target == "board" else run_gvsoc
    for n in args.cores:
        suffix = f"_{args.target}_{n}cores"
        apps = sorted(d for d in os.listdir(args.apps) if d.endswith(suffix)
                      and (not args.networks or d[:-len(suffix)] in args.networks))
        for app in apps:
            copy = os.path.join(args.output, app)
            layers = instrument(os.path.join(args.apps, app), copy)
            counts = parse(run(copy, n), layers, n)
            with open(os.path.join(copy, "counters.json"), "w") as f:
                json.dump(counts, f, indent=1)
            total = {e: sum(sum(v[e]) for v in counts.values()) for e in EVENTS}
            print(f"{app}: {len(counts)} layers, contention {100 * total['contention'] / max(1, total['cycles']):.2f}% "
                  f"of the cycles, {total['contention'] / max(1, total['loads'] + total['stores']):.3f} "
                  "stall cycles per access", flush=True)


if __name__ == "__main__":
    main()
