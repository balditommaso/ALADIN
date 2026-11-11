"""
How much each cluster core works during an inference, from GVSoC's VCD traces: checks that changing the number of
cores really changes how many cores compute, and shows where it stops paying off.

    python -m dory.Utils.core_utilization APP [APP ...] --cores N [N ...] [--plot timeline.png]

    e.g. three apps generated (notebook, or tests' generate) for 8, 4 and 2 cores with the same L1/L2:
    python -m dory.Utils.core_utilization app8 app4 app2 --cores 8 4 2 --plot cores.png

For every app it prints the cycles DORY measures and, per core, the share of the inference window it is active
(clock not gated: waiting at a barrier counts as idle) and its mean IPC; with several apps also the cycles of every
layer and their speedup over the app with the fewest cores. The window goes from the first to the last activity of the worker cores
(pe1 .. pe<cores-1>), so it also contains what core 0 does alone between layers (L3 weight loads, the Check_all
checksums), which DORY's per-layer cycles do not count. The cluster always has its 8 cores: the ones beyond the
configured count show up too, active only for the few cycles of the cluster boot.
"""
import argparse
import os
import re
import subprocess

from dory.Utils.gvsoc import run_gvsoc

_SIGNAL = re.compile(r"/cluster/pe(\d+)/(state|ipc_stat)$")
_ACTIVE = "00000001"            # pe state; ZZZZZZZZ = clock-gated


def _read_vcd(path: str) -> dict:
    """{(core, "state" | "ipc_stat"): [(time, value)]} of the cluster cores in a GVSoC VCD (from fst2vcd)."""
    ids, scope, out, t = {}, [], {}, 0
    with open(path) as f:
        for line in f:
            if line.startswith("$scope"):
                name = line.split()[2]
                scope = [name] if name == "sys" else scope + [name]     # GVSoC restates each var's path from sys
            elif line.startswith("$upscope"):
                scope = scope[:-1]
            elif line.startswith("$var"):
                parts = line.split()
                m = _SIGNAL.search("/".join(scope + [parts[4]]))
                if m:
                    ids[parts[3]] = (int(m.group(1)), m.group(2))
            elif line.startswith("#"):
                t = int(line[1:])
            elif line[0] in "br" and " " in line:
                value, ident = line[1:].split()
                if ident in ids:
                    out.setdefault(ids[ident], []).append((t, value))
    return out


def _spans(changes: list) -> list:
    """Active intervals (start, end) of a core from its state changes."""
    spans, start = [], None
    for t, v in changes:
        if v == _ACTIVE and start is None:
            start = t
        elif v != _ACTIVE and start is not None:
            spans.append((start, t))
            start = None
    return spans


def _mean(changes: list, t0: int, t1: int) -> float:
    """Time-weighted mean of a step signal (the IPC statistic) over [t0, t1]."""
    total, prev_t, prev_v = 0.0, t0, 0.0
    for t, v in changes:
        if t > t0:
            total += (min(t, t1) - prev_t) * prev_v
            prev_t = min(t, t1)
        prev_v = float(v)
        if t >= t1:
            break
    total += (t1 - prev_t) * prev_v
    return total / (t1 - t0)


def utilization(app_dir: str, num_cores: int, timeout: int = 900) -> dict:
    """
    Runs the app on GVSoC with VCD traces and returns {"cycles", "layers": [(name, cycles)],
    "cores": {core: (active share, mean IPC)}, "spans": {core: [(start, end)]}, "window": (t0, t1)}.
    """
    stdout = run_gvsoc(app_dir, num_cores, timeout, make_args="VCD=1")
    build = os.path.join(app_dir, "BUILD", "PULP", "GCC_RISCV")
    vcd = os.path.join(build, "all_plain.vcd")
    subprocess.run(["fst2vcd", os.path.join(build, "all.vcd"), "-o", vcd], check=True, capture_output=True)
    signals = _read_vcd(vcd)
    spans = {core: _spans(ch) for (core, kind), ch in signals.items() if kind == "state"}
    workers = range(1, num_cores) if num_cores > 1 else [0]      # the cores beyond num_cores only wake at boot
    t0 = min(s for c in workers for s, _ in spans[c])
    t1 = max(e for c in workers for _, e in spans[c])
    cores = {}
    for core in sorted(spans):
        busy = sum(max(0, min(e, t1) - max(s, t0)) for s, e in spans[core])
        cores[core] = (busy / (t1 - t0), _mean(signals.get((core, "ipc_stat"), []), t0, t1))
    return {
        "cycles": int(re.search(r"Final performance:\s+- num cycles: (\d+)", stdout).group(1)),
        "layers": [(l.split(",")[1], int(l.split(",")[3])) for l in stdout.splitlines() if l.startswith("PERF_LOG")],
        "cores": cores,
        "spans": spans,
        "window": (t0, t1),
    }


def plot(results: list, labels: list, path: str) -> None:
    """Per-core activity timeline, one panel per app on the same time axis, from the start of its window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = 1e-9                                           # GVSoC's traces count time in ps
    fig, axes = plt.subplots(len(results), 1, figsize=(11, 2.3 * len(results)), squeeze=False, sharex=True)
    for ax, res, label in zip(axes[:, 0], results, labels):
        t0, t1 = res["window"]
        for core, spans in res["spans"].items():
            bars = [((max(s, t0) - t0) * ms, (min(e, t1) - max(s, t0)) * ms) for s, e in spans if e > t0 and s < t1]
            ax.broken_barh(bars, (core - 0.4, 0.8), color="#3b6fb6" if core else "#9aa5b1")
        ax.set_yticks(sorted(res["spans"]))
        ax.set_yticklabels([f"pe{c}" for c in sorted(res["spans"])])
        ax.invert_yaxis()
        ax.set_title(f"{label}, {res['cycles']} cycles: core active (core 0 grey, workers blue)", fontsize=10, loc="left")
    axes[-1, 0].set_xlim(0, max((r["window"][1] - r["window"][0]) * ms for r in results))
    axes[-1, 0].set_xlabel("simulated ms from the first worker activity")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("apps", nargs="+", help="generated app directories")
    ap.add_argument("--cores", nargs="+", type=int, required=True, help="the core count of each app, in order")
    ap.add_argument("--plot", help="save the per-core activity timeline to this PNG")
    args = ap.parse_args(argv)
    if len(args.cores) != len(args.apps):
        ap.error("give one --cores value per app")
    results = [utilization(os.path.abspath(a), n) for a, n in zip(args.apps, args.cores)]
    labels = [f"{a} ({n} cores)" for a, n in zip(args.apps, args.cores)]
    for res, label in zip(results, labels):
        print(f"{label}: {res['cycles']} cycles")
        for core, (active, ipc) in res["cores"].items():
            print(f"  pe{core}: active {active * 100:5.1f}%  IPC {ipc:4.2f}")
    if len(results) > 1:
        b = args.cores.index(min(args.cores))
        print(f"\nper layer: cycles and speedup over {labels[b]}")
        print(f"{'layer':28s}" + "".join(f"{n:>10d}c {'x':>5s}" for n in args.cores))
        for i, (name, _) in enumerate(results[b]["layers"]):
            row = [res["layers"][i][1] for res in results]
            print(f"{name:28s}" + "".join(f"{c:11d} {row[b] / c:5.2f}" for c in row))
        print(f"{'total':28s}" + "".join(f"{r['cycles']:11d} {results[b]['cycles'] / r['cycles']:5.2f}" for r in results))
    if args.plot:
        plot(results, labels, args.plot)
        print(f"timeline: {args.plot}")


if __name__ == "__main__":
    main()
