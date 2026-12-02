r"""
The paper's figures from the measurement campaigns (scripts/experiment.py, one campaign on the ZCU102 and one on
GVSoC, each calibrated by scripts/calibrate.py). Run it in the Docker image, from the host:

    ./aladin-docker.sh python scripts/plots.py --board output/paper/board --gvsoc output/paper/gvsoc \
        --output output/paper/figures

Measured cycles come from the board wherever it ran every configuration a figure compares, from GVSoC otherwise (the
board has no L3: the models that do not fit its L2 run on GVSoC, with L3). Every panel is drawn at its printed size,
0.32 of a 7-inch text width (fonts of 6-7 pt), with the same fixed axes margins, so that the LaTeX overlays of the
regions each observation of Section 7 discusses (REGIONS) land on their layers whatever the data. Memory is in
kB = 1,000 bytes, as the platform capacities (64,000 / 512,000 B). Into --output:

  <model>-{bop,mem}.pdf                          Fig. 5 / C.1: per block, BOPs and memory of the three cases (STEP1)
  <model>-plt-1-by-case-{cycles,l1,l2}.pdf       Fig. 6 / C.2: per layer, the three cases on platform 1 (STEP3)
  <model>-case-1-by-platform-{cycles,l1,l2}.pdf  Fig. 7 / C.3: per layer, case 1 on the three platforms (STEP3)
  overlays.tex              the bodies of Figs. 5-7 for the paper: \annotimg panels with the regions' boxes (\hl,
                            \hlm with the observation's marker), at coordinates computed from the axes
  <model>_case_<c>_plt_<p>_latency.pdf
                            Fig. 8: per layer, the held-out prediction (calibrated on the other networks, split lono of
                            calibrate.py) against the measurement
  legend-*.pdf              the legends, drawn apart
  data/*.csv                every plotted value (machine-readable), one file per figure
  sources.csv               every figure's source (board or GVSoC) and targets (L2, L2+L3)
  validation.csv            per configuration of the Fig. 8 source: layers, median, worst and maximum absolute per-layer
                            error, coverage, whole-network error
  data/validation_splits.csv
                            per configuration, measurement platform and held-out split (lono, platform, cross): layers,
                            share of covered layers, whole-network margin (the per-configuration data of Table 3)
  tables/*.tex              the Supplementary tables of these values
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

MODELS = ["shufflenet", "mobilenet_v1", "resnet", "efficientnet", "vgg"]
CASES = PLATFORMS = (1, 2, 3)
# Colors validated with the dataviz validator on a white surface (2026-11-17): the cases are the reference categorical
# slots 1-3 (all pairs: CVD dE >= 9.2, normal-vision dE >= 24; aqua below 3:1 contrast, relieved by the outlines and
# the data tables); the platforms three other reference hues, violet / pink / yellow (all pairs: CVD dE >= 16.3,
# normal-vision dE >= 19.6; lightness still rising from Platform 1 to 3, darker for more resources; pink and yellow
# below 3:1, relieved likewise), distinct from the cases' blue / aqua; Fig. 8 the categorical slots 1-2.
CASE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
PLATFORM_COLORS = ["#6250d6", "#e87ba4", "#eda100"]
PREDICTED, MEASURED = "#2a78d6", "#eb6834"
INK, MUTED, EDGE = "#1a1a1a", "#5f5f5f", "#3a3a3a"
HATCHES = {"default": ("", "Default"), "lut": ("////", "LUT"), "thresholds": ("\\\\\\\\", "Thresholds"),
           "lut+thresholds": ("xxxx", "LUT + Thresholds")}
ABBREVIATIONS = [("BNReluConvolution", "RC"), ("BNReluFullyConnected", "RFC"), ("RequantPooling", "RP"),
                 ("ChannelShuffle", "CS"), ("Addition", "Add"), ("Pooling", "P")]
TARGETS = {"PULP_L2": "L2", "PULP_gvsoc": "L2+L3"}
NAMES = {"shufflenet": "ShuffleNet", "mobilenet_v1": "MobileNet V1", "resnet": "ResNet", "efficientnet": "EfficientNet",
         "vgg": "VGG"}
KB = 1000.0
TEXT_WIDTH = 7.0                    # inches, the printed text width the figures are drawn for
PANEL = (0.32 * TEXT_WIDTH, 1.3)    # inches: a panel of Figs. 5-7, \includegraphics[width=.32\linewidth]
MARGINS = (0.46, 0.04, 0.45, 0.05)  # inches, left / right / bottom / top: the same axes box in every panel
BLOCK_BOTTOM = 0.53                 # inches, the bottom margin of the block panels (Figs. 5 and E.1): their rotated 6-pt
                                    # labels are the longest ("Gemm_116": 0.48 inch, plus the tick and its pad)
# Fig. 8: the configurations of each column, top to bottom (only the bottom panel of a column names the layers)
FIG8 = {"efficientnet": [(c, 1) for c in CASES], "shufflenet": [(1, p) for p in PLATFORMS]}
MAIN = {"implementation": ["vgg", "mobilenet_v1", "resnet"], "by-case": ["shufflenet", "mobilenet_v1", "resnet"],
        "by-platform": ["shufflenet", "mobilenet_v1", "resnet"]}          # the columns of Figs. 5, 6 and 7

# The blocks / layers each observation of Section 7 discusses: figure -> model -> (first, last, marker, footprint)
REGIONS = {
    "implementation": {"vgg": [("Conv_14", "Conv_17", 1)], "mobilenet_v1": [("Conv_57", "Conv_66", 2)],
                       "resnet": [("Conv_65", "Conv_68", 3)]},
    "by-case": {"mobilenet_v1": [("BNReluConvolution7", "BNReluConvolution12", 4, "L1"),
                                 ("BNReluConvolution19", "BNReluConvolution22", 5, "L1")],
                "resnet": [("BNReluConvolution1", "BNReluConvolution5", 6, "L1"),
                           ("BNReluConvolution25", "BNReluConvolution26", 7, "L2")]},
    "by-platform": {"shufflenet": [("BNReluConvolution15", "BNReluConvolution19", 8, "L1")],
                    "mobilenet_v1": [("BNReluConvolution16", "BNReluConvolution22", 9, "L2")],
                    # from RC19 (the compute-bound reference) to Add27: every layer the observation cites
                    "resnet": [("BNReluConvolution19", "Addition27", 10, "L2")]},
}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "hatch.linewidth": 0.5, "hatch.color": EDGE, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED,
                     "pdf.fonttype": 42, "savefig.dpi": 600})


def step1_path(campaign, model, case):
    return os.path.join(campaign, f"STEP1_{model}_case {case}.csv")


def step2_path(campaign, model, case, platform):
    return os.path.join(campaign, f"STEP2_{model}_case {case}_platform {platform}_latency.csv")


def step3_path(campaign, model, case, platform):
    return os.path.join(campaign, f"STEP3_paltform {platform}_{model}_case {case}.csv")


def source(campaigns, model, configurations):
    """the first campaign (the board, then GVSoC) that measured every (case, platform), and its targets"""
    for name, campaign in campaigns:
        if all(os.path.exists(step3_path(campaign, model, c, p)) for c, p in configurations):
            targets = sorted({TARGETS[pd.read_csv(step2_path(campaign, model, c, p))["hardware"].iloc[0]]
                              for c, p in configurations})
            return name, campaign, "/".join(targets)
    raise FileNotFoundError(f"{model}: no campaign measured every one of {configurations}")


def short_name(name):
    for long_name, short in ABBREVIATIONS:
        if name.startswith(long_name):
            return short + name[len(long_name):]
    return name


def save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def style(ax, log):
    """recessive grid and axes: y grid only, no top / right spines"""
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", which="major", linestyle="-", linewidth=0.4, color="#d9d9d9", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.margins(x=0.01)


def si(value, _=None):
    """a compact tick label: 30k, 1.5M, 100M"""
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if value >= scale:
            v = value / scale
            return f"{v:.0f}{suffix}" if v >= 10 or v == int(v) else f"{v:.1f}{suffix}"
    return f"{value:.0f}"


def bars(ax, values, colors, hatches=None, log=False, counts=False):
    """grouped bars: values[series][item], a 2-point surface gap between bars, thin dark outlines; on a log axis,
    compact labels at every decade, or at 1-2-5 steps when the range spans less than two decades"""
    n = len(values)
    width = 0.84 / n
    items = len(values[0])
    outline = 0.35 if items <= 20 else 0.2 if items <= 35 else 0.1     # thin bars keep their color
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            if not np.isfinite(value) or (log and value <= 0):
                continue
            ax.bar(j + (i - (n - 1) / 2) * width, value, width * 0.9, color=colors[i], edgecolor=EDGE, linewidth=outline,
                   hatch=hatches[i][j] if hatches is not None else "", zorder=3)
    if log:
        smallest = min(v for row in values for v in row if np.isfinite(v) and v > 0)
        ax.set_ylim(bottom=10 ** np.floor(np.log10(smallest)))      # a round decade: bar lengths stay comparable
        low, high = ax.get_ylim()
        ax.yaxis.set_major_locator(LogLocator(10, subs=(1.0,) if np.log10(high / low) >= 2 else (1.0, 2.0, 5.0),
                                              numticks=12))      # every decade, also on short axes
        ax.yaxis.set_major_formatter(FuncFormatter(si))
        ax.yaxis.set_minor_formatter(NullFormatter())
    elif counts:                                                     # cycles, BOPs: 50k, 1.5M rather than 1e6 offsets
        ax.yaxis.set_major_formatter(FuncFormatter(si))








def panel(bottom=None):
    """a figure of PANEL size whose axes box is fixed by MARGINS (not cropped when saved): the same in every panel of
    a figure; `bottom`: another bottom margin (inches), for longer labels"""
    width, height = PANEL
    left, right, default_bottom, top = MARGINS
    bottom = default_bottom if bottom is None else bottom
    fig = plt.figure(figsize=PANEL)
    ax = fig.add_axes([left / width, bottom / height, 1 - (left + right) / width, 1 - (bottom + top) / height])
    return fig, ax


def save_panel(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, format="pdf")              # the whole canvas: the overlays' coordinates are fractions of it
    plt.close(fig)


def boxes(fig, ax, labels, regions):
    """each region's box in the panel's fractions (x from the left, y from the bottom, as \annotimg): from the
    region's first to its last item, the height of the axes"""
    fig.canvas.draw()
    to_figure = fig.transFigure.inverted()
    box = ax.get_position()
    out = []
    for first, last, number, *_ in regions:
        a, b = labels.index(first), labels.index(last)
        x1 = to_figure.transform(ax.transData.transform((a - 0.5, 1)))[0]
        x2 = to_figure.transform(ax.transData.transform((b + 0.5, 1)))[0]
        out.append((x1, x2, box.y0, box.y1, number))
    return out


def ticks(ax, labels, keep=()):
    """labels that do not collide: at least `gap` items apart, the space of a 6-pt label at the panel's width; first
    the regions' bounds (the layers the text names), then every k-th item"""
    width = ax.get_position().width * ax.figure.get_figwidth()             # inches
    gap = max(1, int(np.ceil(0.105 / (width / max(1, len(labels))))))     # a label is ~0.1 inch tall
    every = max(gap, int(np.ceil(len(labels) / 16)))
    shown = []
    for i in list(keep) + list(range(0, len(labels), every)):
        if all(abs(i - j) >= gap for j in shown):
            shown.append(i)
    shown = sorted(shown)
    ax.set_xticks(shown)
    ax.set_xticklabels([labels[i] for i in shown], rotation=90, ha="center")
    ax.tick_params(axis="x", length=1.5, pad=1.5)


def region_items(labels, regions):
    """the regions' bounds, first items before last ones"""
    return ([labels.index(first) for first, *_ in regions] + [labels.index(last) for _, last, *_ in regions])


def legend(handles, path, ncol=None):
    fig = plt.figure(figsize=(TEXT_WIDTH, 0.25))
    fig.legend(handles, [h.get_label() for h in handles], loc="center", ncol=ncol or len(handles), frameon=False,
               columnspacing=1.6, handlelength=1.8, handleheight=1.0, handletextpad=0.5)
    save(fig, path)


# ---- Fig. 5 / C.1: implementation-aware model (STEP1), per computational block ----------------------------------
def blocks(campaign, model):
    """per case and computational block (a Conv, Gemm or MaxPool and the operators after it): MACs, Memory, BOPs and
    the implementation (default, lut, thresholds or lut+thresholds); the block labels"""
    frames = []
    for case in CASES:
        df = pd.read_csv(step1_path(campaign, model, case))
        df.columns = df.columns.str.strip()
        df["Op."] = df["Op."].astype(str).str.strip()
        df["implementation"] = df["implementation"].fillna("default").astype(str).str.strip().str.lower()
        unknown = set(df["implementation"]) - {"default", "lut", "thresholds"}
        if unknown:
            raise ValueError(f"{model} case {case}: unknown implementations {sorted(unknown)}")
        frames.append(df)
    ops = frames[0]["Op."].tolist()
    if any(df["Op."].tolist() != ops for df in frames[1:]):
        raise ValueError(f"{model}: the cases have different operators")
    block = np.maximum(np.cumsum([op.split("_", 1)[0].lower() in ("conv", "gemm", "maxpool") for op in ops]) - 1, 0)
    labels = [ops[np.flatnonzero(block == b)[0]] for b in range(block.max() + 1)]

    def implementation(values):
        kinds = set(values) - {"default"}
        return "lut+thresholds" if len(kinds) == 2 else kinds.pop() if kinds else "default"

    summaries = []
    for df in frames:
        df = df.assign(block=block)
        summary = df.groupby("block")[["MACs", "Memory", "BOPs"]].sum()
        summary["implementation"] = df.groupby("block")["implementation"].apply(implementation)
        summaries.append(summary)
    return summaries, labels


def block_table(campaign, model):
    """the plotted values of Fig. 5 for one model: one row per block and case"""
    summaries, labels = blocks(campaign, model)
    rows = [{"model": model, "block": label, "case": case, "BOPs": s.iloc[b]["BOPs"], "memory_kB": s.iloc[b]["Memory"] / KB,
             "implementation": s.iloc[b]["implementation"]}
            for case, s in zip(CASES, summaries) for b, label in enumerate(labels)]
    return pd.DataFrame(rows), labels


def plot_blocks(table, labels, metric, ylabel, path, regions=()):
    """one panel of Fig. 5: every block of a model, the three cases; returns the regions' boxes"""
    fig, ax = panel(bottom=BLOCK_BOTTOM)
    values = [table[table["case"] == c].set_index("block").loc[labels, metric].to_numpy(float) for c in CASES]
    hatches = [[HATCHES[k][0] for k in table[table["case"] == c].set_index("block").loc[labels, "implementation"]]
               for c in CASES]
    log = metric == "BOPs"
    style(ax, log)
    bars(ax, values, CASE_COLORS, hatches, log=log, counts=log)
    ticks(ax, [label.replace("maxpool_", "MP_") for label in labels], region_items(labels, regions))
    ax.set_ylabel(ylabel, labelpad=2)
    result = boxes(fig, ax, labels, regions)
    save_panel(fig, path)
    return result


# ---- Figs. 6-7 / C.2-C.3: platform-aware analysis (STEP3), per layer ---------------------------------------------
def layer_table(campaign, model, configurations, keys):
    """measured cycles, L1 / L2 footprint (kB) and implementation of every layer, per configuration (key)"""
    rows = []
    for (case, platform), key in zip(configurations, keys):
        measured = pd.read_csv(step3_path(campaign, model, case, platform))
        family = pd.read_csv(step2_path(campaign, model, case, platform)).set_index("name")["family"]
        for _, r in measured.iterrows():
            layer = str(r["layer_name"]).strip()
            rows.append({"model": model, "layer": short_name(layer), "name": layer, "series": key, "case": case,
                         "platform": platform, "cycles": int(r["num_cycles"]), "L1_kB": r["L1_tiling"] / KB,
                         "L2_kB": r["L2_tiling"] / KB,
                         "implementation": "lut" if str(family.get(layer, "")).startswith("lut") else "default"})
    table = pd.DataFrame(rows)
    order = table[table["series"] == keys[0]]["name"].tolist()
    for key in keys[1:]:
        if table[table["series"] == key]["name"].tolist() != order:
            raise ValueError(f"{model}: the layers of {key} differ from those of {keys[0]}")
    return table, order


def plot_layers(table, names, keys, colors, column, ylabel, path, regions=()):
    """one panel of Figs. 6-7: every layer of a model, three configurations; returns the regions' boxes"""
    fig, ax = panel()
    values, hatches = [], []
    for key in keys:
        rows = table[table["series"] == key].set_index("name").loc[names]
        values.append(rows[column].to_numpy(float))
        hatches.append([HATCHES[k][0] for k in rows["implementation"]])
    log = column == "cycles"
    style(ax, log)
    bars(ax, values, colors, hatches, log=log, counts=log)
    ticks(ax, [short_name(n) for n in names], region_items(names, regions))
    ax.set_ylabel(ylabel, labelpad=2)
    result = boxes(fig, ax, names, regions)
    save_panel(fig, path)
    return result


# ---- Fig. 8: held-out latency prediction against the measurement --------------------------------------------------
def errors(rows):
    """per-layer and whole-network errors (predicted - measured) / measured of one configuration"""
    error = (rows["predicted"] - rows["measured"]) / rows["measured"]
    return {"layers": len(rows), "median_error": error.median(), "worst_underestimate": error.min(),
            "largest_overestimate": error.max(), "max_abs_error": error.abs().max(),
            "coverage": (error >= 0).mean(),
            "network_error": rows["predicted"].sum() / rows["measured"].sum() - 1}


def plot_validation(rows, path, label, layer_names=True):
    """one panel of Fig. 8, half the text width, fixed margins (the panels of a column align layer by layer); the
    configuration and the summary inside the axes; the layer names only when asked (the bottom panel of a column)"""
    e = errors(rows)
    width, height, left, right, top = 0.49 * TEXT_WIDTH, 0.72, MARGINS[0], 0.03, 0.03
    bottom = 0.40 if layer_names else 0.06
    fig = plt.figure(figsize=(width, height + bottom + top))
    ax = fig.add_axes([left / width, bottom / (height + bottom + top), 1 - (left + right) / width,
                       height / (height + bottom + top)])
    names = [short_name(n) for n in rows["layer"]]
    style(ax, True)
    bars(ax, [rows["predicted"].to_numpy(float), rows["measured"].to_numpy(float)], [PREDICTED, MEASURED], log=True)
    ticks(ax, names)
    if not layer_names:
        ax.set_xticklabels([])
    ax.set_ylabel("Cycles", labelpad=2)
    ax.set_ylim(top=10 * max(rows["predicted"].max(), rows["measured"].max()))     # room for the line of text
    ax.text(0.01, 0.95, label, transform=ax.transAxes, ha="left", va="top", fontsize=6.5, fontweight="bold",
            color=INK)
    ax.text(0.99, 0.95, f"median {100 * e['median_error']:+.1f}%   network {100 * e['network_error']:+.1f}%   "
                        f"covered {100 * e['coverage']:.0f}%", transform=ax.transAxes, ha="right", va="top",
            fontsize=6, color=INK)
    save_panel(fig, path)
    return e


# ---- the tabular versions (Supplementary): LaTeX tables of the plotted values ---------------------------------------
def number(value):
    """an integer with thin-space thousands separators"""
    return f"{int(round(value)):,}".replace(",", "\\,")


def percent(value, decimals=1):
    return f"${100 * value:+.{decimals}f}$"


def write_tables(directory, validation, per_layer, observed):
    os.makedirs(directory, exist_ok=True)
    # per configuration: the held-out validation of every configuration, from the source of its Fig. 8 panel
    lines = ["\\begin{tabular}{llllrrrrrr}", "\\toprule",
             "Network & Case & Plat. & Source & Layers & Median & Worst & Largest & Covered & Network \\\\",
             " & & & & & margin (\\%) & under. (\\%) & over. (\\%) & layers & margin (\\%) \\\\", "\\midrule"]
    for _, r in validation.sort_values(["model", "case", "platform"]).iterrows():
        lines.append(f"{NAMES[r['model']]} & {r['case']} & {r['platform']} & {r['source']} ({r['target']}) & "
                     f"{r['layers']} & {percent(r['median_error'])} & {percent(r['worst_underestimate'])} & "
                     f"{percent(r['largest_overestimate'])} & {100 * r['coverage']:.0f}\\% & "
                     f"{percent(r['network_error'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(directory, "validation_summary.tex"), "w").write("\n".join(lines) + "\n")
    # Fig. 8 per layer, wide: EfficientNet's three cases on Platform 1, ShuffleNet's Case 1 on the three platforms
    for model, configurations, heads in (("efficientnet", [(c, 1) for c in CASES], [f"Case {c}" for c in CASES]),
                                         ("shufflenet", [(1, p) for p in PLATFORMS], [f"Platform {p}" for p in PLATFORMS])):
        frames = [per_layer[(per_layer["model"] == f"{model}_case {c}") & (per_layer["platform"] == p)]
                  .set_index("layer") for c, p in configurations]
        lines = ["\\begin{tabular}{l" + "rrr" * len(frames) + "}", "\\toprule",
                 "Layer & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{h} ({frames[i]['source'].iloc[0]})}}"
                                         for i, h in enumerate(heads)) + " \\\\",
                 " & " + " & ".join("Predicted & Measured & Margin (\\%)" for _ in frames) + " \\\\", "\\midrule"]
        for layer in frames[0].index:
            cells = []
            for f in frames:
                r = f.loc[layer]
                cells += [number(r["predicted"]), number(r["measured"]), percent(r["margin"])]
            lines.append(f"{short_name(layer)} & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(directory, f"fig8_{model}.tex"), "w").write("\n".join(lines) + "\n")
    # the observations of Figs. 6-7: measured cycles and footprint of the layers each one discusses
    lines = ["\\begin{tabular}{rlllrrrrrr}", "\\toprule",
             "Obs. & Network (source) & Layer & Footprint & \\multicolumn{3}{c}{Cycles} & "
             "\\multicolumn{3}{c}{Footprint (kB)} \\\\",
             " & & & & 1 & 2 & 3 & 1 & 2 & 3 \\\\", "\\midrule"]
    for number_, rows in observed.groupby("observation", sort=True):
        series = list(dict.fromkeys(rows["series"]))
        names = list(dict.fromkeys(rows["name"]))
        for i, name in enumerate(names):
            r = rows[rows["name"] == name].set_index("series").loc[series]
            column = f"{r['footprint'].iloc[0]}_kB"
            marks = ["$^\\ast$" if k == "lut" else "" for k in r["implementation"]]
            # the figure's marker (\mk, as in the paper), once per observation, centred on its rows
            marker = f"\\multirow{{{len(names)}}}{{*}}{{\\mk{{{number_}}}}}" if i == 0 else ""
            lines.append(f"{marker} & {NAMES[r['model'].iloc[0]]} ({r['source'].iloc[0]}) & {short_name(name)} & "
                         f"{r['footprint'].iloc[0]} & " + " & ".join(number(v) + m for v, m in zip(r["cycles"], marks))
                         + " & " + " & ".join(f"{v:.1f}" for v in r[column]) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    open(os.path.join(directory, "observations.tex"), "w").write("\n".join(lines) + "\n")


# the held-out splits of calibrate.py, per measurement platform, in the order of Table 3 (the board has no L3, so its
# campaign holds only the configurations that fit its L2; the cross split exists only there: GVSoC factors, board data)
SPLITS = [("board", "lono", "LONO"), ("board", "platform", "Platform"), ("board", "cross", "Cross"),
          ("GVSoC", "lono", "LONO"), ("GVSoC", "platform", "Platform")]


def split_rows(campaigns, models):
    """per configuration, measurement platform and held-out split: the layers, the share of them whose prediction
    covers the measurement, and the whole-network margin (predicted over measured cycles, minus one)"""
    rows = []
    for name, campaign in campaigns:
        p = pd.read_csv(os.path.join(campaign, "calibration_predictions.csv"))
        p = p[(p["split"] != "in-sample") & (p["measured"] > 0) & (p["predicted"] > 0) & p["network"].isin(models)]
        for (network, case, platform, split), g in p.groupby(["network", "case", "platform", "split"]):
            rows.append({"model": network, "case": int(case), "platform": int(platform), "source": name,
                         "split": split, "layers": len(g), "coverage": float((g["predicted"] >= g["measured"]).mean()),
                         "network_margin": g["predicted"].sum() / g["measured"].sum() - 1})
    return pd.DataFrame(rows)


def write_split_table(directory, splits):
    """Supplementary table: coverage and network margin of every configuration under every split and platform"""
    head = ["\\begin{tabular}{lll" + "rr" * len(SPLITS) + "}", "\\toprule",
            " & & & \\multicolumn{6}{c}{Board} & \\multicolumn{4}{c}{GVSoC} \\\\",
            "\\cmidrule(lr){4-9}\\cmidrule(l){10-13}",
            " & & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{label}}}" for *_, label in SPLITS) + " \\\\",
            "".join(f"\\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(SPLITS))),
            "Network & Case & Plat. & " + " & ".join("Cov. & Net." for _ in SPLITS) + " \\\\", "\\midrule"]
    lines = list(head)
    table = splits.set_index(["model", "case", "platform", "source", "split"])
    for model, case, platform in sorted({(m, c, p) for m, c, p, *_ in table.index}):
        cells = []
        for source_, split, _ in SPLITS:
            key = (model, case, platform, source_, split)
            if key in table.index:
                r = table.loc[key]
                # two decimals: a margin of -0.03% (uncovered) must not print as -0.0
                cells += [f"{100 * r['coverage']:.0f}", percent(r["network_margin"], 2)]
            else:
                cells += ["--", "--"]
        lines.append(f"{NAMES[model]} & {case} & {platform} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(directory, "validation_splits.tex"), "w").write("\n".join(lines) + "\n")


def write_overlays(path, panels, sources):
    """the tabular bodies of Figs. 5-7: each panel as \\annotimg with its regions' boxes (\\hlm with the marker on the
    top row, \\hl below) or a plain \\includegraphics, in the columns of MAIN"""
    figures = {"implementation": (["bop", "mem"], "BOPs / memory"), "by-case": (["cycles", "l1", "l2"], ""),
               "by-platform": (["cycles", "l1", "l2"], "")}
    lines = ["% generated by scripts/plots.py: the bodies of Figs. 5-7 (regions of Section 7, REGIONS)"]
    for figure, (rows, _) in figures.items():
        models = MAIN[figure]
        lines += [f"% ---- {figure}", "\\begin{tabular}{@{}c@{\\hspace{1mm}}c@{\\hspace{1mm}}c@{}}"]
        heads = []
        for model in models:
            src = sources.get((figure, model))
            heads.append(f"\\multicolumn{{1}}{{c}}{{\\bfseries {NAMES[model]}"
                         + (f" \\normalfont({src})" if src else "") + "}")
        lines.append(" & ".join(heads) + " \\\\")
        for r, row in enumerate(rows):
            cells = []
            for model in models:
                file, regions = panels[(figure, model, row)]
                marks = "".join((f"\\hlm{{{x1:.3f}}}{{{x2:.3f}}}{{{y1:.3f}}}{{{y2:.3f}}}{{{n}}}" if r == 0
                                 else f"\\hl{{{x1:.3f}}}{{{x2:.3f}}}{{{y1:.3f}}}{{{y2:.3f}}}")
                                for x1, x2, y1, y2, n in regions)
                cells.append(f"\\annotimg{{.32\\linewidth}}{{{file}}}{{{marks}}}" if marks
                             else f"\\includegraphics[width=.32\\linewidth]{{{file}}}")
            lines.append(" &\n".join(cells) + (" \\\\" if r < len(rows) - 1 else ""))
        lines.append("\\end{tabular}")
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", required=True, help="the ZCU102 campaign (STEP1-3, calibration_predictions.csv)")
    ap.add_argument("--gvsoc", required=True, help="the GVSoC campaign, for what the board did not run")
    ap.add_argument("--output", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args()
    out = args.output
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    campaigns = [("board", args.board), ("GVSoC", args.gvsoc)]
    sources, validation, implementations, per_layer, observed = [], [], set(), [], []
    panels, panel_sources = {}, {}

    for model in args.models:
        # Fig. 5 / C.1: implementation-aware, per block
        step1_campaign = next(c for _, c in campaigns if os.path.exists(step1_path(c, model, 1)))
        table, labels = block_table(step1_campaign, model)
        table.to_csv(os.path.join(out, "data", f"fig5_{model}.csv"), index=False)
        implementations |= set(table["implementation"])
        regions = REGIONS["implementation"].get(model, [])
        for metric, ylabel, stem in (("BOPs", "BOPs", "bop"), ("memory_kB", "Memory (kB)", "mem")):
            file = f"{model}-{stem}.pdf"
            panels[("implementation", model, stem)] = (file, plot_blocks(table, labels, metric, ylabel,
                                                                         os.path.join(out, file), regions))

        # Figs. 6-7 / C.2-C.3: platform-aware, per layer, measured
        for figure, configurations, keys, colors, stem in (
                ("by-case", [(c, 1) for c in CASES], [f"Case {c}" for c in CASES], CASE_COLORS, "plt-1-by-case"),
                ("by-platform", [(1, p) for p in PLATFORMS], [f"Platform {p}" for p in PLATFORMS], PLATFORM_COLORS,
                 "case-1-by-platform")):
            name, campaign, targets = source(campaigns, model, configurations)
            table, names = layer_table(campaign, model, configurations, keys)
            table.assign(source=name).to_csv(os.path.join(out, "data", f"{'fig6' if figure == 'by-case' else 'fig7'}_"
                                                                         f"{model}.csv"), index=False)
            sources.append({"figure": f"{model}-{stem}", "source": name, "targets": targets})
            panel_sources[(figure, model)] = name
            regions = REGIONS[figure].get(model, [])
            for first, last, number, footprint in regions:
                excerpt = names[names.index(first):names.index(last) + 1]
                observed.append(table[table["name"].isin(excerpt)].assign(observation=number, source=name,
                                                                            footprint=footprint))
            for column, ylabel, metric in (("cycles", "Cycles", "cycles"), ("L1_kB", "L1 tile (kB)", "l1"),
                                           ("L2_kB", "L2 tile (kB)", "l2")):
                # the cycles row boxes every region; a footprint row only the regions that discuss that footprint
                shown = [r for r in regions if metric == "cycles" or r[3].lower() == metric]
                file = f"{model}-{stem}-{metric}.pdf"
                panels[(figure, model, metric)] = (file, plot_layers(table, names, keys, colors, column, ylabel,
                                                                     os.path.join(out, file), shown))

        # Fig. 8: per configuration, the held-out prediction against the measurement
        for case in CASES:
            for platform in PLATFORMS:
                name, campaign, targets = source(campaigns, model, [(case, platform)])
                predictions = pd.read_csv(os.path.join(campaign, "calibration_predictions.csv"))
                rows = predictions[(predictions["split"] == "lono") & (predictions["model"] == f"{model}_case {case}")
                                   & (predictions["platform"] == platform)]
                rows = rows[(rows["measured"] > 0) & (rows["predicted"] > 0)]
                stem = f"{model}_case_{case}_plt_{platform}_latency"
                column = FIG8.get(model, [])
                if (case, platform) in column:              # a Fig. 8 panel: its row's label, names at the bottom
                    label = f"Case {case}" if model == "efficientnet" else f"Platform {platform}"
                    e = plot_validation(rows, os.path.join(out, f"{stem}.pdf"), label,
                                        layer_names=(case, platform) == column[-1])
                else:
                    e = plot_validation(rows, os.path.join(out, f"{stem}.pdf"), f"Case {case}, Platform {platform}")
                sources.append({"figure": stem, "source": name, "targets": targets})
                validation.append({"model": model, "case": case, "platform": platform, "source": name,
                                   "target": targets, **e})
                per_layer.append(rows.assign(source=name, margin=(rows["predicted"] - rows["measured"])
                                             / rows["measured"])[["model", "network", "case", "platform", "source",
                                                                  "layer", "family", "estimate", "predicted",
                                                                  "measured", "margin"]])

    case_handles = [Patch(facecolor=c, edgecolor=EDGE, linewidth=0.35, label=f"Case {k}")
                    for c, k in zip(CASE_COLORS, CASES)]
    hatch_handles = [Patch(facecolor="white", edgecolor=EDGE, linewidth=0.35, hatch=HATCHES[k][0], label=HATCHES[k][1])
                     for k in HATCHES if k in implementations and k != "default"]
    legend(case_handles + hatch_handles, os.path.join(out, "legend-cases-implementation.pdf"))
    legend(case_handles + [Patch(facecolor="white", edgecolor=EDGE, linewidth=0.35, hatch=HATCHES["lut"][0],
                                 label="LUT")], os.path.join(out, "legend-cases.pdf"))
    legend([Patch(facecolor=c, edgecolor=EDGE, linewidth=0.35, label=f"Platform {k}")
            for c, k in zip(PLATFORM_COLORS, PLATFORMS)]
           + [Patch(facecolor="white", edgecolor=EDGE, linewidth=0.35, hatch=HATCHES["lut"][0], label="LUT")],
           os.path.join(out, "legend-platforms.pdf"))
    legend([Patch(facecolor=PREDICTED, edgecolor=EDGE, linewidth=0.35, label="Predicted"),
            Patch(facecolor=MEASURED, edgecolor=EDGE, linewidth=0.35, label="Measured")],
           os.path.join(out, "legend-validation.pdf"))
    pd.DataFrame(sources).to_csv(os.path.join(out, "sources.csv"), index=False)
    pd.concat(per_layer).to_csv(os.path.join(out, "data", "fig8_per_layer.csv"), index=False)
    table = pd.DataFrame(validation)
    table.to_csv(os.path.join(out, "validation.csv"), index=False)
    pd.concat(observed).to_csv(os.path.join(out, "data", "observations.csv"), index=False)
    write_tables(os.path.join(out, "tables"), table, pd.concat(per_layer), pd.concat(observed))
    splits = split_rows(campaigns, args.models)
    splits.to_csv(os.path.join(out, "data", "validation_splits.csv"), index=False)
    write_split_table(os.path.join(out, "tables"), splits)
    write_overlays(os.path.join(out, "overlays.tex"), panels, panel_sources)
    print(pd.DataFrame(sources).to_string(index=False))
    print(table.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main()
