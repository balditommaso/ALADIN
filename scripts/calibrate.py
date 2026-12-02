"""
Calibration and its evaluation on a measurement campaign (scripts/experiment.py's STEP2 estimates and STEP3
measurements of many models x platforms): per layer family alpha_f = the --quantile of measured / estimated over
the calibration configurations (aladin_latency.fit_family_factors, Supplementary Eq. B.26), applied to configurations
it never saw. Run it in the Docker image, from the host:

    ./aladin-docker.sh python scripts/calibrate.py --campaign output/campaign/gvsoc
    ./aladin-docker.sh python scripts/calibrate.py --campaign output/campaign/board --calibrate-from output/campaign/gvsoc

Splits: lono (leave one network out: calibrated on the other networks, every case and platform, predicting that
network), platform (calibrated on platform 1, predicting 2 and 3), in-sample (calibrated on everything, a reference
only), and with --calibrate-from cross (calibrated on another campaign, e.g. GVSoC, predicting this one). Per split:
coverage (share of layers whose prediction is >= the measurement: how often a deadline computed from it would hold),
margins (prediction - measured) / measured, per layer and per network (the sum of its layers). Writes
<campaign>/calibration_predictions.csv (every layer, split and prediction: Fig. 8), calibration_summary.csv (per
split, with the calibration factors alpha_f) and calibration_per_configuration.csv (per model x platform and split: the
median, worst and maximum absolute errors, and the network's error).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dory.Frontend_frameworks.QONNX.transformations.aladin_latency.calibration import calibrate, fit_family_factors


def load(campaign):
    """every measured layer of a campaign: model, network, case, platform, hardware, layer, family, estimate, measured"""
    frames = []
    for path in glob.glob(os.path.join(campaign, "STEP2_*_platform *_latency.csv")):
        model, platform = re.match(r"STEP2_(.+)_platform (\d+)_latency\.csv", os.path.basename(path)).groups()
        measured_path = os.path.join(campaign, f"STEP3_paltform {platform}_{model}.csv")
        if not os.path.exists(measured_path):
            continue
        estimate = pd.read_csv(path)
        measured = pd.read_csv(measured_path)[["layer_name", "num_cycles"]]
        frame = estimate.merge(measured, left_on="name", right_on="layer_name")
        network, case = re.match(r"(.+?)(?:_case (\d+))?$", model).groups()
        frames.append(pd.DataFrame({"model": model, "network": network, "case": case, "platform": int(platform),
                                    "hardware": frame["hardware"], "layer": frame["name"], "family": frame["family"],
                                    "estimate": frame["latency"], "measured": frame["num_cycles"]}))
    if not frames:
        raise SystemExit(f"no STEP2/STEP3 pairs in {campaign}")
    return pd.concat(frames, ignore_index=True)


def predict(train, test, quantile):
    factors = fit_family_factors(zip(train["family"], train["estimate"], train["measured"]), quantile)
    out = test.copy()
    out["predicted"] = [calibrate(e, f, factors) for e, f in zip(out["estimate"], out["family"])]
    return out, factors


def metrics(rows):
    margin = (rows["predicted"] - rows["measured"]) / rows["measured"]
    networks = rows.groupby(["model", "platform"])[["predicted", "measured"]].sum()
    network_margin = (networks["predicted"] - networks["measured"]) / networks["measured"]
    return {"layers": len(rows), "coverage": float((margin >= 0).mean()),
            "median_margin": float(margin.median()), "worst_margin": float(margin.min()),
            "p95_margin": float(margin.quantile(0.95)), "networks": len(networks),
            "network_coverage": float((network_margin >= 0).mean()),
            "network_median_margin": float(network_margin.median()), "network_worst_margin": float(network_margin.min())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", required=True, help="directory with the STEP2 / STEP3 CSV files")
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--calibrate-from", help="another campaign to calibrate on (split cross)")
    args = ap.parse_args()
    rows = load(args.campaign)
    predictions, summary = [], []

    def record(split, held_out, train, test):
        out, factors = predict(train, test, args.quantile)
        out["split"], out["held_out"] = split, held_out
        predictions.append(out)
        summary.append({"split": split, "held_out": held_out, **metrics(out),
                        **{f"alpha_{k}": round(v, 3) for k, v in sorted(factors.items())}})

    for network in sorted(rows["network"].unique()):
        record("lono", network, rows[rows["network"] != network], rows[rows["network"] == network])
    if (rows["platform"] == 1).any() and (rows["platform"] != 1).any():
        record("platform", "2,3", rows[rows["platform"] == 1], rows[rows["platform"] != 1])
    record("in-sample", "-", rows, rows)
    if args.calibrate_from:
        record("cross", os.path.basename(os.path.normpath(args.calibrate_from)), load(args.calibrate_from), rows)

    every = pd.concat(predictions)
    every.to_csv(os.path.join(args.campaign, "calibration_predictions.csv"), index=False)
    # per configuration (model x platform) and split: the reviewers' maximum and median errors, and the network's
    every["error"] = (every["predicted"] - every["measured"]) / every["measured"]
    per_configuration = every.groupby(["split", "held_out", "model", "platform", "hardware"]).agg(
        layers=("error", "size"), median_error=("error", "median"), worst_underestimate=("error", "min"),
        largest_overestimate=("error", "max"), max_abs_error=("error", lambda e: e.abs().max()),
        predicted_total=("predicted", "sum"), measured_total=("measured", "sum")).reset_index()
    per_configuration["network_error"] = (per_configuration["predicted_total"] - per_configuration["measured_total"]) \
        / per_configuration["measured_total"]
    per_configuration.to_csv(os.path.join(args.campaign, "calibration_per_configuration.csv"), index=False)
    table = pd.DataFrame(summary)
    table.to_csv(os.path.join(args.campaign, "calibration_summary.csv"), index=False)
    lono = pd.concat([p for p in predictions if (p["split"] == "lono").all()])
    print(f"{len(rows)} layers, {rows.groupby(['model', 'platform']).ngroups} configurations, quantile {args.quantile}")
    columns = ["split", "held_out", "layers", "coverage", "median_margin", "worst_margin", "network_coverage",
               "network_median_margin", "network_worst_margin"]
    print(table[columns].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print("lono, every network held out once:", {k: round(v, 3) for k, v in metrics(lono).items()})


if __name__ == "__main__":
    main()
