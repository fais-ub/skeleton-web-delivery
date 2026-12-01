"""Descriptive summaries, transfer-time estimates and statistical tests.

    python src/analyze.py --tag main

The unit of analysis is the sequence: the 30 runs only give a stable median per
sequence x configuration and are not treated as independent samples.
"""
from __future__ import annotations

import argparse
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import config

KEY = ["sequence_id", "representation", "compression"]


def q1(x):
    return x.quantile(0.25)


def q3(x):
    return x.quantile(0.75)


def python_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Median and IQR per operation, plus encode/decode totals in ms."""
    raw = raw.assign(ms=raw["ns"] / 1e6)
    per_op = raw.groupby(KEY + ["operation"])["ms"].agg(median="median", q1=q1, q3=q3).reset_index()
    per_op["iqr"] = per_op["q3"] - per_op["q1"]

    med = per_op.pivot_table(index=["sequence_id", "representation"], columns=["compression", "operation"],
                             values="median")
    rows = []
    for (sid, rep), r in med.iterrows():
        ser, des = r[("none", "serialize")], r[("none", "deserialize")]
        for comp in config.COMPRESSIONS:
            c = 0.0 if comp == "none" else r[(comp, "compress")]
            d = 0.0 if comp == "none" else r[(comp, "decompress")]
            rows.append({"sequence_id": sid, "representation": rep, "compression": comp,
                         "serialize_ms": ser, "compress_ms": c, "decompress_ms": d, "deserialize_ms": des,
                         # operations are timed separately; totals are sums of medians
                         "encode_total_ms": ser + c, "decode_total_ms": d + des})
    return per_op, pd.DataFrame(rows)


def browser_summary(raw: pd.DataFrame) -> pd.DataFrame:
    g = raw.groupby(KEY)
    out = g.agg(fetch_decode_ms=("fetch_ms", "median"), parse_ms=("parse_ms", "median"),
                client_total_ms=("total_ms", "median")).reset_index()
    iqr = g["total_ms"].agg(lambda x: x.quantile(0.75) - x.quantile(0.25)).rename("client_total_iqr_ms")
    return out.merge(iqr.reset_index(), on=KEY)


def network_estimates(sizes: pd.DataFrame, client: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    for _, r in sizes.iterrows():
        for name, p in config.NETWORK_PROFILES.items():
            transfer = p["rtt_ms"] + r["payload_bytes"] * 8 / (p["mbps"] * 1e6) * 1000
            rows.append({**{k: r[k] for k in KEY}, "profile": name, "payload_bytes": r["payload_bytes"],
                         "est_transfer_ms": transfer})
    df = pd.DataFrame(rows)
    if client is not None:
        df = df.merge(client[KEY + ["parse_ms", "client_total_ms"]], on=KEY, how="left")
        df["est_time_to_ready_ms"] = df["est_transfer_ms"] + df["client_total_ms"]
    return df


def friedman_and_posthoc(df: pd.DataFrame, metric: str, label: str):
    """Friedman test (blocks = sequences) and pairwise Wilcoxon with Holm correction."""
    df = df.assign(config=df["representation"] + "+" + df["compression"])
    wide = df.pivot_table(index="sequence_id", columns="config", values=metric).dropna()
    n, k = wide.shape
    res = {"metric": label, "n_sequences": n, "k_configs": k}
    if n < 3:
        res["note"] = "n<3: tests not run, report descriptives only"
        return res, pd.DataFrame()
    chi2, p = stats.friedmanchisquare(*[wide[c].values for c in wide.columns])
    res.update({"friedman_chi2": chi2, "p_value": p, "kendalls_W": chi2 / (n * (k - 1))})
    if n < 6:
        res["note"] = "n<6: two-sided Wilcoxon cannot reach p<0.05; post-hoc skipped"
        return res, pd.DataFrame()
    pairs = []
    for a, b in itertools.combinations(wide.columns, 2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = stats.wilcoxon(wide[a], wide[b], zero_method="wilcox")
        diff = (wide[a] - wide[b]).median()
        pairs.append({"metric": label, "a": a, "b": b, "W": w.statistic, "p_raw": w.pvalue,
                      "median_diff_a_minus_b": diff})
    ph = pd.DataFrame(pairs).sort_values("p_raw").reset_index(drop=True)
    m = len(ph)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * ph["p_raw"].values))
    ph["p_holm"] = adj
    ph["significant_0.05"] = ph["p_holm"] < 0.05
    return res, ph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    d = config.RESULTS_DIR / args.tag

    sizes = pd.read_csv(d / "sizes.csv")
    per_op, py = python_summary(pd.read_csv(d / "python_timings_raw.csv"))
    per_op.to_csv(d / "summary_python_per_operation.csv", index=False)

    client = None
    bpath = d / "browser_timings_raw.csv"
    if bpath.exists():
        client = browser_summary(pd.read_csv(bpath))
        client.to_csv(d / "summary_browser.csv", index=False)
    else:
        print("(browser_timings_raw.csv not found; run the browser benchmark for client metrics)")

    combined = sizes.merge(py, on=KEY)
    if client is not None:
        combined = combined.merge(client, on=KEY, how="left")
    combined.to_csv(d / "summary_per_sequence.csv", index=False)

    num = [c for c in combined.columns if c.endswith("_ms") or c in
           ("payload_bytes", "bytes_per_frame", "compression_ratio", "reduction_vs_json_pct")]
    overall = combined.groupby(["representation", "compression"])[num].median().reset_index()
    overall.to_csv(d / "summary_overall.csv", index=False)

    net = network_estimates(sizes, client)
    net.to_csv(d / "summary_network_estimates.csv", index=False)

    metrics = [("payload_bytes", "payload size"), ("encode_total_ms", "encode total (python)"),
               ("decode_total_ms", "decode total (python)")]
    if client is not None:
        metrics.append(("client_total_ms", "client fetch+decode (browser)"))
    tests, posthocs = [], []
    for col, label in metrics:
        r, ph = friedman_and_posthoc(combined, col, label)
        tests.append(r)
        posthocs.append(ph)
    pd.DataFrame(tests).to_csv(d / "stats_friedman.csv", index=False)
    pd.concat(posthocs).to_csv(d / "stats_posthoc_wilcoxon_holm.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        cols = ["representation", "compression", "payload_bytes", "reduction_vs_json_pct",
                "encode_total_ms", "decode_total_ms"] + (["client_total_ms"] if client is not None else [])
        print(overall[cols].round(2).to_string(index=False))
        print()
        print(pd.DataFrame(tests).round(4).to_string(index=False))
    print(f"\nSaved to {d}")


if __name__ == "__main__":
    main()
