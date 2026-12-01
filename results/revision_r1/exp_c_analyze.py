"""Exp C (revision R1): measured time-to-ready under throttling vs the analytic estimate.

analytic = RTT + 8*B/R + client_total_ms (unthrottled browser median from results/main).
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402

raw = pd.read_csv(HERE / "expC_network_timings_raw.csv")
KEY = ["profile", "sequence_id", "representation", "compression"]
g = raw.groupby(KEY)
cell = g.agg(payload_bytes=("payload_bytes", "first"), n_runs=("total_ms", "size"),
             measured_ms=("total_ms", "median"), measured_fetch_ms=("fetch_ms", "median"),
             measured_parse_ms=("parse_ms", "median")).reset_index()
cell["measured_iqr_ms"] = g.total_ms.agg(lambda x: x.quantile(.75) - x.quantile(.25)).values
br = pd.read_csv(ROOT / "results" / "main" / "summary_browser.csv")[
    ["sequence_id", "representation", "compression", "client_total_ms"]]
cell = cell.merge(br, on=["sequence_id", "representation", "compression"], how="left")
prof = pd.DataFrame([{"profile": k, "mbps": v["mbps"], "rtt_ms": v["rtt_ms"]}
                     for k, v in config.NETWORK_PROFILES.items()])
cell = cell.merge(prof, on="profile")
cell["analytic_transfer_ms"] = cell.rtt_ms + cell.payload_bytes * 8 / (cell.mbps * 1e6) * 1000
cell["analytic_ms"] = cell.analytic_transfer_ms + cell.client_total_ms
cell["measured_minus_analytic_ms"] = cell.measured_ms - cell.analytic_ms
cell["measured_over_analytic"] = cell.measured_ms / cell.analytic_ms
cell.to_csv(HERE / "expC_per_clip_config.csv", index=False, float_format="%.4f")

q1 = lambda x: x.quantile(.25)  # noqa: E731
q3 = lambda x: x.quantile(.75)  # noqa: E731
s = cell.groupby(["profile", "representation", "compression"]).agg(
    clips=("sequence_id", "nunique"), runs_per_cell=("n_runs", "median"),
    payload_bytes_median=("payload_bytes", "median"),
    measured_median_ms=("measured_ms", "median"), measured_q1_ms=("measured_ms", q1),
    measured_q3_ms=("measured_ms", q3), within_cell_iqr_median_ms=("measured_iqr_ms", "median"),
    analytic_median_ms=("analytic_ms", "median"), analytic_q1_ms=("analytic_ms", q1),
    analytic_q3_ms=("analytic_ms", q3),
    diff_median_ms=("measured_minus_analytic_ms", "median"),
    ratio_median=("measured_over_analytic", "median"),
    ratio_min=("measured_over_analytic", "min"), ratio_max=("measured_over_analytic", "max"),
).reset_index()
po = {k: i for i, k in enumerate(config.NETWORK_PROFILES)}
ro = {"json": 0, "protobuf": 1, "qd_protobuf": 2}
co = {"none": 0, "gzip": 1, "brotli": 2}
s["_o"] = s.profile.map(po) * 9 + s.representation.map(ro) * 3 + s.compression.map(co)
s = s.sort_values("_o").drop(columns="_o")
s["rank_measured"] = s.groupby("profile").measured_median_ms.rank().astype(int)
s["rank_analytic"] = s.groupby("profile").analytic_median_ms.rank().astype(int)
s.to_csv(HERE / "expC_summary.csv", index=False, float_format="%.1f")
print(s.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
