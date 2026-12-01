"""Pipeline tests: python tests/test_pipeline.py (or pytest tests)."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analyze  # noqa: E402
import canonical  # noqa: E402
import codecs_sk as C  # noqa: E402
import config  # noqa: E402
from make_synthetic import synth  # noqa: E402
from pb_schema import SCHEMA  # noqa: E402

PB_TYPES = {13: "uint32", 8: "bool", 2: "float", 9: "string", 1: "double", 17: "sint32", 11: "Frame"}


def test_schema_matches_proto_file():
    text = (ROOT / "proto" / "skeleton.proto").read_text()
    for name, fields in SCHEMA.items():
        body = re.search(rf"message\s+{name}\s*\{{([^}}]*)\}}", text).group(1)
        parsed = set()
        for line in body.splitlines():
            m = re.match(r"\s*(repeated\s+)?(\w+)\s+(\w+)\s*=\s*(\d+)", re.sub(r"//.*", "", line))
            if m:
                parsed.add((m.group(3), int(m.group(4)), m.group(2), bool(m.group(1))))
        expected = {(n, num, PB_TYPES[t], lab == 3) for n, num, t, lab, _ in fields}
        assert parsed == expected, (name, parsed ^ expected)


def test_roundtrip_all_configs():
    seq = synth("T", 3, seed=1, missing_rate=0.1)
    seq["detected"][0] = True
    seq["values"][0, 0, 0] = np.float32(-7.123456)
    seq = canonical.make_canonical(seq["sequence_id"], 29.97, seq["frame_id"], seq["timestamp_ms"],
                                   seq["detected"], seq["values"])
    for rep, (enc, dec) in C.SERIALIZERS.items():
        raw = enc(seq)
        for comp in config.COMPRESSIONS:
            back = dec(C.decompress(C.compress(raw, comp), comp))
            ok, err = canonical.compare(seq, back, C.tolerance(rep))
            assert ok, (rep, comp, err)
            if rep != "qd_protobuf":
                assert err == 0.0


def test_posthoc_runs_with_enough_sequences():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(10):
        for i, rep in enumerate(config.REPRESENTATIONS):
            for j, comp in enumerate(config.COMPRESSIONS):
                rows.append({"sequence_id": f"S{s}", "representation": rep, "compression": comp,
                             "m": 10 * i + j + rng.normal(0, 0.1)})
    res, ph = analyze.friedman_and_posthoc(pd.DataFrame(rows), "m", "m")
    assert res["p_value"] < 0.001 and len(ph) == 36 and (ph["p_holm"] >= ph["p_raw"]).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
