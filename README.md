# skeleton-web-delivery

Code for the paper *Compact Web Delivery of 3D Dance Skeleton Data for Intangible Cultural
Heritage: Serialization, Compression, and Quantization Trade-offs*.

MediaPipe 3D pose sequences (33 landmarks, x/y/z/visibility per frame) are encoded in three
representations and three compression modes (9 configurations) and timed on the server side
(Python) and in the browser (headless Chromium).

| Representation | Encoding | Fidelity |
|---|---|---|
| `json` | text, same logical schema as Protobuf | lossless |
| `protobuf` | packed float32 | lossless |
| `qd_protobuf` | 0.1 mm fixed-point, inter-frame delta, zigzag `sint32` | max error 0.05 mm |

Compression: none, gzip (level 9), brotli (quality 11). Parameters are in `src/config.py`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd web && npm install && npx playwright install --with-deps chromium && cd ..
python tests/test_pipeline.py
```

The MediaPipe model is downloaded from the URL in `src/config.py`.

## Running

```bash
python src/extract_pose.py data/videos/*.mp4 --overlay        # -> data/skeleton/*.npz
python src/run_python_bench.py --input data/skeleton --tag main
(cd web && node run_browser_bench.mjs --tag main)
python src/analyze.py --tag main                              # -> results/main/summary_*.csv, stats_*.csv
```

`src/make_synthetic.py` generates synthetic sequences for a quick check without video
(`--tag smoke`). Benchmarks were run under WSL2 on the Linux filesystem; `results/*.sh` are the
scripts used for the reported runs.

Network transfer times in `summary_network_estimates.csv` are analytic estimates
(RTT + bytes x 8 / bandwidth).

## Revision analyses (`results/revision_r1/`)

- `exp_a_quant.py`: quantization step sweep and Q/D ablation
- `exp_b_face.py`: face vs body landmark stability, body-only payload
- `run_network_bench.mjs`, `exp_c_analyze.py`: time-to-ready under CDP network emulation
- `ookla_id.py`: Ookla Speedtest statistics for Indonesia (input files not included, see header)

## Results

`results/main`, `results/main_rot0` and `results/scale` hold the raw per-run timings
(`python_timings_raw.csv`, `browser_timings_raw.csv`), payload sizes, verification results and
the summary and statistics tables. `results/revision_r1` holds the per-clip and summary tables of
the revision analyses.

## Data availability

The source videos are not shared. Skeleton sequences and encoded payloads are available from the
corresponding author on reasonable request.

## License

MIT
