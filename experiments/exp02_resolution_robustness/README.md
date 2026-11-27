# EXP02: resolution and compound degradation

Re-evaluate all seven registered checkpoints without detector training. Original
CLEAN is separate from JPEG-reencoded S1T1. The 117 degraded cells and 13 controls
share one newly materialized corruption dataset. Historical values stay separate.

Run the local preparation, then formal pilot, then core in that order:

```powershell
& ../.venv/Scripts/python.exe -B code/prepare_experiment.py
& ../.venv/Scripts/python.exe -B code/run_experiment.py --frozen <new-data-run>/frozen.json --phase pilot
& ../.venv/Scripts/python.exe -B code/run_experiment.py --frozen <new-data-run>/frozen.json --phase core --pilot-receipt <pilot-run>/receipt_<timestamp>.json
```

An explicit `--resume <run>` verifies the configuration, executed source hashes
and every completed output hash. Partial attempts are preserved. Never use an
old paper result as a completed cell. Laptop AC power, thermal, disk, runtime
and output-size gates stop the run rather than changing scientific settings.

`config.json` freezes the primary comparisons before the full matrix. The pilot
uses development groups only. All conditions from an original image share one
role. Prefix groups are conservative unverified proxies; the validation split
is not an independent blind test. Data-driven bins use eligible native train GT,
including the same documented ignore policy. Invalid zero-area rows are listed.

Local runs preserve compressed native-coordinate predictions, per-image times,
GPU telemetry, full size/class metrics, commands, hashes, code snapshots and
completion/failure receipts. Public exports contain compact complete numerical
data; large predictions, source data and weights remain local with hashes.

LEAF uses author-source blobs checked against GitHub IDs. Its original fused
network and letterbox are retained; FP32, multi-label NMS, .001/.7 and cap3000
are explicit evaluation changes. Published LEAF scores/latency are not comparable
directly. The local checkpoint loads successfully, but its exact download and
training lineage remain incompletely documented.

After the core completes, `code/finish_experiment.py` runs the ten controls,
grouped AP, paired bootstrap, sampling comparisons, pixel recall and a new staged
export sequentially. Supply `--core`, `--frozen`, `--pilot`, `--cap-check` and
`--parity`. `--components <completed-controls>` reuses verified controls;
`--workers 3` limits cache memory on the observed 32 GiB laptop.
The public report generator is `code/write_report_cn.py --data <export> --out
<new-local-report.md>`. It does not modify the paper.
