# Data and figures

| File | Content and status |
| --- | --- |
| `core_matrix.csv` | 117 degraded cells + 13 CLEAN controls. All are planned reruns; historical availability is a separate field. |
| `legacy_metrics.csv.gz` | All 18,895 supplied provenance rows, with private paths removed. Reported historical data, not new measurements. |
| `legacy_source_results.json.gz` | Complete found compact JSON/CSV source artifacts, not just selected paper numbers. |
| `legacy_artifacts.json` | 540 referenced source artifacts; 539 found and hashed. The missing item is a historical published-results table. |
| `large_artifacts.json` | 680 local prediction/cache files with logical locations, sizes and SHA256. Source media, weights and large caches stay local. |
| `smoke_predictions.jsonl.gz` | All 18 engineering-smoke prediction records. |
| `smoke_measurements.csv` / `smoke_run.json` | Per-image timing/memory, configuration, inputs and checkpoint hashes for the smoke. |
| `feature_model_validation.json` | Actual UVL/SAT/count/signed-pair coverage results, configurations and samples. |
| `result_catalog.json` | File identities and completeness counters. 6,240 historical size AP/AR values agree with their source JSON; this is not raw-prediction replay. |
| `figures/` | Six generated numeric figures and their input/code hash manifest. |

Run `python -B code/make_figures.py` from the repository root. Standard Python,
NumPy and Matplotlib suffice. Historical images/qualitative panels in the old
manuscript are local assets; they are not claimed to be generated without data.

Future measured runs must publish all compact configuration, metric, per-image
timing/memory and uncertainty tables, prediction references and failure status.
Unmeasured cells stay empty. Publish small scored predictions compressed; index
larger evidence with hashes and storage instructions instead of dropping it.
Never combine internal native10, pretrained common6 and external LEAF tracks.
