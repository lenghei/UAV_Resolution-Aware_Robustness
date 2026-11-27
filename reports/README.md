# Result data

`measured_run.json` identifies the current core measurements and source amendments.
The rerun design is 117 degraded cells + 13 original CLEAN controls. Ten separate
component/source-resolution controls are in `component_*` files.

- `measured_summary.csv`, `measured_metrics.csv.gz`, and `measured_source_metrics.json.gz`: complete core metrics.
- `measured_measurements.csv.gz`: all per-image timing, memory, geometry and output counts.
- `measured_frozen_data.json.gz`: memberships, roles, exact size-bin endpoints, seeds and pixel hashes.
- `paired_*`, `absolute_*`, bootstrap indices and `failure_regions.csv`: paired uncertainty and finite-grid sensitivity scenarios.
- `grouped_metrics.csv.gz`, `sampling_*`, `query_sequences.csv.gz`, and `surrogate_holdout.csv`: measured labels and retrospective sampling comparisons.
- `configuration_scenarios.csv`: fit-only offline selection, evaluated on held-out image groups.
- `component_*` and `pixel_*`: explanatory controls and data-fitted effective-pixel recall.
- `measured_large_artifacts.json`: local raw prediction/cache references, sizes and SHA256.
- `measured_executed_sources.json.gz` and `measured_source_amendments.json.gz`: exact executed source bytes, including the audited geometry amendment.
- `workflow_completion.json` and `workflow_executed_sources.json.gz`: analysis commands, source hashes and exact source bytes before Git line-ending normalization.

AP/AR/recall values use fractions in [0,1]. Effects use AP fractions; figures
multiply by 100 for percentage points. Historical imports explicitly named
`legacy_*` retain their original units and are never counted as new measurements.
Engineering smoke, both formal pilots, cap sensitivity, and failed attempts are
preserved separately. Finite inverted raw predictions are retained and counted;
positive-area conversion controls matching without dropping images or GT.

Run `python code/make_figures.py` from the repository root to rebuild figures.
Only public numerical data, NumPy and Matplotlib are required. Catalog hashes
preserve exact evidence bytes across Windows and Linux. Original images, weights,
full predictions and trusted matching caches remain outside Git.
