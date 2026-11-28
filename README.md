# UAV-Res

Variability-guided resolution-aware robustness of UAV small-object detection.

Seven existing YOLOv8/YOLO11/YOLO26 and external LEAF-YOLO-N checkpoints define
13 inference settings. The study covers 117 degraded cells, 13 original CLEAN
controls, eight blur/noise component controls and two paired source-resolution
controls on VisDrone2019-DET. Detector training is outside this workflow.

UVL/FlamaPy validates and samples the admitted experiment space. Performance surrogates
are fitted only to measured fit-group AP. Grouped holdouts, paired dataset-AP
bootstrap, effective-pixel recall and offline budget scenarios support analysis.

## Rebuild figures

```bash
python -m pip install -r code/requirements_figures.txt
python -B code/make_figures.py
python -B code/build_briefing.py
```

Committed numerical data is sufficient: no weights, dataset download or CUDA.
Advisor tables, AP/tiny top tens, original CLEAN baselines and fit-selected
retrospective decisions are rebuilt into `reports/briefing/`. Thresholds are
nested admission rules; held-out results do not guide configuration selection.
For a local Chinese Word report, install `code/requirements_report.txt` and run
`python code/build_briefing_docx.py --out <new-local-report.docx>`.
Figures appear in `reports/figures/`. The **Make figures** push workflow also
builds them. Manual dispatch requires that workflow on the default branch.

## Reproduce experiments

Use an isolated Python 3.11 environment (`../.venv/` locally), registered weight
SHA256 values and the native dataset. See [the experiment entry](experiments/exp02_resolution_robustness/).
The pipeline preserves complete predictions locally, verifies completed cells,
and keeps failed attempts. A logged geometry amendment preserves/counts finite
inverted raw boxes while retaining every image and GT for evaluation.

## Data and interpretation

[Reports](reports/) contain complete compact measurements, source/configuration
hashes, bootstrap draws, grouped metrics and acquisition sequences. Large raw
predictions, trusted matching caches, images and weights remain local and are
indexed by size and SHA256. Historical imports are labeled separately.

Metrics use a custom native10 COCO-style ignore-union protocol with dense cap3000
and train-fitted relative size bins. External training/source differences,
prior validation-set model selection, unverified filename-prefix scene groups
and one sequential laptop hardware run limit generalization. Recommendations
use an offline known-condition catalog; per-image adaptive routing is untested.

Code and UVL models stay in `code/`; Chinese reports and paper drafts stay outside
Git in the local project's `datasets/reportcn/` directory.
