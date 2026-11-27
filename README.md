# UAV-Res

Resolution-aware robustness of small-object detection in degraded UAV imagery.

Paper: Variability-Guided Resolution-Aware Configuration Modeling for Robust UAV
Small-Object Detection under Compound Degradations.

Existing YOLOv8/YOLO11/YOLO26 checkpoints and external LEAF-YOLO-N are registered
separately. A two-image clean engineering smoke has completed; the full matrix,
performance predictor and configuration recommendations remain pending.

FlamaPy/UVL supports configuration modeling and experiment sampling.
Any performance predictor would need to be fitted to measured results.

Repository: shared code and [UVL models](code/feature_models/),
[experiments](experiments/) and [compact results](reports/).
Research drafts, methodological notes and Chinese reports stay outside Git in
the local project's `datasets/reportcn/` directory.

Local runtime: `../.venv/`. From this repository in PowerShell:

```powershell
& ../.venv/Scripts/python.exe -B code/check_feature_models.py
& ../.venv/Scripts/python.exe -B -m unittest discover -s code/legacy -p 'new_test_*.py' -v
& ../.venv/Scripts/python.exe -B code/pilot.py
```

The pilot defaults to dry run. Explicit `--run` is limited to two clean images,
three internal checkpoints and 640/960/1280, FP32 batch1. It does not train.
The rerun design is 117 degraded cells plus 13 original CLEAN controls.
Training size and inference size remain distinct. Protocol admission is pending;
historical values do not count as completed new experiments.
Raw data, weights and full runs stay outside Git under the local project root.

## Rebuild figures from GitHub data

```bash
python -m pip install -r code/requirements_figures.txt
python -B code/make_figures.py
```

This creates six numeric figures in `reports/figures/` using committed data only.
It needs no weights, VisDrone download, CUDA or local E-drive paths. The GitHub
Actions **Make figures** workflow runs the same command and uploads a `figures`
artifact. Use **Actions → Make figures → Run workflow** for a manual run.

[All compact result data](reports/) includes full imported historical tables,
source evidence, the 130-cell rerun inventory, and all 18 smoke predictions/timings.
Historical figures are explicitly labeled; paper results will be revised after
the new experiments. Large local evidence is listed by logical path, size and SHA.
