# UAV-Res

Resolution-aware robustness of small-object detection in degraded UAV imagery.

Paper: Variability-Guided Resolution-Aware Configuration Modeling for Robust UAV
Small-Object Detection under Compound Degradations.

Existing YOLOv8/YOLO11/YOLO26 checkpoints and external LEAF-YOLO-N are registered
separately. A two-image clean engineering smoke has completed; the full matrix,
performance predictor and configuration recommendations remain pending.

FlamaPy/UVL supports configuration modeling and experiment sampling.
Any performance predictor would need to be fitted to measured results.

- [Research plan](docs/research_plan_cn.md) · [Introduction](docs/introduction_draft_cn.md)
- [Methodology](docs/methodology.md) · [Related work](docs/related_work.md)
- [Two-week schedule](docs/two_week_schedule.md) · [Feature models](feature_models/constraints.md)
- [Progress report](reports/01_startup_cn.md)

Local runtime: `../.venv/`. From this repository in PowerShell:

```powershell
& ../.venv/Scripts/python.exe -B code/check_feature_models.py
& ../.venv/Scripts/python.exe -B -m unittest discover -s code/legacy -p 'new_test_*.py' -v
& ../.venv/Scripts/python.exe -B code/pilot.py
```

The pilot defaults to dry run. Explicit `--run` is limited to two clean images,
three internal checkpoints and 640/960/1280, FP32 batch1. It does not train.
Full execution awaits a frozen 117-cell definition and evaluation admission.
Raw data, weights and full runs stay outside Git under the local project root.
