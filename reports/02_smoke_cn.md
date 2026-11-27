# 02 clean小样本推理试跑

状态：已完成工程smoke；不作为AP、独立泛化或稳定时延基准。

RTX 4060 Laptop GPU，实际查询显存8585216000字节。三枚内部微调s权重（YOLOv8s、YOLO11s、YOLO26s），640/960/1280，FP32、batch1，2张原始1920×1080图，共18次保存预测；每个模型/尺寸另有1次warmup。加载时逐一验证十类顺序及本地权重SHA，YOLO26显式end2end=false。未训练，也未运行LEAF或退化矩阵。

运行命令（从main）：

```powershell
& ../.venv/Scripts/python.exe -B code/pilot.py --run
```

RunID：`20261127T122411283742Z`，外层 `datasets/local_runs/exp02_clean_smoke/<RunID>/` 保留inputs、原生标注副本、predictions.jsonl、manifest.json和实际执行代码快照。manifest含argv、配置hash、权重hash、源图/标签hash、CUDA同步计时及显存。没有重复或覆盖旧run。

公开[计时表](smoke_metrics.csv)、[来源hash](smoke_provenance.json)及下图来自该run。时间是内存图像进入predict到坐标/NMS输出的墙钟，排除磁盘解码、加载和warmup；保留框架forward分项。两图均可能属于相关场景，不能视作独立统计样本。每格仅两次测量，不报告稳定p95、吞吐上限或显著性。TGP/热状态未测量，后续需正式计时协议。

![Engineering smoke timing](smoke_timing.png)

制图命令为 `python -B code/summarize_smoke.py --run <private_run_store>/<RunID>`。输入manifest/预测、表格、图和脚本SHA写入smoke_provenance.json。

首次运行时Ultralytics设置目录尚未建立，框架在调用工作目录生成了设置。配置记录已保留在本项目私有cache；当前pilot源码增加提前创建配置目录的修复，执行时源码快照按manifest hash复核保存。该路径修复未改变已保存预测，也未为此重复运行GPU。

下一步先确认117矩阵口径、原始退化实现和正式评估/分组协议，再测真实成本与确认范围。不能由本次smoke声称任何精度提升。
