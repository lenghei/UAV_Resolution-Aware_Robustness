# 01 环境迁移与资产审计

本项目来源为用户指定的旧m1w3目录。原始目录只读，复制后的源码和权重逐文件SHA256一致。新项目主环境统一为外层 `.venv/`，公开Git根仍为 `main/`。

## 已完成

- 原 `.venv` 的miniconda基础解释器失效；使用可运行的 `.venv1` Python 3.11.9重建新环境，并复制其依赖。FlamaPy FM/SAT 2.6.0和缺失解析依赖复制到新环境，未覆盖共享包；pytest仅在新环境安装8.3.5。PyTorch=2.6.0+cu124、Ultralytics=8.4.61，pip check通过。
- 13个候选权重已复制并核对hash：YOLOv8/11/26的n/s、预训练/微调，以及外部LEAF-N。相邻训练参数中的imgsz、seed、epoch预算与选中best轮次分别处理；缺失信息保留unknown。公开索引见[检查点清单](../experiments/exp01_asset_audit/checkpoints.json)。
- 已复制必要的原生标注/COCO/bootstrap/预测接口及测试代码，完整原始版本保存在外层research_archive。训练脚本和旧论文指标未作为当前实验代码/结果。
- VisDrone val有548张图、40169行原生标注，图像/原生标注成员配对与格式/范围检查无异常。所有行含ignore/others均保留；这不是独立测试准入，也不是目标GT有效数。源图/标签hash与本机路径保存在外层manifest。
- FM_ENV解析、SAT、计数通过：9个合法配置；FM_DET抽象家族×推理尺寸：12个配置。各自t=2采样分别9和12，独立有符号二元覆盖分别93/93、155/155。此小空间pairwise没有减少配置数，更不代表联合模型跨因素覆盖。
- 自动化测试20项通过，包含COCO重采样复算、类映射/忽略策略、尺寸padding和分组bootstrap等；依赖检查通过。测试只证明工程功能，不证明论文统计协议已冻结。

## 命令与证据

从main运行，解释器均为 `../.venv/Scripts/python.exe -B`：

```text
code/asset_audit.py --source <user_m1w3_source> --project <uavesolution>
code/check_feature_models.py
code/dataset_manifest.py --split-root <native_visdrone_val> --out <private_manifest>
-m pytest code/test_analysis.py code/legacy/new_test_ieee_protocol.py code/legacy/new_test_coco_statistics.py code/legacy/new_test_ieee_predictor.py -q -p no:cacheprovider
```

复制清单：外层 `datasets/research_archive/m1w3_import_20261127T122256053026Z/copy_manifest.json`；后续补齐源码身份、环境和FM结果：`datasets/local_runs/checks/startup_verification/`。本机路径与完整清单不进入Git。源代码可能有本机补丁，包版本号不能替代源码hash。

## 未完成与限制

117配置定义尚待确认；13种权重×9条件只是可能解释，三个推理尺寸会改变数量，不能自动填为117。原始退化随机性/JPEG编码、train尺度分箱、group/exposure清单和新评估口径尚未冻结。复制代码包含旧固定分箱和COCO忽略区域约定，必须在新协议中改造，不能当官方VisDrone分数。LEAF旧配置所指实现目录不存在，因此其权重虽在，新路径兼容性尚未通过。

完整矩阵、等预算采样对照、实测代理、外部推理及配置推荐尚未运行。不训练模型，不将旧研究结果补入本项目。
