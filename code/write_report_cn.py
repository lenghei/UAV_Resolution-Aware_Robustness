"""Write a concise Chinese evidence report from the published numeric tables."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    data=a.data.resolve();summary=rows(data/'measured_summary.csv');controls=rows(data/'component_summary.csv')
    effects=rows(data/'paired_effects.csv');trials=rows(data/'sampling_trials.csv')
    run=json.loads((data/'measured_run.json').read_text());groups=json.loads((data/'group_roles.json').read_text())
    design=json.loads((data/'sampling_design.json').read_text());scenarios=rows(data/'configuration_scenarios.csv')
    with gzip.open(data/'measured_frozen_data.json.gz','rt',encoding='utf-8') as f:frozen=json.load(f)
    get=lambda m,s,c:next(r for r in summary if r['model']==m and int(r['inference_size'])==s and r['condition']==c)
    lines=['# 06 UAV-Res 本轮实验结果与论文依据','',
        '## 1 完成情况','',
        '七枚权重、13种推理设置：117格退化与13格原始CLEAN均完成，每格548图；另完成8格模糊/噪声分解和2格同图源分辨率对照。核心加补充共76,720张次有效推理。没有训练新检测器。旧结果单列历史资料，不计作本轮结果。','',
        f'训练标注拟合的原生sqrt面积四分位点约为'+ '、'.join(f'{x:.3f}' for x in frozen['quartiles']['sqrt_area_pixels'])+'像素；分箱实际使用冻结文件中的原生面积端点，不能用显示舍入值重新分箱，也不作为通用像素阈值。',
        f'有效train GT共{frozen["quartiles"]["eligible_train_objects"]:,}个。原始三条零高度标注保留并列出，拟合时排除。','',
        '图像组角色：'+ '；'.join(f'{k} {v["images"]}图/{v["filename_prefix_groups"]}个前缀组' for k,v in groups['roles'].items())+'。前缀是保守代理，未经核实为真实场景身份。','',
        '## 2 分辨率收益与退化交互','',
        '下表AP为本轮自定义native10 COCO风格AP50:95百分数，固定FP32、batch1、conf=.001、NMS IoU=.7及dense3000上限。','',
        '| 固定检查点 | CLEAN 640 | CLEAN 960 | CLEAN 1280 | CLEAN增益1280−640 | S3T3增益1280−640 |',
        '|---|---:|---:|---:|---:|---:|']
    for model in ['yolov8s_finetuned','yolo11s_finetuned','yolo26s_finetuned']:
        clean=[float(get(model,s,'CLEAN')['ap50_95']) for s in [640,960,1280]]
        stress=float(get(model,1280,'S3T3')['ap50_95'])-float(get(model,640,'S3T3')['ap50_95'])
        lines.append(f'| {model.replace("_finetuned","")} | '+ ' | '.join(f'{v*100:.2f}' for v in clean)+f' | {(clean[2]-clean[0])*100:+.2f} pp | {stress*100:+.2f} pp |')
    labels={'clean_resolution_gain':'CLEAN分辨率收益','stress_resolution_gain':'S3T3分辨率收益','resolution_gain_change':'收益变化：S3T3减CLEAN','S_by_T_interaction_1280':'1280下S×T差中差'}
    lines+=['','YOLO26s预先指定的主要估计如下。两种重采样都按原图配对重算全局AP；每种2000次，不平均每图AP。表中区间为边际95%区间，没有声称整组多重校正后的显著性。','',
        '| all尺度主要效应 | 点估计 | 图像bootstrap 95%区间 | 前缀组bootstrap 95%区间 |','|---|---:|---:|---:|']
    for contrast,label in labels.items():
        im=next(r for r in effects if r['unit']=='image' and r['size']=='all' and r['contrast']==contrast)
        cluster=next(r for r in effects if r['unit']=='filename_prefix_proxy' and r['size']=='all' and r['contrast']==contrast)
        ci=lambda r:f'[{float(r["ci_low"])*100:+.2f}, {float(r["ci_high"])*100:+.2f}]'
        lines.append(f'| {label} | {float(im["delta_ap"])*100:+.2f} pp | {ci(im)} | {ci(cluster)} |')
    lines+=['','完整tiny结果、全部抽样值和抽样图像索引均已保存。不能把本数据中的失效区域推广成所有无人机任务的固定像素边界。',
        'S×T差中差为正时，表示该AP尺度上的组合下降小于简单加性下降，不支持将其写成“退化协同放大”；AP地板效应也是可能解释，不能仅凭差中差确定成像机制。','',
        '## 3 最小解释性对照','',
        '| YOLO26s输入 | 原始CLEAN AP | 源图减半后AP | 差值 |','|---|---:|---:|---:|']
    for size in [640,1280]:
        base=float(get('yolo26s_finetuned',size,'CLEAN')['ap50_95'])
        half=float(next(r for r in controls if r['condition']=='SOURCE_HALF' and int(r['inference_size'])==size)['ap50_95'])
        lines.append(f'| {size} | {base*100:.2f} | {half*100:.2f} | {(half-base)*100:+.2f} pp |')
    lines+=['','源图减半使用INTER_AREA并以无损PNG保存；恢复到原生GT坐标评估。该干预也改变插值链，不解释为真实飞行高度因果。模糊/噪声分解全部使用原T3的相同核种子与噪声种子，完整分解表见component_effects.csv；这些补充结果是探索性点估计，没有额外显著性声称。','',
        '| 组分对照 | 1280相对640的AP变化 |','|---|---:|']
    for s in [1,3]:
        for component in ['blur_only','noise_only']:
            value=lambda size:float(next(r for r in controls if r['condition']==f'S{s}_{component}' and int(r['inference_size'])==size)['ap50_95'])
            lines.append(f'| S{s} {component} | {(value(1280)-value(640))*100:+.2f} pp |')
    lines+=['','组分对照可检验收益反转是否在单独模糊或噪声中仍出现，不能据此证明所有模型或真实退化均有相同机制。','',
        '## 4 采样与性能代理','',
        f'FlamaPy先验证本轮117格准入空间，再固定留出13种配置，在剩余{design["acquisition_space"]}格比较random、t-wise和active。所有方法共享初始测量与成本目录，只使用fit组实测AP；配置留出与图像留出AP不参与采样。FlamaPy负责配置与覆盖，不预测AP。','',
        '| 成本预算 | 方法 | 交互Ridge留出MAE（AP百分点） | 因素值成对覆盖 | 平均查询数 |','|---|---|---:|---:|---:|']
    for budget in [.25,.6]:
        for method in ['random','twise','active']:
            rr=[r for r in trials if float(r['budget_fraction'])==budget and r['method']==method and r['surrogate']=='interaction_ridge']
            lines.append(f'| {budget:.0%} | {method} | {np.mean([float(r["holdout_mae"]) for r in rr])*100:.2f} | {np.mean([float(r["factor_pair_coverage"]) for r in rr]):.1%} | {np.mean([float(r["queries"]) for r in rr]):.1f} |')
    compared=[]
    for budget in [.25,.6]:
        means={method:np.mean([float(r['holdout_mae']) for r in trials if r['method']==method and r['surrogate']=='interaction_ridge' and float(r['budget_fraction'])==budget]) for method in ['random','twise','active']}
        compared.append(means)
    if all(r['twise']>r['random'] for r in compared):
        lines+=['','上述两档预算下，t-wise覆盖更高，但留出预测误差高于随机，未证实采样效率优势。该负结果保留，不把覆盖率提升写成检测性能提升。']
    lines+=['','使用完整104格fit目录拟合后的四种基线如下，测试仍是固定留出配置与留出图像组。','',
        '| 代理模型 | 留出MAE（AP百分点） |','|---|---:|']
    predictions=rows(data/'surrogate_holdout.csv')
    for name in ['mean','resolution_only','no_interaction_ridge','interaction_ridge']:
        error=np.mean([abs(float(r['error'])) for r in predictions if r['surrogate']==name])*100
        lines.append(f'| {name} | {error:.2f} |')
    lines+=['','20次种子重复反映选样变化，不是跨数据集置信保证。成本为已实测格的推理/评估/导出墙钟时间，不含首次加载和预热；这是完整参考池的离线回放，没有把模拟预算写成实际节省的实验时间。全部四种基线、四档预算及查询序列已保存。','',
        '## 5 约束筛选与成果边界','',
        '以下示例使用内部模型轨道：开发组最佳CLEAN AP的75%、50ms观测p95与4GiB allocated显存预算。配置只根据fit组目录选择，再检查holdout组；这些是敏感性情景，不冒充用户实际任务门槛。','',
        '| 条件 | 选择 | fit AP | holdout AP | holdout达到门槛 |','|---|---|---:|---:|---|']
    for condition in ['CLEAN','S1T2','S3T3']:
        r=next(r for r in scenarios if r['external_track']=='False' and r['condition']==condition and float(r['required_fraction_of_track_clean_best'])==.75 and float(r['latency_budget_ms'])==50 and float(r['memory_budget_gib'])==4)
        if r['selected_model']:
            lines.append(f'| {condition} | {r["selected_model"]}/{r["selected_inference_size"]} | {float(r["selected_fit_ap"])*100:.2f} | {float(r["selected_holdout_ap"])*100:.2f} | {r["holdout_accuracy_requirement_met"]} |')
        else:lines.append(f'| {condition} | 所测目录中无满足条件配置 | — | — | — |')
    lines+=['','failure_regions.csv将主要配置分为区间支持通过、支持失败与不确定；只描述所测网格。显存预算在本轮小模型范围可能不构成约束，不能虚构显存失效交点。GT像素曲线用于离线解释，未验证逐图自适应路由。','',
        '## 6 记录、限制与论文使用','',
        f'原始有限但反向的预测框共{run["inverted_geometry_detections"]}个，均保留并单列计数；沿用仅正面积框进入匹配的转换，没有删除图像或GT。原始失败尝试、显式源码修订和重试结果可追溯。','',
        '主要限制：val曾用于检测器选模；前缀组未经场景身份核实；每个训练设置仅一枚检查点，训练尺寸与架构混杂，最佳epoch未知；LEAF训练来源与实现不同；指标为自定义dense3000口径；时延来自平衡电源方案下的一轮笔记本运行，含续跑，时钟未锁定。图像bootstrap不包含训练种子和跨设备不确定性。','',
        '本轮闭环是预设3×3有限空间及10格解释性对照；尚未运行3×3以外的连续退化扩展、独立测试集或多训练种子复现。留出的配置仍在同一离散空间内，不能称为域外泛化。',
        '数据、配置、完整轻量指标、逐图记录、抽样索引和查询序列已导出为可公开复算的结果包；大型预测、可信匹配缓存、数据集与权重留本地并给出SHA索引。论文仍保留普通旧稿，后续按本轮数值改写，不直接沿用旧结果或宣称投稿保证。','',
        f'数据目录：{data.as_posix()}','',
        '出图入口：`python code/make_figures.py`；结果图不依赖E盘数据集、权重或CUDA。','']
    with a.out.open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    print(a.out)


if __name__=='__main__':main()
