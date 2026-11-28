"""Build the local Chinese advisor report after build_briefing.py (python-docx)."""
import argparse,csv,json
from pathlib import Path
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT=Path(__file__).resolve().parents[1]
def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def model(r):return r['model'].replace('_finetuned','').replace('leaf_yolo_n_external','LEAF外部')+'/'+str(r['inference_size'])
def num(x):return f'{float(x):.2f}'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=ROOT/'reports/briefing');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    data=a.data;parent=data.parent;d=Document();s=d.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=Inches(.65);s.bottom_margin=Inches(.6);s.left_margin=s.right_margin=Inches(.65)
    for name in ['Normal','Title','Heading 1','Heading 2']:
        style=d.styles[name];style.font.name='Microsoft YaHei';style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'Microsoft YaHei');style.font.color.rgb=RGBColor(0,0,0)
    normal=d.styles['Normal'];normal.font.size=Pt(10.5);normal.paragraph_format.space_after=Pt(6);normal.paragraph_format.line_spacing=1.15
    d.styles['Title'].font.size=Pt(22);d.styles['Heading 1'].font.size=Pt(16);d.styles['Heading 2'].font.size=Pt(12)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=footer.add_run();field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');r._r.addnext(field)
    def p(text,bold=False):
        para=d.add_paragraph();para.add_run(text).bold=bold;return para
    def page(title):
        heading=d.add_heading(title,level=1);heading.paragraph_format.page_break_before=True
    def table(headers,rows,widths=None):
        t=d.add_table(rows=1,cols=len(headers));t.autofit=False
        widths=widths or [7.2/len(headers)]*len(headers)
        for c,w in zip(t.columns,widths):c.width=Inches(w)
        for i,v in enumerate(headers):t.rows[0].cells[i].text=str(v)
        rep=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(rep)
        for row in rows:
            cells=t.add_row().cells
            for i,value in enumerate(row):cells[i].text=str(value)
        for j,row in enumerate(t.rows):
            trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
            for i,cell in enumerate(row.cells):
                cell.width=Inches(widths[i])
                for para in cell.paragraphs:
                    para.paragraph_format.space_after=Pt(1);para.paragraph_format.space_before=Pt(1);para.paragraph_format.line_spacing=1
                    for run in para.runs:run.font.size=Pt(9);run.bold=j==0
                if j==0:
                    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8EDF2');cell._tc.get_or_add_tcPr().append(shade)
        d.add_paragraph().paragraph_format.space_after=Pt(1)
    def pic(name,caption,width=7.05):
        d.add_picture(str(name),width=Inches(width));para=p(caption);para.paragraph_format.space_after=Pt(7)
        for r in para.runs:r.font.size=Pt(9)
    info=json.loads((data/'briefing_summary.json').read_text());baseline=read(data/'normal_baseline.csv');changes=read(data/'resolution_changes.csv');focus=read(data/'directed_validation.csv');overview=read(data/'condition_best.csv')
    d.add_heading('UAV Res 实验结果汇报',0);p('给导师的阶段汇报  2026年11月28日')
    p('这轮实验我主要想弄清楚：无人机图像已经有退化时，继续提高检测输入分辨率，到底是在补回细节，还是花了更多时间却没有收益。现在比较明确的一点是，清晰图像值得提高分辨率，但强模糊下不能照搬这个做法。',True)
    d.add_heading('我先汇报四个发现',1)
    p('第一，清晰图像上，三个small模型从640提高到1280，整体AP都增加约11到12个百分点。tiny也有明显提高，但提高最多的通常是small或medium。')
    p('第二，在最强复合退化S3T3下，三个模型提高分辨率后整体AP都下降。YOLO26s的变化约为负1.97个百分点。这里不能把“高分辨率更好”当成固定规则。')
    p('第三，tiny高分配置集中在较轻退化条件。2%、5%、8%可以作为逐步收紧的筛选条件，但强退化下可能根本没有合格配置，不能为了给推荐而强行选一个。')
    p(f'第四，我把定向筛选先做成了已有结果的离线验证。12个决策槽位有{info["feasible_focus_slots"]}个可行，去重后只有{info["unique_focus_configurations"]}个配置；它们在留出组的tiny和整体AP都高于同条件固定640基线。这是有限条件下的初步支持，还不是独立新测试。')
    table(['本轮做了什么','范围'],[['检测器','7枚已有权重 13种运行设置 不训练新模型'],['完整实验','117组退化 13组原始CLEAN 10组解释性对照'],['数据','VisDrone val 548图 共76,720张次有效推理'],['统计','配对图像与前缀组bootstrap各2000次'],['指标','自定义native10 AP50:95 不是官方VisDrone得分']],[1.65,5.55])
    p('本项目用S表示光照与对比度：S1原始、S2增亮、S3变暗。T1不加模糊，T2为较轻运动模糊，T3为较强运动模糊加噪声。退化先作用于源图，再按640、960或1280缩放，同一格的模型共用同一批退化图片。')

    page('一 先看纯 Normal 参考线')
    p('下面的Normal指原始CLEAN图片，没有新增退化，也没有重新JPEG编码。S1T1虽然没有主动加模糊，但重新编码过，因此单独记录。三个small模型的1280都列出来，nano和LEAF只列本轮实际测过的640，没有补造1280结果。')
    table(['模型 输入','AP','tiny','small','medium','large','Latency (ms)\nP95'],[[model(r),*[num(r[b]) for b in ['all','tiny','small','medium','large']],num(r['latency_p95_ms'])] for r in baseline],[1.6,.7,.7,.75,.85,.75,1.05])
    pic(data/'normal_baseline.png','图1 原始CLEAN参考线。AP以百分数显示，LEAF仅作外部参考，不用于架构优劣的因果比较。',5.0)
    p('Latency是单机FP32、batch=1的内存内流水线时延，P95比中位数更适合观察较慢情况。它不包含真实飞行传输和落盘，不能直接当作部署时延保证。')

    page('二 整个退化空间的结果')
    p('每个退化条件内部先比较同一批图片。下表给出内部12种运行配置中整体AP最高者，同时列出该条件能达到的最高tiny AP；两列不一定来自同一模型。')
    table(['条件','整体AP最佳配置','AP','该配置tiny','条件最高tiny','Latency (ms)\nP95'],[[r['condition'],r['best_ap_model'].replace('_finetuned','')+'/'+r['best_ap_size'],num(r['ap']),num(r['tiny_at_best_ap']),num(r['best_tiny']),num(r['latency_p95_ms'])] for r in overview],[.65,1.85,.85,1.15,1.2,.7])
    pic(parent/'figures/measured_core_surfaces.png','图2 三个small模型的完整3×3表面。颜色统一，便于看清提高分辨率的收益何时消失。',5.05)

    page('三 整体 AP 的 Top 10 预览')
    p('这是130组核心与CLEAN结果的描述性排序，不含10组补充对照。不同退化难度直接排在一起，只适合找高分区域，不能把排名当作同难度模型竞赛。CLEAN与S1T1接近，也不能当成两份独立证据。')
    def ranktable(name):
        rr=read(data/name)
        table(['排名','模型 输入','条件','AP','tiny AP','Latency (ms)\nP50','Latency (ms)\nP95'],[[r['rank'],model(r),r['condition'],num(r['all']),num(r['tiny']),num(r['latency_median_ms']),num(r['latency_p95_ms'])] for r in rr],[.45,1.8,.7,.85,.9,1.25,1.25])
    ranktable('top10_ap.csv')
    p('我更关注的是这些高分能在哪些条件下保住，而不是只展示最高的一行。清晰或较轻光照变化下，1280占据高分区；进入强模糊后，继续放大输入未必合算。')
    pic(parent/'figures/measured_resolution_gain.png','图3 各退化格中1280相对640的整体AP变化。零线以下表示放大后反而下降。',6.8)

    page('四 tiny AP 的 Top 10 预览')
    ranktable('top10_tiny.csv')
    p('tiny最高约16.1%，因此“tiny很难”不等于所有场景都达不到10%。真正困难的是在较强模糊和噪声下保持这个水平。下面把tiny超过2%、5%、8%的候选数量按条件展开。')
    pic(data/'threshold_availability.png','图4 内部模型候选数量。每个条件12种运行设置，三档是嵌套集合，不能相加。',6.9)
    inv=[r for r in read(data/'tiny_threshold_inventory.csv') if r['condition']=='ALL_DEGRADED']
    p('108组内部退化结果中，'+ '，'.join(f'tiny高于{r["threshold_percent"]}%有{r["above_threshold"]}组' for r in inv)+'。这些是全val描述性盘点；实际选配置改用fit组，不拿这里的排名挑留出组赢家。')

    page('五 哪些目标尺寸提高最多')
    p('我把“整体变好”拆开看。清晰条件下，tiny的收益确实明显，但三个模型提高最多的是small或medium，large的增益相对较小。所以整体AP上涨，不能自动解释成tiny问题已经解决。')
    table(['固定模型','整体变化','tiny变化','small变化','medium变化','large变化'],[[r['model'].replace('_finetuned',''),*[f'{float(r[b+"_delta_pp"]):+.2f}' for b in ['all','tiny','small','medium','large']]] for r in changes if r['condition']=='CLEAN'],[1.55,1.05,1.05,1.15,1.2,1.2])
    pic(data/'size_gains.png','图5 同一检查点1280减640的AP变化，单位为百分点。尺寸分组由train标注拟合，不是通用像素标准。',6.9)
    p('强退化下还有一个值得注意的现象：tiny原本接近低分地板，绝对变化很小；较大的目标反而损失得更多。因此不能只盯tiny一项，也不能用tiny变化小来说明模型更鲁棒。')
    p('YOLO26s整体AP的主要统计：CLEAN分辨率收益为+11.44个百分点，前缀组95%区间为[+10.39,+12.29]；S3T3收益为−1.97，区间为[−2.46,−1.55]。两类重采样方向一致。tiny在S3T3的微小变化区间跨零，不作确定性结论。')
    p('tiny、small、medium、large来自原图sqrt面积的train四分位分组，显示切点约15.716、26.077、45.056像素。复算必须使用冻结文件中的精确面积端点。medium就是中等目标，不使用含义不同的mild。')

    page('六 定向选择先验证多少组')
    p('我建议先做12个决策槽位：4个代表条件×3档tiny门槛。四个条件是无主动退化S1T1、较轻模糊S1T2、偏暗S3T1，以及失败压力条件S3T3。这样既看能提高的区域，也保留不该推荐的区域。')
    p('选择规则在开发组执行：tiny AP严格高于2%、5%或8%，观测P95不超过100ms，在合格的内部配置中选择整体AP最高者。100ms只是本次敏感性预算，不是任务给定指标。选好后冻结，再看calibration与holdout；对照始终是同一退化下的YOLO26s640。')
    table(['条件','tiny门槛','开发组合格数','选出的配置'],[[r['condition'],r['threshold_percent']+'%',r['eligible_fit_configs'],(r['selected_model'].replace('_finetuned','')+'/'+r['selected_size']) if r['status']=='selected' else '无可行配置'] for r in focus],[.9,1.0,1.3,4])
    p(f'12个槽位中{info["feasible_focus_slots"]}个可行，去重后只有{info["unique_focus_configurations"]}个实际配置。门槛收紧后选到同一配置，就只算一次证据。S1T2在8%门槛下没有合格配置，S3T3三档都没有；这也是要报告的结果。')
    p('这次验证直接复用已保存的分组AP，新增GPU推理为0。结果是探索性离线回放；不是新训练，也没有声称已经验证逐图自适应增强。')

    page('七 定向选择后的尺寸变化')
    vv=list({(r['condition'],r['selected_model'],r['selected_size']):r for r in focus if r['status']=='selected'}.values())
    table(['条件 配置','留出整体AP','整体变化','留出tiny','tiny变化','Latency (ms)\nP95'],[[r['condition']+' '+r['selected_model'].replace('_finetuned','')+'/'+r['selected_size'],num(r['holdout_all']),f'{float(r["holdout_all_delta_pp"]):+.2f}',num(r['holdout_tiny']),f'{float(r["holdout_tiny_delta_pp"]):+.2f}',num(r['latency_p95_ms'])] for r in vv],[2.0,1.05,1.0,.95,1.0,1.2])
    pic(data/'directed_size_changes.png','图6 去重后的3个配置在74张留出图上的变化，同条件对照。误差线未计算，不把点估计当作统计显著。',6.9)
    p('这3个可行配置在留出组上，tiny和整体AP都提高了。但我不能据此说高tiny候选都会提高：当前只是一个固定规则筛出的少量配置，三档候选里有重叠，而且这个holdout之前已经用过。')
    p('这一步的实际价值是把“高分在哪”变成“在什么条件和时延下选谁”。轻退化可以选更大的输入；强退化不满足门槛时就返回无解，避免只追求提高分辨率。')
    minutes=info['optional_confirmation_observed_wall_seconds']/60
    p(f'如果需要再做一次真实运行确认，先核验上述3个配置和同条件固定YOLO26s640对照，去重{info["optional_confirmation_cells"]}格。548图一格，总计3,288张次。原对应格累计墙钟约{minutes:.1f}分钟，加上重新加载、预热和散热，排期预留约{minutes*1.5:.0f}到{minutes*2:.0f}分钟；这是估算，当前没有重复启动。下一步正式证据更应来自未参与分析的新图像或独立划分。')

    page('八 解释原因和配置建模的成果')
    p('我做了8组模糊与噪声拆分，以及2组源图减半对照。YOLO26s单独模糊时，从640到1280的整体AP仍下降约1.1个百分点；单独噪声时反而提高约9到11个百分点。这更支持把收益反转重点放在模糊相关条件上继续研究，但目前只是组分点估计，不能直接证明完整机制。')
    p('源图减半后，640输入AP仅下降约0.10个百分点，1280下降约3.64个百分点。这说明输入放大能否受益，也受源图保留细节影响；该对照同时改变插值链，不能解释成飞行高度的因果效果。')
    p('UVL和FlamaPy的成果是把可用配置、模型约束和采样覆盖写清楚。预测AP的是基于实测fit AP拟合的Ridge，不是FlamaPy。完整104格fit池训练后，有交互Ridge在双留出上的MAE为1.10个百分点，无交互为1.87。')
    pic(parent/'figures/measured_sampling_comparison.png','图7 等实测成本的离线抽样回放。阴影为选择种子10%至90%范围，不是跨数据集置信区间。',6.9)
    p('采样这部分没有得到预想中的全面优势：25%与60%预算下，t-wise覆盖更高，但预测误差比随机更大。我会保留这个负结果，把配置覆盖与预测精度分开讲；不能只凭覆盖高就宣称检测更准。')

    page('九 我准备怎样向老师总结')
    p('这轮我完成了一个可复查的实验闭环：先固定权重和数据，把分辨率与退化条件逐格测完；然后拆开看整体和各目标尺寸，找出提高分辨率的收益区和失败区；最后把配置选择做成离线规则，检查它在留出图上是否还能提高。',True)
    p('我现在最有把握的结论是：清晰场景下提高分辨率有稳定收益，small和medium通常获益最多；强模糊下这个收益会反转。tiny需要单独设门槛，但不能只看tiny，整体AP、其他尺寸和时延要一起保留。')
    p('目前还不能说解决了tiny检测，也不能说所有场景都有合格配置。可行的3个选择在留出组表现更好，只能算定向决策的初步证据。下一轮优先考虑新的独立图像和模糊边界附近的少量配置，不先扩大训练规模。')
    d.add_heading('哪些限制要主动说明',2)
    p('val曾用于模型选择；文件名前缀不是已核实的场景身份；每种训练设置只有一枚权重，架构和训练尺寸混杂；LEAF来源与实现不同；指标为自定义dense3000口径；时延来自一次连续笔记本运行，包含续跑且未锁时钟。定向筛选没有新的配对AP区间，也不是未看过的独立测试。')
    d.add_heading('结果来源和复算入口',2)
    p('报告只引用本轮实测结果。Top 10、Normal表和全部尺寸指标来自measured_summary.csv及measured_metrics.csv.gz；定向决策来自grouped_metrics.csv.gz；原始SHA与输入清单保存在reports/briefing/manifest.json及briefing_summary.json。完整候选表和27个条件门槛决策都随代码保存。')
    p('出图与表格：python code/build_briefing.py\n原实验图：python code/make_figures.py\n生成Word：python code/build_briefing_docx.py --out <新的本地文件.docx>\nWord生成另需python-docx；数值图表只需NumPy和Matplotlib。')
    p('这份报告不改变论文旧稿。论文后续围绕收益反转、目标尺度差异、条件约束下的配置筛选来写，保留负结果和未完成项目，不把观察性分析写成训练方法创新。')
    for node in list(d.styles.element.iter(qn('w:pBdr'))):node.getparent().remove(node)
    for node in list(d.element.iter(qn('w:pBdr'))):node.getparent().remove(node)
    a.out.parent.mkdir(parents=True,exist_ok=True);d.save(a.out);print(a.out)
if __name__=='__main__':main()
