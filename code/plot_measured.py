"""CPU-only figures from complete published UAV-Res measurements."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CONDITIONS=[f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]
MODELS=['yolov8s_finetuned','yolo11s_finetuned','yolo26s_finetuned']


def read(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def short(model):
    return model.replace('_finetuned','').replace('leaf_yolo_n_external','LEAF-N (external)')


def build_measured(data,out):
    data,out=Path(data),Path(out)
    if not (data/'measured_summary.csv').is_file():return []
    out.mkdir(parents=True,exist_ok=True);outputs=[];sources=['measured_summary.csv','measured_metrics.csv.gz']
    summary=read(data/'measured_summary.csv');metrics=read(data/'measured_metrics.csv.gz')
    values={(r['model'],int(r['inference_size']),r['condition'],r['size']):float(r['map50_95'])
            for r in metrics if r['scope']=='aggregate' and r['map50_95']!=''}

    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=170);plt.close(fig);outputs.append(name+'.png')

    fig,axes=plt.subplots(3,3,figsize=(11,9))
    max_ap=max(v for k,v in values.items() if k[-1]=='all')*100
    for row,model in enumerate(MODELS):
        for col,size in enumerate([640,960,1280]):
            ax=axes[row,col]
            v=np.array([values.get((model,size,c,'all'),np.nan)*100 for c in CONDITIONS]).reshape(3,3)
            image=ax.imshow(np.ma.masked_invalid(v),vmin=0,vmax=max_ap,cmap='viridis')
            for (i,j),val in np.ndenumerate(v):ax.text(j,i,f'{val:.1f}',ha='center',va='center',color='black' if val>.6*max_ap else 'white',fontsize=9)
            ax.set(xticks=range(3),xticklabels=['T1','T2','T3'],yticks=range(3),yticklabels=['S1','S2','S3'],title=f'{short(model)} / infer {size}')
    fig.suptitle('Measured custom native10 AP50:95 (%) — all 548 validation images',fontsize=12)
    fig.subplots_adjust(top=.91,right=.86,hspace=.38,wspace=.35)
    cax=fig.add_axes([.9,.16,.015,.66]);fig.colorbar(image,cax=cax,label='AP (%)')
    fig.savefig(out/'measured_core_surfaces.png',dpi=170);plt.close(fig);outputs.append('measured_core_surfaces.png')

    fig,axes=plt.subplots(1,3,figsize=(11,3.8))
    gains={m:np.array([(values[(m,1280,c,'all')]-values[(m,640,c,'all')])*100 for c in CONDITIONS]).reshape(3,3) for m in MODELS}
    bound=max(1.,max(np.max(np.abs(v)) for v in gains.values()))
    for ax,model in zip(axes,MODELS):
        v=gains[model];im=ax.imshow(v,vmin=-bound,vmax=bound,cmap='RdBu')
        for (i,j),val in np.ndenumerate(v):ax.text(j,i,f'{val:+.1f}',ha='center',va='center',color='white' if abs(val)>.65*bound else 'black',fontsize=9)
        ax.set(xticks=range(3),xticklabels=['T1','T2','T3'],yticks=range(3),yticklabels=['S1','S2','S3'],title=short(model))
    fig.suptitle('Measured resolution gain: infer 1280 minus 640 (AP percentage points)',fontsize=11)
    fig.subplots_adjust(top=.78,right=.86,wspace=.35);cax=fig.add_axes([.9,.18,.015,.58]);fig.colorbar(im,cax=cax)
    fig.savefig(out/'measured_resolution_gain.png',dpi=170);plt.close(fig);outputs.append('measured_resolution_gain.png')

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    bins=['tiny','small','medium','large']
    for ax,condition in zip(axes,['CLEAN','S3T3']):
        for m in MODELS:
            v=[(values[(m,1280,condition,b)]-values[(m,640,condition,b)])*100 for b in bins]
            ax.plot(bins,v,marker='o',label=short(m))
        ax.axhline(0,color='grey',linewidth=.8);ax.set(title=condition,ylabel='1280 minus 640 AP (percentage points)')
        ax.legend(fontsize=8)
    fig.suptitle('Train-fitted native-pixel quartile bins; not universal thresholds',fontsize=11)
    save(fig,'measured_scale_gain')

    fig,axes=plt.subplots(1,2,figsize=(11,5.2))
    model_order=MODELS+['yolov8n_finetuned','yolo11n_finetuned','yolo26n_finetuned','leaf_yolo_n_external']
    for ax,condition in zip(axes,['CLEAN','S3T3']):
        rows=[r for r in summary if r['condition']==condition]
        for mi,model in enumerate(model_order):
            rr=sorted([r for r in rows if r['model']==model],key=lambda r:int(r['inference_size']))
            external=model.startswith('leaf');color=f'C{mi}'
            if model in MODELS:ax.plot([float(r['latency_p95_ms']) for r in rr],[float(r['ap50_95'])*100 for r in rr],color=color,linewidth=.8)
            for r in rr:
                marker='D' if external else {640:'o',960:'^',1280:'s'}[int(r['inference_size'])]
                ax.scatter(float(r['latency_p95_ms']),float(r['ap50_95'])*100,marker=marker,
                    facecolors='none' if external else color,edgecolors=color,s=42,
                    label=short(model) if int(r['inference_size'])==640 else None)
        ax.set(xlabel='In-memory pipeline p95 (ms)',ylabel='Custom native10 AP (%)',title=condition)
        ax.grid(alpha=.2)
    fig.suptitle('Measured trade-offs, FP32 batch1; circle=640, triangle=960, square=1280\nExternal LEAF outlined; one sequential hardware run',fontsize=11)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
    fig.tight_layout(rect=[0,.15,1,.94]);fig.savefig(out/'measured_accuracy_latency.png',dpi=170)
    plt.close(fig);outputs.append('measured_accuracy_latency.png')

    if (data/'paired_effects.csv').is_file():
        sources.append('paired_effects.csv');rows=read(data/'paired_effects.csv')
        contrasts=list(dict.fromkeys(r['contrast'] for r in rows));labels=['Clean size gain','S3T3 size gain','Gain change','S x T at 1280']
        fig,axes=plt.subplots(1,2,figsize=(11,4.3))
        for ax,metric in zip(axes,['all','tiny']):
            for offset,unit,color in [(-.08,'image','C0'),(.08,'filename_prefix_proxy','C1')]:
                selected=[next(r for r in rows if r['contrast']==c and r['size']==metric and r['unit']==unit) for c in contrasts]
                point=np.array([float(r['delta_ap'])*100 for r in selected]);lo=np.array([float(r['ci_low'])*100 for r in selected]);hi=np.array([float(r['ci_high'])*100 for r in selected])
                # Percentile intervals need not contain their original-sample estimate.
                y=np.arange(len(selected))+offset
                ax.hlines(y,lo,hi,color=color);ax.scatter(point,y,color=color,s=20,label=unit.replace('_',' '))
            ax.axvline(0,color='grey',linewidth=.8);ax.set(yticks=np.arange(len(labels)),yticklabels=labels,xlabel='AP difference (percentage points)',title=f'YOLO26s / {metric}')
            ax.legend(fontsize=7)
        fig.suptitle('Paired dataset-AP bootstrap: marginal percentile 95% intervals',fontsize=11)
        save(fig,'measured_paired_effects')

    if (data/'sampling_trials.csv').is_file():
        sources.append('sampling_trials.csv');rows=read(data/'sampling_trials.csv')
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for method in ['random','twise','active']:
            selected=[r for r in rows if r['method']==method and r['surrogate']=='interaction_ridge']
            fractions=sorted({float(r['budget_fraction']) for r in selected});means=[];low=[];high=[];coverage=[]
            for f in fractions:
                ss=[r for r in selected if float(r['budget_fraction'])==f]
                v=np.array([float(r['holdout_mae'])*100 for r in ss]);means.append(v.mean());low.append(np.quantile(v,.1));high.append(np.quantile(v,.9))
                coverage.append(np.mean([float(r['factor_pair_coverage']) for r in ss]))
            axes[0].plot(fractions,means,marker='o',label=method);axes[0].fill_between(fractions,low,high,alpha=.12)
            axes[1].plot(fractions,coverage,marker='o',label=method)
        axes[0].set(ylabel='Dual-holdout AP MAE (percentage points)',title='Interaction Ridge; seed 10–90% range')
        axes[1].set(ylabel='Legal factor-value pair coverage',title='Coverage is separate from prediction accuracy')
        for ax in axes:ax.set_xlabel('Fraction of acquisition-pool measured wall cost');ax.legend(fontsize=8);ax.grid(alpha=.2)
        save(fig,'measured_sampling_comparison')

    if (data/'surrogate_holdout.csv').is_file():
        sources.append('surrogate_holdout.csv');rows=read(data/'surrogate_holdout.csv')
        models=list(dict.fromkeys(r['surrogate'] for r in rows));fig,axes=plt.subplots(1,len(models),figsize=(12,3.2))
        for ax,model in zip(axes,models):
            rr=[r for r in rows if r['surrogate']==model]
            x=np.array([float(r['measured_holdout_ap'])*100 for r in rr]);y=np.array([float(r['predicted_fit_population_ap'])*100 for r in rr])
            ax.scatter(x,y,s=20);bound=max(1.,x.max(),y.max());low=min(0.,y.min())
            ax.plot([low,bound],[low,bound],color='grey',linewidth=.7);ax.set(title=model.replace('_',' '),xlabel='Held-out measured AP (%)')
            ax.set_ylabel('Predicted AP (%)');ax.grid(alpha=.2)
        fig.suptitle('Fixed unseen configurations and held-out image groups',fontsize=11)
        save(fig,'measured_surrogate_holdout')

    if (data/'failure_regions.csv').is_file():
        from matplotlib.colors import ListedColormap
        sources.append('failure_regions.csv');rows=read(data/'failure_regions.csv')
        rows=[r for r in rows if r['unit']=='filename_prefix_proxy' and r['size']=='all' and float(r['memory_budget_gib'])==4]
        cells=list(dict.fromkeys(r['cell'] for r in rows));scenarios=[(q,l) for q in [.5,.75,.9] for l in [33.33,50.,100.]]
        state={'supported_fail':-1,'uncertain':0,'supported_pass':1};v=np.zeros((len(cells),len(scenarios)))
        labels=[]
        for i,cell in enumerate(cells):
            first=next(r for r in rows if r['cell']==cell);labels.append(f'{first["condition"]} / {first["inference_size"]}')
            for j,(q,l) in enumerate(scenarios):
                r=next(r for r in rows if r['cell']==cell and float(r['clean_retention_requirement'])==q and float(r['latency_budget_ms'])==l)
                v[i,j]=state[r['state']]
        fig,ax=plt.subplots(figsize=(11,4.5));ax.imshow(v,cmap=ListedColormap(['#d95f02','#bdbdbd','#1f78b4']),vmin=-1,vmax=1,aspect='auto')
        for (i,j),value in np.ndenumerate(v):ax.text(j,i,{-1:'fail',0:'?',1:'pass'}[int(value)],ha='center',va='center',fontsize=8,color='white' if value else 'black')
        ax.set(xticks=range(len(scenarios)),xticklabels=[f'{q:.0%}\n{l:g} ms' for q,l in scenarios],yticks=range(len(labels)),yticklabels=labels,
            xlabel='Required same-configuration CLEAN AP retention / latency budget; 4 GiB allocated-memory budget',
            title='YOLO26s: measured failure/support regions, prefix-cluster sensitivity\nScenario thresholds; finite grid only; ? = uncertain')
        save(fig,'measured_failure_regions')

    if (data/'component_effects.csv').is_file():
        sources.append('component_effects.csv');rows=read(data/'component_effects.csv')
        selected=[r for r in rows if r['size']=='all'];x=np.arange(len(selected));fig,ax=plt.subplots(figsize=(9,4))
        for offset,(field,label) in enumerate([('control_ap','T1 reencoded control'),('blur_ap','Motion21 only'),('noise_ap','Noise only'),('full_ap','Motion21 + noise')]):
            ax.bar(x+(offset-1.5)*.19,[float(r[field])*100 for r in selected],.19,label=label)
        ax.set(xticks=x,xticklabels=[f'S{r["s_level"]} / infer {r["inference_size"]}' for r in selected],ylabel='Custom native10 AP (%)',
            title='Measured YOLO26s component controls — exploratory point estimates')
        ax.legend(fontsize=8);save(fig,'measured_component_ablation')

    if (data/'component_source_metrics.json.gz').is_file():
        sources.append('component_source_metrics.json.gz')
        with gzip.open(data/'component_source_metrics.json.gz','rt',encoding='utf-8') as f:extra=json.load(f)
        fig,ax=plt.subplots(figsize=(8,4));bins=['all','tiny','small','medium','large'];x=np.arange(len(bins))
        for offset,(size,half) in enumerate([(640,False),(640,True),(1280,False),(1280,True)]):
            if half:
                mm=extra[f'yolo26s_finetuned_{size}_SOURCE_HALF']['overall_and_size']
                vv=[next(r['map50_95'] for r in mm if r['size']==b)*100 for b in bins]
            else:vv=[values[('yolo26s_finetuned',size,'CLEAN',b)]*100 for b in bins]
            ax.bar(x+(offset-1.5)*.19,vv,.19,label=f'infer {size} / '+('half source' if half else 'original source'))
        ax.set(xticks=x,xticklabels=bins,ylabel='Custom native10 AP (%)',title='Paired source-downsampling control — train-fitted native bins\nHalf: INTER_AREA then lossless PNG; interpolation chain also changes')
        ax.legend(fontsize=8);save(fig,'measured_source_resolution_control')

    if (data/'pixel_recall.csv').is_file():
        from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
        sources.extend(['pixel_recall.csv','pixel_bin_definition.json']);rows=read(data/'pixel_recall.csv')
        with (data/'pixel_bin_definition.json').open(encoding='utf-8') as f:definition=json.load(f)
        cuts=definition['cutpoints_pixels'];centers=np.array(definition['representative_pixels'])
        fig,axes=plt.subplots(1,3,figsize=(12,3.9))
        for ax,condition in zip(axes,['CLEAN','S1T3','S3T3']):
            for size in [640,960,1280]:
                rr=sorted([r for r in rows if r['model']=='yolo26s_finetuned' and r['condition']==condition and int(r['inference_size'])==size],key=lambda r:int(r['pixel_bin']))
                y=np.array([float(r['recall']) if r['recall'] else np.nan for r in rr]);lo=[float(r['ci_low']) if r['ci_low'] else np.nan for r in rr];hi=[float(r['ci_high']) if r['ci_high'] else np.nan for r in rr]
                ax.plot(centers,y,marker='o',markersize=3,label=str(size));ax.fill_between(centers,lo,hi,alpha=.1)
            ax.set(xlabel='Effective sqrt-area (pixels)',ylabel='Object-micro recall at conf .25 / IoU .5',title=condition,ylim=(0,1),xscale='log')
            ax.xaxis.set_major_locator(FixedLocator([4,8,16,32,64]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value,position:f'{value:g}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.legend(fontsize=7,title='Infer');ax.grid(alpha=.2)
        fig.suptitle('YOLO26s effective-pixel recall; paired image bootstrap marginal 95% bands\nTrain-fitted bins; object membership varies with inference size; no universal thresholds',fontsize=11)
        save(fig,'measured_effective_pixel_recall')

    (out/'measured_figure_manifest.json').write_text(json.dumps(dict(
        input_sha256={name:hashlib.sha256((data/name).read_bytes()).hexdigest() for name in sources},
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),figures=outputs,
        versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__),
        scope='Actual rerun data; custom native10 metrics; historical data are separate'),indent=2),encoding='utf-8')
    return outputs
