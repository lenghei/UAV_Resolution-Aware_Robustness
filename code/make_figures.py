"""Rebuild numeric figures from committed results. No GPU, weights or private paths."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=[f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]
SMALL=['yolov8s_ft','yolo11s_ft','yolo26s_ft']


def read_rows(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt',encoding='utf-8') as f:return list(csv.DictReader(f))
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def metric_map(rows, protocol='native10'):
    values={}
    for r in rows:
        if r['task_label_space']!=protocol or r['metric']!='map50_95_percent':continue
        key=(r['model'],int(r['input_resolution']),r['condition'],r['manuscript_metric'])
        value=float(r['result_value'])
        if not np.isfinite(value):raise ValueError('Nonfinite source metric')
        if key in values and values[key]!=value:raise ValueError('Conflicting source measurements')
        values[key]=value
    return values


def build(data, out):
    rows=read_rows(data/'legacy_metrics.csv.gz');native=metric_map(rows)
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'savefig.dpi':160})
    outputs=[]

    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'));plt.close(fig);outputs.append(name+'.png')

    fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for ax,model in zip(axes,SMALL):
        v=np.array([native.get((model,1280,c,'all.map50_95'),np.nan) for c in CONDITIONS]).reshape(3,3)
        image=ax.imshow(np.ma.masked_invalid(v),vmin=0,vmax=40,cmap='viridis')
        for (i,j),val in np.ndenumerate(v):ax.text(j,i,'missing' if np.isnan(val) else f'{val:.1f}',ha='center',va='center',color='white',fontsize=9)
        ax.set(xticks=range(3),xticklabels=['T1','T2','T3'],yticks=range(3),yticklabels=['S1','S2','S3'],title=model)
    fig.suptitle('Historical baseline at 1280 — reported values, protocol replay pending',fontsize=11)
    fig.subplots_adjust(top=.78,right=.86,wspace=.35)
    color_axis=fig.add_axes([.90,.18,.015,.58])
    fig.colorbar(image,cax=color_axis,label='Reported AP50:95 (%)')
    fig.savefig(out/'historical_corruption_matrix.png');plt.close(fig);outputs.append('historical_corruption_matrix.png')

    fig,ax=plt.subplots(figsize=(7,4))
    sizes=['tiny','small','medium','large'];x=np.arange(4)
    for model in ['yolov8s_ft','yolo26s_ft']:
        values=[native.get((model,1280,'CLEAN',s+'.map50_95'),np.nan)-native.get((model,640,'CLEAN',s+'.map50_95'),np.nan) for s in sizes]
        ax.plot(x,values,marker='o',label=model)
    ax.axhline(0,color='grey',linewidth=.8);ax.set(xticks=x,xticklabels=sizes,ylabel='1280 − 640 AP (percentage points)',title='Historical clean resolution gain — original fixed bins')
    ax.legend();save(fig,'historical_resolution_gain')

    fig,ax=plt.subplots(figsize=(8,4))
    models=SMALL+['yolov8n_ft','yolo11n_ft','yolo26n_ft','leaf_yolo_n_external'];clean=[];corrupt=[]
    for model in models:
        size=1280 if model in SMALL else 640
        clean.append(native.get((model,size,'CLEAN','all.map50_95'),np.nan))
        items=[native.get((model,size,c,'all.map50_95'),np.nan) for c in CONDITIONS if c!='S1T1']
        corrupt.append(float(np.mean(items)))
    x=np.arange(len(models));ax.bar(x-.18,clean,.36,label='CLEAN');ax.bar(x+.18,corrupt,.36,label='Mean of 8 non-control conditions')
    ax.set(xticks=x,xticklabels=[m.replace('_ft','').replace('_yolo_n_external','-N ext') for m in models],ylabel='Reported AP50:95 (%)',title='Historical clean and degraded results — native10')
    ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8);save(fig,'historical_clean_corrupt')

    matrix=read_rows(data/'core_matrix.csv');modelsizes=list(dict.fromkeys((r['model'],int(r['inference_size'])) for r in matrix))
    fig,ax=plt.subplots(figsize=(10,5))
    coverage=np.zeros((len(modelsizes),10))
    for i,(model,size) in enumerate(modelsizes):
        for j,c in enumerate(['CLEAN']+CONDITIONS):
            r=next(r for r in matrix if r['model']==model and int(r['inference_size'])==size and r['condition']==c)
            coverage[i,j]=int(r['historical_status']=='historical_reported')
    ax.imshow(coverage,vmin=0,vmax=1,cmap='Greens',aspect='auto')
    ax.set(xticks=range(10),xticklabels=['CLEAN']+CONDITIONS,yticks=range(len(modelsizes)),yticklabels=[f'{m} / {s}' for m,s in modelsizes],title='Evidence inventory: green = historical value available; not protocol admission')
    save(fig,'evidence_coverage')

    smoke=read_rows(data/'smoke_measurements.csv')
    for field,label,name in [('in_memory_pipeline_ms','Mean in-memory pipeline time (ms)','smoke_latency'),('peak_allocated_bytes','Peak allocated GPU memory (MiB)','smoke_memory')]:
        fig,ax=plt.subplots(figsize=(7,4))
        for model in sorted(set(r['model'] for r in smoke)):
            values=[]
            for size in [640,960,1280]:
                y=[float(r[field]) for r in smoke if r['model']==model and int(r['inference_size'])==size]
                values.append((np.mean(y) if field.endswith('ms') else max(y)/2**20) if y else np.nan)
            ax.plot([640,960,1280],values,marker='o',label=model)
        ax.set(xlabel='Inference size',ylabel=label,title='Engineering smoke only: two images, FP32, batch 1')
        ax.legend(fontsize=8);save(fig,name)
    source_hashes={n:hashlib.sha256((data/n).read_bytes()).hexdigest() for n in ['legacy_metrics.csv.gz','core_matrix.csv','smoke_measurements.csv']}
    from plot_measured import build_measured
    outputs.extend(build_measured(data,out))
    (out/'figure_manifest.json').write_text(json.dumps({'command':'python code/make_figures.py','source_sha256':source_hashes,'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'figures':outputs,'note':'Historical imports, engineering smoke and measured reruns are labeled separately; no synthetic measurements. See measured_figure_manifest.json for rerun figure inputs.'},indent=2),encoding='utf-8')
    return outputs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'reports');p.add_argument('--out',type=Path,default=ROOT/'reports/figures');a=p.parse_args()
    print('\n'.join(build(a.data,a.out)))


if __name__=='__main__':main()
