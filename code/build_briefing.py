"""Rebuild advisor-briefing tables and figures from public measured evidence only."""
import argparse,csv,gzip,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BINS=['all','tiny','small','medium','large']
def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def short(m):return m.replace('_finetuned','').replace('leaf_yolo_n_external','LEAF external')
def build(data,out):
    out.mkdir(parents=True,exist_ok=True)
    summary=read(data/'measured_summary.csv');metrics=read(data/'measured_metrics.csv.gz');grouped=read(data/'grouped_metrics.csv.gz')
    lookup={(r['model'],r['inference_size'],r['condition'],r['size']):float(r['map50_95'])*100 for r in metrics if r['scope']=='aggregate'}
    groups={(r['model'],r['inference_size'],r['condition'],r['image_role'],r['size']):float(r['ap50_95'])*100 for r in grouped}
    rows=[]
    for r in summary:
        row=dict(model=r['model'],inference_size=int(r['inference_size']),condition=r['condition'],external=r['model'].startswith('leaf'),
            **{b:lookup[(r['model'],r['inference_size'],r['condition'],b)] for b in BINS},
            latency_median_ms=float(r['latency_median_ms']),latency_p95_ms=float(r['latency_p95_ms']),
            evidence_sha256=r['metrics_sha256'])
        rows.append(row)
    clean=sorted([r for r in rows if r['condition']=='CLEAN'],key=lambda r:(r['external'],r['model'],r['inference_size']))
    degraded=[r for r in rows if r['condition']!='CLEAN']
    write(out/'all_results.csv',rows);write(out/'normal_baseline.csv',clean)
    for name,key in [('top10_ap','all'),('top10_tiny','tiny')]:
        ranked=sorted(rows,key=lambda r:(-r[key],r['latency_p95_ms'],r['model'],r['condition']))[:10]
        write(out/(name+'.csv'),[dict(rank=i+1,**r) for i,r in enumerate(ranked)])
    changes=[]
    for m in ['yolov8s_finetuned','yolo11s_finetuned','yolo26s_finetuned']:
        for c in ['CLEAN']+[f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]:
            lo=next(r for r in rows if (r['model'],r['inference_size'],r['condition'])==(m,640,c))
            hi=next(r for r in rows if (r['model'],r['inference_size'],r['condition'])==(m,1280,c))
            changes.append(dict(model=m,condition=c,**{b+'_delta_pp':hi[b]-lo[b] for b in BINS},latency_p95_delta_ms=hi['latency_p95_ms']-lo['latency_p95_ms']))
    write(out/'resolution_changes.csv',changes)
    counts=[]
    for c in ['ALL_DEGRADED']+[f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]:
        subset=[r for r in degraded if not r['external'] and (c=='ALL_DEGRADED' or r['condition']==c)]
        for threshold in [2,5,8,10]:
            eligible=[r for r in subset if r['tiny']>threshold]
            counts.append(dict(condition=c,threshold_percent=threshold,internal_cells=len(subset),above_threshold=len(eligible),
                note='nested full-val descriptive sets; not selection or independent treatments'))
    write(out/'tiny_threshold_inventory.csv',counts)
    overview=[]
    for c in [f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]:
        subset=[r for r in degraded if r['condition']==c and not r['external']]
        best=max(subset,key=lambda r:r['all']);tiny=max(subset,key=lambda r:r['tiny'])
        overview.append(dict(condition=c,best_ap_model=best['model'],best_ap_size=best['inference_size'],ap=best['all'],tiny_at_best_ap=best['tiny'],
            best_tiny_model=tiny['model'],best_tiny_size=tiny['inference_size'],best_tiny=tiny['tiny'],latency_p95_ms=best['latency_p95_ms']))
    write(out/'condition_best.csv',overview)
    decisions=[];focus=['S1T1','S1T2','S3T1','S3T3']
    for c in [f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]:
        candidates=[r for r in degraded if r['condition']==c and not r['external']]
        for threshold in [2,5,8]:
            admitted=[r for r in candidates if groups[(r['model'],str(r['inference_size']),c,'fit','tiny')]>threshold and r['latency_p95_ms']<=100]
            chosen=max(admitted,key=lambda r:(groups[(r['model'],str(r['inference_size']),c,'fit','all')],-r['latency_p95_ms'])) if admitted else None
            d=dict(condition=c,threshold_percent=threshold,focus=c in focus,eligible_fit_configs=len(admitted),status='selected' if chosen else 'no_feasible_measured_config',
                selected_model=chosen['model'] if chosen else '',selected_size=chosen['inference_size'] if chosen else '',
                latency_p95_ms=chosen['latency_p95_ms'] if chosen else '',baseline='yolo26s_finetuned/640 same condition',latency_budget_ms=100)
            for role in ['fit','calibration','holdout']:
                for b in BINS:
                    base=groups[('yolo26s_finetuned','640',c,role,b)]
                    value=groups[(chosen['model'],str(chosen['inference_size']),c,role,b)] if chosen else None
                    d[role+'_'+b]=value if chosen else '';d[role+'_'+b+'_delta_pp']=value-base if chosen else ''
            decisions.append(d)
    write(out/'directed_decisions.csv',decisions)
    focused=[r for r in decisions if r['focus']];write(out/'directed_validation.csv',focused)
    fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(len(clean));ax.bar(x-.18,[r['all'] for r in clean],.36,label='Overall AP');ax.bar(x+.18,[r['tiny'] for r in clean],.36,label='Tiny AP')
    ax.set(xticks=x,xticklabels=[short(r['model'])+'/'+str(r['inference_size']) for r in clean],ylabel='Custom AP50:95 (%)',title='Original CLEAN baseline; all 13 runtime settings');ax.tick_params(axis='x',rotation=45);ax.legend();fig.tight_layout();fig.savefig(out/'normal_baseline.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,c in zip(axes,['CLEAN','S3T3']):
        for m in ['yolov8s_finetuned','yolo11s_finetuned','yolo26s_finetuned']:
            r=next(r for r in changes if r['model']==m and r['condition']==c)
            ax.plot(BINS,[r[b+'_delta_pp'] for b in BINS],marker='o',label=short(m))
        ax.axhline(0,color='grey',lw=.7);ax.set(title=c,ylabel='1280 minus 640 AP (pp)');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'size_gains.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));conditions=[f'S{s}T{t}' for s in range(1,4) for t in range(1,4)];x=np.arange(9)
    for j,q in enumerate([2,5,8]):ax.bar(x+(j-1)*.25,[next(r['above_threshold'] for r in counts if r['condition']==c and r['threshold_percent']==q) for c in conditions],.25,label=f'Tiny AP > {q}%')
    ax.set(xticks=x,xticklabels=conditions,ylabel='Internal runtime configurations (12 per condition)',title='Threshold availability; nested descriptive sets, not interventions');ax.legend();fig.tight_layout();fig.savefig(out/'threshold_availability.png',dpi=180);plt.close(fig)
    valid=[r for r in focused if r['status']=='selected'];unique={ (r['selected_model'],r['selected_size'],r['condition']):r for r in valid }
    confirm=set(unique)|{('yolo26s_finetuned',640,r['condition']) for r in valid}
    confirmation_seconds=sum(float(r['wall_seconds']) for r in summary if (r['model'],int(r['inference_size']),r['condition']) in confirm)
    fig,ax=plt.subplots(figsize=(9,4.5));vv=list(unique.values());x=np.arange(len(vv));width=.16
    for i,b in enumerate(BINS):ax.bar(x+(i-2)*width,[r['holdout_'+b+'_delta_pp'] for r in vv],width,label=b)
    ax.axhline(0,color='grey',lw=.7);ax.set(xticks=x,xticklabels=[r['condition']+'\n'+short(r['selected_model'])+'/'+str(r['selected_size']) for r in vv],ylabel='Held-out AP change vs fixed YOLO26s640 (pp)',title='Fit-selected configurations; retrospective holdout point estimates');ax.legend(ncol=5,fontsize=8);fig.tight_layout();fig.savefig(out/'directed_size_changes.png',dpi=180);plt.close(fig)
    info=dict(status='complete',core_degraded=117,clean=13,component_controls=10,focus_slots=len(focused),feasible_focus_slots=len(valid),unique_focus_configurations=len(unique),
        holdout_tiny_positive=sum(r['holdout_tiny_delta_pp']>0 for r in vv),holdout_all_positive=sum(r['holdout_all_delta_pp']>0 for r in vv),
        input_sha256={n:hashlib.sha256((data/n).read_bytes()).hexdigest() for n in ['measured_summary.csv','measured_metrics.csv.gz','grouped_metrics.csv.gz']},
        protocol='fit tiny AP strictly > 2/5/8%; maximize fit overall AP among internal configurations with observed full-workload p95 <=100ms; evaluate calibration and holdout unchanged',
        interpretation='Exploratory reuse of existing grouped AP, not new inference, blind validation, training improvement or a deployed per-image router; thresholds nested; baseline remains same condition',
        new_gpu_inferences=0,new_detector_training=False,bootstrap_ci_for_directed_comparisons=False,
        optional_confirmation_cells=len(confirm),optional_confirmation_observed_wall_seconds=confirmation_seconds,
        versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__))
    (out/'briefing_summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='manifest.json'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'reports');p.add_argument('--out',type=Path,default=ROOT/'reports/briefing');a=p.parse_args();build(a.data,a.out)
