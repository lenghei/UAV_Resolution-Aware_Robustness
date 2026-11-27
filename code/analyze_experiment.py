"""Grouped AP and paired bootstrap from verified, locally generated C++ caches.

Pickle is accepted only with explicit local-trust acknowledgement and matching
completion hashes. Public figure generation never imports or loads caches.
"""
import argparse
import copy
import csv
import gzip
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from faster_coco_eval import COCOeval_faster
from asset_audit import save, sha
from evaluation import resample_fast
from analysis import boundary_state
from run_records import completed_cell_paths

PRIMARY = {
    'clean640':'yolo26s_finetuned_640_CLEAN',
    'clean1280':'yolo26s_finetuned_1280_CLEAN',
    'stress640':'yolo26s_finetuned_640_S3T3',
    'stress1280':'yolo26s_finetuned_1280_S3T3',
    's3t1':'yolo26s_finetuned_1280_S3T1',
    's1t3':'yolo26s_finetuned_1280_S1T3',
    's1t1':'yolo26s_finetuned_1280_S1T1',
}
CONTRASTS={
    'clean_resolution_gain':{'clean1280':1,'clean640':-1},
    'stress_resolution_gain':{'stress1280':1,'stress640':-1},
    'resolution_gain_change':{'stress1280':1,'stress640':-1,'clean1280':-1,'clean640':1},
    'S_by_T_interaction_1280':{'stress1280':1,'s3t1':-1,'s1t3':-1,'s1t1':1},
}


def write_csv(path, rows):
    if not rows:return
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'xt',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def verified_cell(cell):
    receipt=json.loads((cell/'complete.json').read_text(encoding='utf-8'))
    for name in ['matches.pkl.gz','metrics.json','measurements.csv']:
        if sha(cell/name)!=receipt['artifacts'][name]:
            raise ValueError('Cell artifact mismatch: '+str(cell/name))
    return receipt


def load_matches(path):
    with gzip.open(path,'rb') as f:state=pickle.load(f)
    if state['format']!='uavres_cpp_matches_v1':raise ValueError('Unknown local cache format')
    ev=COCOeval_faster(iouType='bbox',separate_eval=True)
    ev.params=copy.deepcopy(state['params']);ev._paramsEval=copy.deepcopy(state['params'])
    ev._evalImgs_cpp=state['image_matches'];ev._new_statistics_metadata=state['metadata']
    return ev


def ap_values(ev):
    result={}
    for index,label in enumerate(ev.params.areaRngLbl):
        v=ev.eval['precision'][:,:,:,index,-1];valid=v[v>-1]
        result[label]=float(valid.mean()) if valid.size else None
    return result


def two_areas(ev):
    selected=[ev.params.areaRngLbl.index(k) for k in ['all','tiny']]
    n=len(ev._paramsEval.imgIds);a=len(ev._paramsEval.areaRng)
    out=copy.copy(ev);out.params=copy.deepcopy(ev._paramsEval)
    out.params.areaRng=[out.params.areaRng[i] for i in selected]
    out.params.areaRngLbl=['all','tiny'];out._paramsEval=copy.deepcopy(out.params)
    out._evalImgs_cpp=[ev._evalImgs_cpp[(k*a+i)*n+j] for k in range(len(ev.params.catIds)) for i in selected for j in range(n)]
    return out


_WORKER_CACHE=None


def initialize_bootstrap_worker(run):
    global _WORKER_CACHE
    cells=completed_cell_paths(run)
    _WORKER_CACHE={key:two_areas(load_matches(cells[name]/'matches.pkl.gz')) for key,name in PRIMARY.items()}
    for key,ev in _WORKER_CACHE.items():
        actual=ap_values(resample_fast(ev,np.arange(548)))
        metrics=json.loads((cells[PRIMARY[key]]/'metrics.json').read_text())['overall_and_size']
        for area,value in actual.items():
            reference=next(r['map50_95'] for r in metrics if r['size']==area)
            if abs(reference-value)>1e-12:raise ValueError('Restricted cache changed primary AP')


def grouped_cell_task(task):
    cell,roles=task;cell=Path(cell)
    r=verified_cell(cell);ev=load_matches(cell/'matches.pkl.gz');rows=[]
    for role,indices in roles.items():
        sample=resample_fast(ev,indices)
        for area,value in ap_values(sample).items():
            rows.append(dict(model=r['model'],inference_size=r['inference_size'],condition=r['condition'],
                image_role=role,size=area,ap50_95=value,images=len(indices),cell=cell.name,
                evidence_sha256=sha(cell/'complete.json')))
    return r,rows


def bootstrap_batch(batch):
    return [(repeat,{k:ap_values(resample_fast(ev,ids)) for k,ev in _WORKER_CACHE.items()}) for repeat,ids in batch]


def bounded_parallel_draws(pool,tasks,budget_start,max_seconds):
    iterator=iter(tasks);pending=set()
    for _ in range(pool._max_workers):
        batch=next(iterator,None)
        if batch is not None:pending.add(pool.submit(bootstrap_batch,batch))
    while pending:
        ready,pending=wait(pending,return_when=FIRST_COMPLETED)
        for future in ready:
            yield future.result()
            if time.monotonic()-budget_start<=max_seconds:
                batch=next(iterator,None)
                if batch is not None:pending.add(pool.submit(bootstrap_batch,batch))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--frozen',type=Path,required=True)
    ap.add_argument('--out',type=Path);ap.add_argument('--trusted-local-cache',action='store_true')
    ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--max-bootstrap-hours',type=float,default=1.)
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    if not a.trusted_local_cache:raise ValueError('Explicit trust is required for locally generated pickle caches')
    frozen=json.loads(a.frozen.read_text(encoding='utf-8'))
    config=json.loads((a.run/'config.json').read_text(encoding='utf-8'))
    if config['phase']!='core' or config['frozen_sha256']!=sha(a.frozen):raise ValueError('Run/data mismatch')
    cell_map=completed_cell_paths(a.run);cells=list(cell_map.values())
    if len(cells)!=130:raise ValueError(f'Full matrix required: found {len(cells)}/130')
    out=a.out or a.run.parent.parent/'exp05_analysis'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'started.json',dict(argv=__import__('sys').argv,code_sha256=sha(__file__),
        frozen_sha256=sha(a.frozen),run_config_sha256=sha(a.run/'config.json')))
    role_indices={role:np.array([i for i,r in enumerate(frozen['images']) if r['role']==role],dtype=int)
                  for role in ['fit','calibration','holdout']}
    grouped=[];summaries=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as group_pool:
        tasks=[(str(cell),role_indices) for cell in cells]
        for count,(receipt,rows) in enumerate(group_pool.map(grouped_cell_task,tasks,chunksize=1),1):
            summaries.append(receipt);grouped.extend(rows)
            if count%10==0:print(f'grouped AP {count}/{len(cells)}',flush=True)
    write_csv(out/'grouped_metrics.csv.gz',grouped)
    save(out/'group_roles.json',dict(grouping=frozen['grouping'],
        roles={role:dict(images=len(indices),filename_prefix_groups=len({frozen['images'][i]['group_id'] for i in indices}))
               for role,indices in role_indices.items()},blind=False))
    if not set(PRIMARY.values())<=set(cell_map):raise ValueError('Primary contrast caches missing')
    points={key:{r['size']:r['map50_95'] for r in json.loads((cell_map[name]/'metrics.json').read_text())['overall_and_size'] if r['size'] in ['all','tiny']}
            for key,name in PRIMARY.items()}
    groups=sorted({r['group_id'] for r in frozen['images']})
    members={g:np.array([i for i,r in enumerate(frozen['images']) if r['group_id']==g]) for g in groups}
    timing_vectors={}
    summary_map={f'{r["model"]}_{r["inference_size"]}_{r["condition"]}':r for r in summaries}
    for key,name in PRIMARY.items():
        with (cell_map[name]/'measurements.csv').open(encoding='utf-8',newline='') as f:
            timing_vectors[key]=np.array([float(r['pipeline_ms']) for r in csv.DictReader(f)])
        if len(timing_vectors[key])!=548:raise ValueError('Primary latency image alignment failed')
    observations=[];intervals=[];absolute=[];absolute_intervals=[];boundaries=[]
    budget_start=time.monotonic();status='complete'
    pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),
        initializer=initialize_bootstrap_worker,initargs=(str(a.run),))
    for unit in ['image','filename_prefix_proxy']:
        rng=np.random.default_rng(42);draws=[];timings=[];unit_start=time.monotonic()
        tasks=[]
        with gzip.open(out/(unit+'_bootstrap_indices.jsonl.gz'),'xt',encoding='utf-8',compresslevel=1) as export:
            for repeat in range(a.bootstrap):
                ids=(rng.integers(0,548,548) if unit=='image' else
                     np.concatenate([members[g] for g in rng.choice(groups,len(groups),replace=True)]))
                export.write(json.dumps(dict(repeat=repeat,image_positions=ids.tolist()),separators=(',',':'))+'\n')
                tasks.append((repeat,ids))
        batches=[tasks[i:i+20] for i in range(0,len(tasks),20)]
        processed=0;last_print=0
        for batch in bounded_parallel_draws(pool,batches,budget_start,a.max_bootstrap_hours*3600):
            for repeat,values in batch:
                ids=tasks[repeat][1]
                for key in PRIMARY:
                    clean_key='clean640' if key in ['clean640','stress640'] else 'clean1280'
                    latency=float(np.quantile(timing_vectors[key][ids],.95))
                    for metric in ['all','tiny']:
                        ap_value,base=values[key][metric],values[clean_key][metric]
                        absolute.append(dict(unit=unit,repeat=repeat,cell=key,size=metric,ap=ap_value,
                            clean_retention=ap_value/base if ap_value is not None and base is not None and base>0 else None,
                            pipeline_p95_ms=latency))
                for contrast,weights in CONTRASTS.items():
                    for metric in ['all','tiny']:
                        delta=(sum(w*values[k][metric] for k,w in weights.items())
                               if all(values[k][metric] is not None for k in weights) else None)
                        row=dict(unit=unit,repeat=repeat,contrast=contrast,size=metric,delta_ap=delta)
                        observations.append(row);draws.append(row)
                processed+=1
            if processed-last_print>=100:
                elapsed=time.monotonic()-unit_start;last_print=processed
                print(f'bootstrap {unit} {processed}/{a.bootstrap} elapsed={elapsed:.1f}s projected={elapsed/processed*a.bootstrap:.1f}s',flush=True)
        if processed!=a.bootstrap:status='bootstrap_budget_stopped'
        for contrast,weights in CONTRASTS.items():
            for metric in ['all','tiny']:
                chosen=[r for r in draws if r['contrast']==contrast and r['size']==metric]
                valid=[r['delta_ap'] for r in chosen if r['delta_ap'] is not None]
                ci=np.quantile(valid,[.025,.975]).tolist() if len(valid)>=2 else [None,None]
                intervals.append(dict(unit=unit,contrast=contrast,size=metric,
                    delta_ap=sum(w*points[k][metric] for k,w in weights.items()),ci_low=ci[0],ci_high=ci[1],
                    valid_replicates=len(valid),undefined_replicates=len(chosen)-len(valid),requested=a.bootstrap,
                    family='eight predeclared effect estimates; marginal intervals, no multiplicity-adjusted significance claim'))
        for key,name in PRIMARY.items():
            clean_key='clean640' if key in ['clean640','stress640'] else 'clean1280'
            for metric in ['all','tiny']:
                draws=[r for r in absolute if r['unit']==unit and r['cell']==key and r['size']==metric]
                ap_draw=[r['ap'] for r in draws if r['ap'] is not None]
                retention=[r['clean_retention'] for r in draws if r['clean_retention'] is not None]
                latency=[r['pipeline_p95_ms'] for r in draws]
                if min(len(ap_draw),len(retention),len(latency))<2:continue
                ap_ci=np.quantile(ap_draw,[.025,.975]);ret_ci=np.quantile(retention,[.0125,.9875])
                lat_ci=np.quantile(latency,[.0125,.9875]);receipt=summary_map[name]
                absolute_intervals.append(dict(unit=unit,cell=key,model=receipt['model'],inference_size=receipt['inference_size'],
                    condition=receipt['condition'],size=metric,ap=points[key][metric],ap_ci_low=ap_ci[0],ap_ci_high=ap_ci[1],
                    clean_retention=points[key][metric]/points[clean_key][metric],retention_97_5_low=ret_ci[0],retention_97_5_high=ret_ci[1],
                    pipeline_p95_ms=receipt['latency_p95_ms'],latency_97_5_low=lat_ci[0],latency_97_5_high=lat_ci[1],
                    valid_retention_replicates=len(retention),requested=a.bootstrap))
                for q in [.5,.75,.9]:
                    for limit in [33.33,50.,100.]:
                        for memory in [4,6]:
                            boundaries.append(dict(unit=unit,cell=key,size=metric,clean_retention_requirement=q,
                                model=receipt['model'],inference_size=receipt['inference_size'],condition=receipt['condition'],
                                latency_budget_ms=limit,memory_budget_gib=memory,
                                state=boundary_state(ret_ci,lat_ci,receipt['peak_allocated_bytes'],q,limit,memory*1024**3) if len(retention)>=.95*a.bootstrap else 'uncertain',
                                scope='sensitivity scenarios; approximate two-criterion Bonferroni support; fixed hardware run; not mission thresholds'))
        if status!='complete':break
    pool.shutdown(wait=True)
    write_csv(out/'paired_bootstrap.csv.gz',observations)
    write_csv(out/'paired_effects.csv',intervals)
    write_csv(out/'absolute_bootstrap.csv.gz',absolute)
    write_csv(out/'absolute_intervals.csv',absolute_intervals)
    write_csv(out/'failure_regions.csv',boundaries)
    # Observed Pareto sets are descriptive; no unmeasured deployable-router claim.
    pareto=[]
    for condition in ['CLEAN']+[f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]:
        for external in [False,True]:
            rows=[r for r in summaries if r['condition']==condition and r['model'].startswith('leaf')==external]
            for r in rows:
                dominated=any(x['ap50_95']>=r['ap50_95'] and x['latency_p95_ms']<=r['latency_p95_ms']
                    and x['peak_allocated_bytes']<=r['peak_allocated_bytes'] and
                    (x['ap50_95']>r['ap50_95'] or x['latency_p95_ms']<r['latency_p95_ms'] or x['peak_allocated_bytes']<r['peak_allocated_bytes']) for x in rows)
                pareto.append(dict(model=r['model'],inference_size=r['inference_size'],condition=condition,external=external,
                    ap50_95=r['ap50_95'],latency_p95_ms=r['latency_p95_ms'],peak_allocated_bytes=r['peak_allocated_bytes'],
                    observed_pareto=not dominated,uncertainty_qualified=False,deployable_router_validated=False))
    write_csv(out/'observed_pareto.csv',pareto)
    grouped_lookup={(r['model'],r['inference_size'],r['condition'],r['image_role']):r['ap50_95']
                    for r in grouped if r['size']=='all'}
    recommendations=[]
    for external in [False,True]:
        track=[r for r in summaries if r['model'].startswith('leaf')==external]
        reference=max(grouped_lookup[(r['model'],r['inference_size'],'CLEAN','fit')]
                      for r in track if r['condition']=='CLEAN')
        for condition in ['CLEAN']+[f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]:
            for retention in [.5,.75,.9]:
                for limit in [33.33,50.,100.]:
                    for memory in [4,6]:
                        threshold=reference*retention
                        feasible=[r for r in track if r['condition']==condition and r['latency_p95_ms']<=limit
                            and r['peak_allocated_bytes']<=memory*1024**3
                            and grouped_lookup[(r['model'],r['inference_size'],condition,'fit')]>=threshold]
                        chosen=max(feasible,key=lambda r:(grouped_lookup[(r['model'],r['inference_size'],condition,'fit')],-r['latency_p95_ms'])) if feasible else None
                        held=grouped_lookup[(chosen['model'],chosen['inference_size'],condition,'holdout')] if chosen else None
                        base=grouped_lookup[('yolo26s_finetuned',640,condition,'holdout')]
                        recommendations.append(dict(external_track=external,condition=condition,clean_best_fit_ap=reference,
                            required_fraction_of_track_clean_best=retention,required_ap=threshold,latency_budget_ms=limit,memory_budget_gib=memory,
                            selected_model=chosen['model'] if chosen else None,selected_inference_size=chosen['inference_size'] if chosen else None,
                            selected_fit_ap=grouped_lookup[(chosen['model'],chosen['inference_size'],condition,'fit')] if chosen else None,
                            selected_holdout_ap=held,holdout_accuracy_requirement_met=held>=threshold if chosen else None,
                            holdout_gain_vs_fixed_yolo26s640=held-base if chosen and not external else None,
                            status='selected_using_fit_catalog' if chosen else 'no_measured_feasible_configuration',
                            scope='offline known-condition catalog; image holdout not used for selection; latency/VRAM from full unlabeled workload; no per-image router guarantee'))
    write_csv(out/'configuration_scenarios.csv',recommendations)
    save(out/'receipt.json',dict(status=status,bootstrap_requested=a.bootstrap,training_started=False,
        artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in out.iterdir() if p.is_file()},
        scope='descriptive full-val AP; measured grouped holdouts; primary paired AP intervals; external track separate'))
    print(json.dumps(dict(out=str(out),status=status)),flush=True)
    if status!='complete':raise SystemExit(2)


if __name__=='__main__':main()
