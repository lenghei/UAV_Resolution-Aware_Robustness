"""Retrospective equal-cost configuration sampling with dual held-out evidence.

FlamaPy validates/counts/samples the acquisition space. Only measured fit-group
AP can train a surrogate or guide active acquisition. Configuration test cells
and holdout-image AP never enter acquisition. This is not an online deployment
experiment or a claim that t-wise coverage predicts AP.
"""
import argparse
import csv
import gzip
import importlib.metadata
import inspect
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from asset_audit import save, sha
from check_feature_models import (UVLReader,FmToPysat,PySATConfigurations,
    PySATConfigurationsNumber,PySATTWiseSampling,pair_targets)
from analyze_experiment import write_csv
from run_records import completed_cell_paths

MODEL_FEATURES=dict(YOLOv8sT1280='yolov8s_finetuned',YOLO11sT1280='yolo11s_finetuned',
    YOLO26sT1280='yolo26s_finetuned',YOLOv8nT640='yolov8n_finetuned',
    YOLO11nT640='yolo11n_finetuned',YOLO26nT640='yolo26n_finetuned',LEAFNExternal='leaf_yolo_n_external')
S_FEATURES=['S1Native','S2BrightContrast','S3DarkContrast']
T_FEATURES=['T1NoBlur','T2Motion7','T3Motion21Noise']


def identity(features):
    model=next(v for k,v in MODEL_FEATURES.items() if k in features)
    size=next(n for n in [640,960,1280] if 'Infer'+str(n) in features)
    s=next(i+1 for i,v in enumerate(S_FEATURES) if v in features)
    t=next(i+1 for i,v in enumerate(T_FEATURES) if v in features)
    return model,size,f'S{s}T{t}'


def ridge_predict(x,y,chosen):
    chosen=np.asarray(chosen,dtype=int)
    penalty=np.eye(x.shape[1]);penalty[0,0]=0
    coefficients=np.linalg.solve(x[chosen].T@x[chosen]+penalty,x[chosen].T@y[chosen])
    # AP has a known [0,1] range; the bound does not use any held-out labels.
    return np.clip(x@coefficients,0.,1.)


def design(keys,interaction=True):
    models=sorted({k[0] for k in keys});rows=[]
    for model,size,condition in keys:
        s=[float(condition[1]=='2'),float(condition[1]=='3')]
        t=[float(condition[3]=='2'),float(condition[3]=='3')]
        r=[float(size==960),float(size==1280)]
        one=[float(model==m) for m in models]
        row=[1.,*one,*r,*s,*t]
        if interaction:
            row += [a*b for left,right in [(r,s),(r,t),(s,t),(one,r)] for a in left for b in right]
        rows.append(row)
    return np.asarray(rows)


def acquire(method,pool,initial,cost,budget,x,y,rng,twise_order):
    """Receives fit labels only. No test/holdout targets exist in this interface."""
    chosen=list(initial);spent=float(cost[chosen].sum());remaining=set(pool)-set(chosen)
    if spent>budget:raise ValueError('Common initial acquisition exceeds budget')
    priorities=list(twise_order)+list(rng.permutation(sorted(remaining)))
    random_order=list(rng.permutation(sorted(remaining)))
    while remaining:
        feasible=[i for i in sorted(remaining) if cost[i]+spent<=budget+1e-9]
        if not feasible:break
        if method=='random':
            pick=next(i for i in random_order if i in feasible)
        elif method=='twise':
            pick=next(i for i in priorities if i in feasible)
        elif method=='active':
            ensemble=[]
            for _ in range(16):
                boot=rng.choice(chosen,len(chosen),replace=True)
                ensemble.append(ridge_predict(x,y,boot)[feasible])
            uncertainty=np.std(ensemble,axis=0)
            distance=np.min(((x[feasible,None,:]-x[chosen][None,:,:])**2).sum(2),axis=1)
            score=(uncertainty+1e-4*np.sqrt(distance))/np.sqrt(cost[feasible])
            pick=feasible[int(np.argmax(score))]
        else:raise ValueError('Unknown sampler')
        chosen.append(pick);remaining.remove(pick);spent+=cost[pick]
    return chosen,spent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--grouped',type=Path,required=True)
    ap.add_argument('--out',type=Path);ap.add_argument('--repeats',type=int,default=20);a=ap.parse_args()
    out=a.out or a.run.parent.parent/'exp06_sampling'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if (out/'sampling_design.json').is_file():
        previous=json.loads((out/'sampling_design.json').read_text())
        if (previous.get('status')=='complete' and previous.get('code_sha256')==sha(__file__)
            and previous.get('grouped_sha256')==sha(a.grouped)
            and previous.get('source_receipts')=={k:sha(v/'complete.json') for k,v in completed_cell_paths(a.run).items()}
            and all(sha(out/name)==value for name,value in previous.get('artifacts',{}).items())):
            print('REUSED verified sampling analysis '+str(out),flush=True);return
        raise ValueError('Existing sampling analysis does not match inputs/code')
    out.mkdir(parents=True,exist_ok=False)
    with gzip.open(a.grouped,'rt',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    targets={(r['model'],int(r['inference_size']),r['condition'],r['image_role']):float(r['ap50_95'])
             for r in rows if r['size']=='all' and r['condition']!='CLEAN'}
    base=Path(__file__).parent/'feature_models/fm_joint.uvl'
    fm=UVLReader(str(base)).transform();sat=FmToPysat(fm).transform()
    configs=PySATConfigurations().execute(sat).get_result()
    selected=[{str(k) for k,v in c.elements.items() if v} for c in configs]
    keyed={identity(features):features for features in selected}
    keys=sorted(keyed);index={key:i for i,key in enumerate(keys)}
    if len(keys)!=117:raise ValueError('Expected 117 legal degraded cells')
    settings=sorted({k[:2] for k in keys});rng=np.random.default_rng(42)
    test_keys=[(m,s,f'S{int(c[1])}T{int(c[3])}') for m,s in settings
               for c in [rng.choice([f'S{i}T{j}' for i in range(1,4) for j in range(1,4) if (i,j)!=(1,1)])]]
    test={index[k] for k in test_keys};pool=sorted(set(range(117))-test)
    clauses=[]
    for key in test_keys:
        m,size,c=key;mf=next(k for k,v in MODEL_FEATURES.items() if v==m)
        clauses.append(f'\t!({mf} & Infer{size} & {S_FEATURES[int(c[1])-1]} & {T_FEATURES[int(c[3])-1]})')
    restricted=base.read_text(encoding='utf-8')+'\n'+'\n'.join(clauses)+'\n'
    (out/'acquisition_space.uvl').write_bytes(restricted.encode('utf-8'))
    sub=UVLReader(str(out/'acquisition_space.uvl')).transform();subsat=FmToPysat(sub).transform()
    admitted=PySATConfigurations().execute(subsat).get_result()
    sample=PySATTWiseSampling(2).execute(subsat).get_result()
    features=sorted(f.name for f in sub.get_features())
    legal_pairs=pair_targets(admitted,features);sample_pairs=pair_targets(sample,features)
    if PySATConfigurationsNumber().execute(subsat).get_result()!=104 or legal_pairs!=sample_pairs:
        raise ValueError('Restricted-space validation/coverage failed')
    twise=[index[identity({str(k) for k,v in c.elements.items() if v})] for c in sample]
    if not set(twise)<=set(pool):raise ValueError('Holdout configuration leaked into sample')
    pairsets={i:{(aa,aa in keyed[keys[i]],bb,bb in keyed[keys[i]]) for aa,bb in itertools.combinations(features,2)} for i in pool}
    def factor_pairs(key):
        values=[key[0],key[1],key[2][1],key[2][3]]
        return {(a,values[a],b,values[b]) for a,b in itertools.combinations(range(4),2)}
    factor_sets={i:factor_pairs(keys[i]) for i in pool}
    factor_targets=set().union(*factor_sets.values())
    initial=sorted(index[(m,640,'S1T1')] for m in sorted(set(k[0] for k in keys)))
    cost=np.zeros(117);cells=completed_cell_paths(a.run)
    for i,k in enumerate(keys):
        cell=cells[f'{k[0]}_{k[1]}_{k[2]}']
        r=json.loads((cell/'complete.json').read_text(encoding='utf-8'))
        cost[i]=r['wall_seconds']
    fit=np.array([targets[(*k,'fit')] for k in keys])
    holdout=np.array([targets[(*k,'holdout')] for k in keys])
    x=design(keys,True);plain=design(keys,False)
    resolution=np.array([[1.,float(k[1]==960),float(k[1]==1280)] for k in keys])
    trials=[];queries=[];predict_rows=[]
    test_ids=sorted(test);total=cost[pool].sum()
    for repeat in range(a.repeats):
        for fraction in [.15,.25,.4,.6]:
            budget=fraction*total
            if cost[initial].sum()>budget:continue
            for method in ['random','twise','active']:
                rng=np.random.default_rng(42+repeat)
                order=list(rng.permutation(twise))
                chosen,spent=acquire(method,pool,initial,cost,budget,x,fit,rng,order)
                coverage=len(set().union(*(pairsets[i] for i in chosen)) & legal_pairs)/len(legal_pairs)
                factor_coverage=len(set().union(*(factor_sets[i] for i in chosen)))/len(factor_targets)
                for model,design_matrix in [('mean',np.ones((117,1))),('resolution_only',resolution),('no_interaction_ridge',plain),('interaction_ridge',x)]:
                    predictions=ridge_predict(design_matrix,fit,chosen)
                    error=predictions[test_ids]-holdout[test_ids]
                    trials.append(dict(repeat=repeat,budget_fraction=fraction,method=method,surrogate=model,
                        budget_seconds=float(budget),spent_seconds=spent,queries=len(chosen),signed_pair_coverage=coverage,factor_pair_coverage=factor_coverage,
                        holdout_mae=float(np.abs(error).mean()),holdout_rmse=float(np.sqrt((error*error).mean())),test_configurations=len(test_ids)))
                for order_id,i in enumerate(chosen):
                    queries.append(dict(repeat=repeat,budget_fraction=fraction,method=method,order=order_id,
                        model=keys[i][0],inference_size=keys[i][1],condition=keys[i][2],fit_ap=float(fit[i]),cost_seconds=float(cost[i])))
        print(f'sampling repetition {repeat+1}/{a.repeats}',flush=True)
    for model,dx in [('mean',np.ones((117,1))),('resolution_only',resolution),('no_interaction_ridge',plain),('interaction_ridge',x)]:
        predicted=ridge_predict(dx,fit,pool)
        for i in test_ids:
            predict_rows.append(dict(surrogate=model,model=keys[i][0],inference_size=keys[i][1],condition=keys[i][2],
                predicted_fit_population_ap=float(predicted[i]),measured_holdout_ap=float(holdout[i]),error=float(predicted[i]-holdout[i])))
    write_csv(out/'sampling_trials.csv',trials);write_csv(out/'query_sequences.csv.gz',queries)
    write_csv(out/'surrogate_holdout.csv',predict_rows)
    save(out/'sampling_design.json',dict(status='complete',legal_full_space=117,acquisition_space=104,
        configuration_holdout=test_keys,common_initial=[keys[i] for i in initial],twise_sample=[keys[i] for i in twise],
        signed_pair_targets=len(legal_pairs),factor_value_pair_targets=len(factor_targets),twise_coverage=1.,seed=42,repeats=a.repeats,
        cost_definition='observed cell wall seconds including inference/evaluation/export, excluding model load and shape warmup; same retrospective catalog for all samplers; not prospective cost discovery',
        validation='fixed unseen configurations evaluated on disjoint filename-prefix image holdout; fit labels only for acquisition',
        proxy_group_identity='unverified scene proxy',predictor='fixed ridge lambda1; unpenalized intercept; AP predictions clipped to [0,1]; no detector training',
        active='16 bootstrap ridge fits; std plus fixed distance exploration divided by sqrt cost',
        uncertainty='selection-seed variation only; not a confidence interval over datasets',
        flamapy_versions={p:importlib.metadata.version(p) for p in ['flamapy-fw','flamapy-fm','flamapy-sat']},
        local_twise_module_sha256=sha(inspect.getfile(PySATTWiseSampling)),
        uvl_sha256=sha(out/'acquisition_space.uvl'),grouped_sha256=sha(a.grouped),code_sha256=sha(__file__),
        source_receipts={k:sha(v/'complete.json') for k,v in cells.items()},
        artifacts={name:sha(out/name) for name in ['sampling_trials.csv','query_sequences.csv.gz','surrogate_holdout.csv','acquisition_space.uvl']}))
    print('RESULT '+str(out),flush=True)


if __name__=='__main__':main()
