"""Empirical effective-pixel recall curves from measured predictions, not AP.

Deciles are fitted to eligible TRAIN objects projected to the three configured
square input sizes. They are descriptive data bins, never universal thresholds.
"""
import argparse
import gzip
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
from asset_audit import save,sha
from evaluation import read_records,ground_truth,keep_outside_ignore
from analyze_experiment import write_csv
from run_records import completed_cell_paths


def matched_gt(boxes,classes,detections,threshold=.25):
    """Return score-ordered class-aware one-to-one GT matching at IoU .5."""
    matched=np.zeros(len(boxes),dtype=bool)
    detections=np.asarray(detections,dtype=float).reshape(-1,6)
    for d in detections[np.argsort(-detections[:,4],kind='mergesort')]:
        if d[4]<threshold:continue
        ids=np.flatnonzero((classes==int(d[5])+1)&~matched)
        if not len(ids):continue
        b=boxes[ids];left=np.maximum(b[:,:2],d[:2]);right=np.minimum(b[:,:2]+b[:,2:],d[2:4])
        inter=np.maximum(0,right-left).prod(1);area=(d[2]-d[0])*(d[3]-d[1])
        iou=inter/(b[:,2:].prod(1)+area-inter)
        best=int(np.argmax(iou))
        if iou[best]>=.5:matched[ids[best]]=True
    return matched


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--frozen',type=Path,required=True);ap.add_argument('--out',type=Path);a=ap.parse_args()
    cells=list(completed_cell_paths(a.run).values())
    if len(cells)!=130:raise ValueError('Completed core required')
    frozen=json.loads(a.frozen.read_text(encoding='utf-8'))
    out=a.out or a.run.parent.parent/'exp08_pixel_scale'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if (out/'receipt.json').is_file():
        previous=json.loads((out/'receipt.json').read_text())
        if (previous.get('status')=='complete' and previous.get('code_sha256')==sha(__file__)
            and previous.get('frozen_sha256')==sha(a.frozen)
            and previous.get('source_receipts')=={p.name:sha(p/'complete.json') for p in cells}
            and all(sha(out/name)==value for name,value in previous.get('artifacts',{}).items())):
            print('REUSED verified pixel-scale analysis '+str(out),flush=True);return
        raise ValueError('Existing pixel analysis does not match inputs/code')
    out.mkdir(parents=True,exist_ok=False)
    root=Path(frozen['dataset_root'])/'VisDrone2019-DET-train'
    for row in frozen['train_annotation_manifest']:
        if sha(root/'annotations'/row['file'])!=row['sha256']:raise ValueError('Training annotation changed')
    train=read_records(root);train_gt,_=ground_truth(train,'native10');geometry={r['id']:r for r in train}
    train_geometry=[[r['file_name'],r['width'],r['height']] for r in train]
    effective=[]
    for ann in train_gt['annotations']:
        r=geometry[ann['image_id']]
        for size in [640,960,1280]:
            scale=min(size/r['width'],size/r['height'])
            ratio_x,ratio_y=round(r['width']*scale)/r['width'],round(r['height']*scale)/r['height']
            effective.append(np.sqrt(ann['area']*ratio_x*ratio_y))
    cuts=np.quantile(effective,np.arange(1,10)/10,method='linear')
    representatives=np.quantile(effective,np.arange(.05,1.,.1),method='linear')
    if not np.all(np.diff(cuts)>0):raise ValueError('Tied effective-pixel deciles require explicit revision')
    save(out/'pixel_bin_definition.json',dict(method='linear train pooled effective sqrt-area deciles; actual rounded resize width/height ratios',
        cutpoints_pixels=cuts.tolist(),representative_pixels=representatives.tolist(),
        representative_definition='train pooled 5th,15th,...,95th percentiles; display positions, not thresholds',
        projection_sizes=[640,960,1280],confidence=.25,iou=.5,
        gt_eligibility='same native10 ignore-union protocol as primary AP',
        train_annotation_manifest_sha256=frozen['quartiles']['source_annotations_sha256'],
        train_image_geometry=train_geometry,
        no_universal_pixel_threshold_claim=True,metric='object-micro recall, not AP or class-macro AR',code_sha256=sha(__file__)))
    del train_gt,train,effective
    records=frozen['val_records'];gt,regions=ground_truth(records,'native10')
    per_image={r['id']:[] for r in records}
    for ann in gt['annotations']:per_image[ann['image_id']].append(ann)
    rng=np.random.default_rng(42)
    weights=np.array([np.bincount(rng.integers(0,548,548),minlength=548) for _ in range(2000)],dtype=float)
    aggregates=[];image_rows=[];checks=0
    for ci,cell in enumerate(cells,1):
        receipt=json.loads((cell/'complete.json').read_text());path=cell/'predictions.jsonl.gz'
        if sha(path)!=receipt['artifacts']['predictions.jsonl.gz']:raise ValueError('Prediction changed')
        size=receipt['inference_size'];counts=np.zeros((548,10),dtype=int);tp=np.zeros_like(counts)
        class_gt=np.zeros(10,dtype=int);class_tp=np.zeros(10,dtype=int)
        with gzip.open(path,'rt',encoding='utf-8') as f:
            for line in f:
                result=json.loads(line);iid=result['image_id'];r=records[iid-1]
                if r['id']!=iid:raise ValueError('Image position assumption invalid')
                truth=per_image[iid];boxes=np.array([g['bbox'] for g in truth],dtype=float).reshape(-1,4)
                cls=np.array([g['category_id'] for g in truth],dtype=int)
                det=np.asarray(result['xyxy_conf_class'],dtype=float).reshape(-1,6)
                det=det[(det[:,2]>det[:,0])&(det[:,3]>det[:,1])]
                xywh=np.column_stack([det[:,:2],det[:,2:4]-det[:,:2]])
                keep=keep_outside_ignore(xywh.tolist(),regions[iid],r['width'],r['height'])
                matched=matched_gt(boxes,cls,det[keep])
                scale=min(size/r['width'],size/r['height'])
                ratio_x,ratio_y=round(r['width']*scale)/r['width'],round(r['height']*scale)/r['height']
                effective=np.sqrt(boxes[:,2:].prod(1)*ratio_x*ratio_y)
                bins=np.searchsorted(cuts,effective,side='right')
                counts[iid-1]=np.bincount(bins,minlength=10)
                tp[iid-1]=np.bincount(bins[matched],minlength=10)
                class_gt+=np.bincount(cls,minlength=11)[1:];class_tp+=np.bincount(cls[matched],minlength=11)[1:]
        reference=json.loads((cell/'metrics.json').read_text())['recall_at_fixed_conf']['per_class']
        for row in reference:
            if class_gt[row['category_id']-1]!=row['gt'] or class_tp[row['category_id']-1]!=row['matched']:
                raise ValueError('Independent scale matching disagrees with core fixed-recall counts')
            checks+=1
        numerator=weights@tp;denominator=weights@counts
        sampled=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)
        for b in range(10):
            n=int(counts[:,b].sum());hits=int(tp[:,b].sum());valid=sampled[:,b][np.isfinite(sampled[:,b])]
            ci_low,ci_high=(np.quantile(valid,[.025,.975]) if len(valid)>=1900 else [None,None])
            aggregates.append(dict(model=receipt['model'],inference_size=size,condition=receipt['condition'],pixel_bin=b,
                lower_pixels=0. if b==0 else cuts[b-1],upper_pixels=None if b==9 else cuts[b],
                gt=n,matched=hits,recall=hits/n if n else None,ci_low=ci_low,ci_high=ci_high,valid_bootstrap=len(valid),
                interval_status='reported' if len(valid)>=1900 else 'insufficient_nonempty_bootstrap_draws'))
            for i in np.flatnonzero(counts[:,b]):
                image_rows.append(dict(model=receipt['model'],inference_size=size,condition=receipt['condition'],
                    image_id=int(i)+1,pixel_bin=b,gt=int(counts[i,b]),matched=int(tp[i,b])))
        if ci%10==0:print(f'effective-pixel recall {ci}/{len(cells)}',flush=True)
    write_csv(out/'pixel_recall.csv',aggregates);write_csv(out/'pixel_image_counts.csv.gz',image_rows)
    save(out/'receipt.json',dict(status='complete',core_cells=130,bootstrap=2000,seed=42,matched_class_count_checks=checks,
        code_sha256=sha(__file__),source_receipts={p.name:sha(p/'complete.json') for p in cells},
        artifacts={name:sha(out/name) for name in ['pixel_recall.csv','pixel_image_counts.csv.gz','pixel_bin_definition.json']},
        frozen_sha256=sha(a.frozen),confidence=.25,iou=.5,training_started=False,
        uncertainty='image bootstrap; marginal intervals; object-micro recall; prefix-cluster AP checked separately'))
    print('RESULT '+str(out),flush=True)


if __name__=='__main__':main()
