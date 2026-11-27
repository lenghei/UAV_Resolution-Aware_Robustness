"""Development-only dense-cap sensitivity. Preserve every new prediction."""
import argparse
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from run_experiment import (PROJECT, ResearchPredictor, hardware_gate, validate_boxes,
    telemetry, YOLO, torch, cv2, np, sha, save)
from evaluation import VIS_NAMES, ground_truth, mapped_predictions, evaluate
from leaf_adapter import LeafAdapter


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--frozen',type=Path,required=True);a=ap.parse_args()
    f=json.loads(a.frozen.read_text(encoding='utf-8'))
    records=[r for r in f['val_records'] if r['id'] in f['pilot_image_ids']]
    gt,regions=ground_truth(records,'native10')
    registry={r['id']:r for r in json.loads((PROJECT/'datasets/checkpoints.local.json').read_text())}
    out=PROJECT/'datasets/local_runs/exp04_cap_check'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    configs=[('yolo26s_finetuned',640),('yolo26s_finetuned',1280),('yolov8s_finetuned',1280),('leaf_yolo_n_external',640)]
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    hardware_gate(); results=[]
    for mid,size in configs:
        spec=registry[mid]
        if sha(spec['path'])!=spec['sha256']:raise ValueError('Weight hash mismatch')
        model=LeafAdapter(spec['path'],PROJECT/'external/LEAF-YOLO') if spec['external'] else YOLO(spec['path'])
        if [model.names[i] for i in range(len(model.names))]!=VIS_NAMES:raise ValueError('Class mismatch')
        kwargs=dict(predictor=ResearchPredictor,imgsz=size,batch=1,device=0,half=False,rect=False,
            conf=.001,iou=.7,max_det=10000,verbose=False,save=False)
        if mid.startswith('yolo26'):kwargs['end2end']=False
        root=Path(f['dataset_root'])/'VisDrone2019-DET-val/images'
        warm=cv2.imread(str(root/records[0]['file_name']))
        for _ in range(3):model.predict(warm,**kwargs)
        raw=[];counts=[]
        with gzip.open(out/f'{mid}_{size}_predictions.jsonl.gz','xt',encoding='utf-8') as export:
            for r in records:
                image=cv2.imread(str(root/r['file_name']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                pred=model.predict(image,**kwargs)[0]
                boxes=validate_boxes(pred.boxes.data.cpu().numpy(),r['width'],r['height'])
                export.write(json.dumps(dict(image_id=r['id'],xyxy_conf_class=boxes.tolist()),separators=(',',':'))+'\n')
                counts.append(len(boxes))
                for x1,y1,x2,y2,score,cls in boxes:
                    if x2>x1 and y2>y1:raw.append(dict(image_id=r['id'],class_id=int(cls),bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],score=float(score)))
        row=dict(model=mid,inference_size=size,images=len(records),raw_cap=10000,
            saturated_images=sum(n==10000 for n in counts),maximum_raw_detections=max(counts),metrics=[])
        for cap in [3000,10000]:
            pred=mapped_predictions(raw,records,regions,'native10','finetuned',max_det=cap)
            metrics,_,ev=evaluate(gt,pred,f['quartiles']['area_pixels'],max_det=cap)
            row['metrics'].append(dict(cap=cap,ap50_95=metrics[0]['map50_95'],ap50=metrics[0]['map50'],ar=metrics[0]['ar50_95']))
            del ev
        row['ap_difference_10000_minus_3000']=row['metrics'][1]['ap50_95']-row['metrics'][0]['ap50_95']
        results.append(row);print(json.dumps(row),flush=True)
        del model;torch.cuda.empty_cache()
    save(out/'results.json',dict(status='complete',scope='development pilot only; not full-matrix sensitivity',
        frozen_sha256=sha(a.frozen),code_sha256=sha(__file__),results=results,
        prediction_artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.glob('*.gz')},training_started=False))
    print('RESULT '+str(out/'results.json'),flush=True)


if __name__=='__main__':main()
