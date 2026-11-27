"""Check accelerated metrics against every stored formal reference-pilot row."""
import argparse
import gzip
import json
import time
from pathlib import Path
from asset_audit import save, sha
from evaluation import ground_truth, mapped_predictions, evaluate


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--frozen',type=Path,required=True)
    ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    frozen=json.loads(a.frozen.read_text(encoding='utf-8'))
    records=[r for r in frozen['val_records'] if r['id'] in frozen['pilot_image_ids']]
    gt,regions=ground_truth(records,'native10');errors=[];fields=0;start=time.perf_counter()
    for cell in sorted(a.pilot.iterdir()):
        if not (cell/'complete.json').is_file():continue
        raw=[]
        with gzip.open(cell/'predictions.jsonl.gz','rt',encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)
                for x1,y1,x2,y2,score,cls in r['xyxy_conf_class']:
                    if x2>x1 and y2>y1:raw.append(dict(image_id=r['image_id'],class_id=int(cls),bbox=[x1,y1,x2-x1,y2-y1],score=score))
        pred=mapped_predictions(raw,records,regions,'native10','finetuned')
        metrics,classes,ev=evaluate(gt,pred,frozen['quartiles']['area_pixels'],backend='fast')
        old=json.loads((cell/'metrics.json').read_text())
        for before,after in zip(old['overall_and_size']+old['per_class'],metrics+classes):
            for k,v in before.items():
                fields+=1
                if isinstance(v,float):
                    if abs(v-after[k])>1e-12:errors.append([cell.name,k,v,after[k]])
                elif v!=after[k]:errors.append([cell.name,k,v,after[k]])
        print('checked '+cell.name,flush=True)
        del ev,pred,raw
    result=dict(status='passed' if not errors else 'failed',reference='pycocotools2.0.11',
        accelerated='faster-coco-eval1.8.1',tolerance=1e-12,compared_fields=fields,errors=errors,
        pilot_scope='13 settings x24 development images; class/size metrics',
        frozen_sha256=sha(a.frozen),code_sha256=sha(__file__),elapsed_seconds=time.perf_counter()-start)
    save(a.out,result);print(json.dumps(result),flush=True)
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
