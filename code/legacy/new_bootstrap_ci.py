"""Image-level paired bootstrap confidence intervals from saved COCO records."""
import argparse, json
from pathlib import Path
import numpy as np
from new_evaluate_ieee import coco_metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument("run_dir"); p.add_argument("--samples",type=int,default=1000); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args(); d=Path(a.run_dir); gt=json.loads((d/"ground_truth.json").read_text()); pred=json.loads((d/"predictions.json").read_text())
    ids=np.array([x["id"] for x in gt["images"]]); rng=np.random.default_rng(a.seed); values={s:[] for s in ("all","tiny","small","medium","large")}
    # Sampling duplicates requires new image/annotation IDs so COCOeval counts repeated images correctly.
    for _ in range(a.samples):
        sample=rng.choice(ids,size=len(ids),replace=True); images=[]; anns=[]; preds=[]; aid=1
        by_im={i:[] for i in ids}; by_pr={i:[] for i in ids}
        for x in gt["annotations"]: by_im[x["image_id"]].append(x)
        for x in pred: by_pr[x["image_id"]].append(x)
        imeta={x["id"]:x for x in gt["images"]}
        for new_id,old_id in enumerate(sample,1):
            im=dict(imeta[int(old_id)],id=new_id); images.append(im)
            for x in by_im[int(old_id)]: anns.append(dict(x,id=aid,image_id=new_id)); aid+=1
            for x in by_pr[int(old_id)]: preds.append(dict(x,image_id=new_id))
        boot=dict(gt,images=images,annotations=anns)
        for row in coco_metrics(boot,preds): values[row["size"]].append(row["map50_95"])
    result={k:{"mean":float(np.nanmean(v)),"ci95":[float(x) for x in np.nanpercentile(v,[2.5,97.5])]} for k,v in values.items()}
    (d/"bootstrap_ci.json").write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
