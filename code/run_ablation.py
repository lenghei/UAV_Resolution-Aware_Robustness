"""Eight component cells plus two paired source-downsampling controls."""
import argparse
import csv
import gzip
import hashlib
import json
import pickle
import time
from datetime import datetime,timezone
from pathlib import Path

import albumentations as A
from run_experiment import (PROJECT,ResearchPredictor,hardware_gate,telemetry,validate_boxes,
    YOLO,torch,cv2,np,sha,save,csv_write)
from prepare_experiment import digest,corrupt
from evaluation import VIS_NAMES,ground_truth,mapped_predictions,evaluate,fixed_recall,PROTOCOL


def component_image(bgr,s,key,component):
    seed=int(digest(['uavres-v1',42,key,3])[:8],16);transforms=[]
    if s==3:transforms.append(A.RandomBrightnessContrast(brightness_limit=(-50/255,-50/255),contrast_limit=(-.2,-.2),p=1.))
    if component in ['blur','both']:transforms.append(A.MotionBlur(blur_limit=(21,21),p=1.))
    pipeline=A.Compose(transforms,seed=seed)
    rgb=pipeline(image=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))['image']
    if component in ['noise','both']:
        noise=np.random.default_rng(seed).normal(0,5.477226,rgb.shape).astype(np.float32)
        rgb=np.clip(rgb.astype(np.float32)+noise,0,255).astype(np.uint8)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--core',type=Path,required=True)
    ap.add_argument('--frozen',type=Path,required=True);ap.add_argument('--out',type=Path);a=ap.parse_args()
    completed=list(a.core.glob('*/complete.json'))
    if len(completed)!=130:raise ValueError('Complete the 130-cell core first')
    frozen=json.loads(a.frozen.read_text(encoding='utf-8'));core_config=json.loads((a.core/'config.json').read_text())
    if core_config['frozen_sha256']!=sha(a.frozen):raise ValueError('Core/data mismatch')
    out=a.out or a.core.parent.parent/'exp07_components'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'config.json',dict(scope='eight component cells + two source-half controls; not core117',model='yolo26s_finetuned',
        sizes=[640,1280],s_levels=[1,3],components=['blur','noise'],frozen_sha256=sha(a.frozen),code_sha256=sha(__file__),
        core_config_sha256=sha(a.core/'config.json'),seed_policy='same image/T3 seed and common noise as core',
        precision='FP32',batch=1,conf=.001,iou=.7,max_det=3000,training_started=False,
        source_half='INTER_AREA to round(W/2),round(H/2), lossless PNG; compare original CLEAN; not altitude intervention'))
    records=frozen['val_records'];gt,regions=ground_truth(records,'native10')
    root=Path(frozen['dataset_root'])/'VisDrone2019-DET-val'
    variants={};source={r['id']:r for r in frozen['images']}
    for s in [1,3]:
        for component in ['blur','noise']:
            c=f'S{s}_{component}_only';directory=out/'inputs'/c;directory.mkdir(parents=True)
            variants[c]=[]
            for r in records:
                original=root/'images'/r['file_name']
                if sha(original)!=source[r['id']]['image_sha256']:raise ValueError('Source image changed')
                im=cv2.imread(str(original),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                # Verify the component implementation reconstructs the core pre-JPEG transform.
                if not np.array_equal(component_image(im,s,r['stem'],'both'),corrupt(im,f'S{s}T3',r['stem'])[0]):
                    raise ValueError('Component transform drifted from the frozen core')
                image=component_image(im,s,r['stem'],component)
                ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:raise RuntimeError('JPEG encode failure')
                path=directory/r['file_name']
                with path.open('xb') as f:f.write(encoded.tobytes())
                variants[c].append(dict(id=r['id'],file_name=r['file_name'],sha256=sha(path)))
            print('prepared '+c,flush=True)
    directory=out/'inputs/SOURCE_HALF';directory.mkdir(parents=True)
    variants['SOURCE_HALF']=[]
    for r in records:
        original=root/'images'/r['file_name']
        if sha(original)!=source[r['id']]['image_sha256']:raise ValueError('Source image changed')
        image=cv2.imread(str(original),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        width,height=max(1,round(r['width']/2)),max(1,round(r['height']/2))
        half=cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
        path=directory/(r['stem']+'.png')
        ok,encoded=cv2.imencode('.png',half)
        if not ok:raise RuntimeError('PNG encode failure')
        with path.open('xb') as f:f.write(encoded.tobytes())
        variants['SOURCE_HALF'].append(dict(id=r['id'],file_name=path.name,sha256=sha(path),width=width,height=height))
    print('prepared SOURCE_HALF',flush=True)
    save(out/'input_manifest.json',variants)
    registry=json.loads((PROJECT/'datasets/checkpoints.local.json').read_text())
    spec=next(r for r in registry if r['id']=='yolo26s_finetuned')
    if sha(spec['path'])!=spec['sha256']:raise ValueError('Weight changed')
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    hardware_gate();model=YOLO(spec['path'])
    if [model.names[i] for i in range(len(model.names))]!=VIS_NAMES:raise ValueError('Class mismatch')
    summaries=[]
    for size in [640,1280]:
        kwargs=dict(predictor=ResearchPredictor,imgsz=size,batch=1,device=0,half=False,rect=False,
            conf=.001,iou=.7,max_det=3000,verbose=False,save=False,end2end=False)
        warm=cv2.imread(str(root/'images'/records[0]['file_name']))
        for _ in range(3):model.predict(warm,**kwargs)
        for condition,images in variants.items():
            before=hardware_gate();cell=out/f'yolo26s_finetuned_{size}_{condition}';cell.mkdir()
            raw=[];times=[];start=time.perf_counter()
            with gzip.open(cell/'predictions.jsonl.gz','xt',encoding='utf-8',compresslevel=1) as export:
                for r,image in zip(records,images):
                    path=out/'inputs'/condition/image['file_name']
                    if sha(path)!=image['sha256']:raise ValueError('Ablation input changed')
                    array=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                    result=model.predict(array,**kwargs)[0];torch.cuda.synchronize();elapsed=(time.perf_counter()-tick)*1000
                    if model.predictor.last_tensor_shape!=[1,3,size,size]:raise ValueError('Network shape mismatch')
                    boxes=validate_boxes(result.boxes.data.cpu().numpy(),array.shape[1],array.shape[0])
                    if condition=='SOURCE_HALF':
                        boxes[:,[0,2]]*=r['width']/array.shape[1]
                        boxes[:,[1,3]]*=r['height']/array.shape[0]
                        boxes=validate_boxes(boxes,r['width'],r['height'])
                    times.append(dict(image_id=r['id'],model=spec['id'],inference_size=size,condition=condition,
                        pipeline_ms=elapsed,forward_ms=result.speed['inference'],
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),detections=len(boxes),
                        source_width=array.shape[1],source_height=array.shape[0],native_width=r['width'],native_height=r['height']))
                    export.write(json.dumps(dict(image_id=r['id'],input_sha256=image['sha256'],xyxy_conf_class=boxes.tolist()),separators=(',',':'))+'\n')
                    for x1,y1,x2,y2,score,cls in boxes:
                        if x2>x1 and y2>y1:raw.append(dict(image_id=r['id'],class_id=int(cls),bbox=list(map(float,[x1,y1,x2-x1,y2-y1])),score=float(score)))
            pred=mapped_predictions(raw,records,regions,'native10','finetuned')
            metrics,classes,ev=evaluate(gt,pred,frozen['quartiles']['area_pixels'],backend='fast')
            save(cell/'metrics.json',dict(protocol=PROTOCOL,overall_and_size=metrics,per_class=classes,recall_at_fixed_conf=fixed_recall(gt,pred)))
            with gzip.open(cell/'matches.pkl.gz','xb',compresslevel=1) as f:
                pickle.dump(dict(format='uavres_cpp_matches_v1',params=ev._paramsEval,image_matches=ev._evalImgs_cpp,metadata=ev._new_statistics_metadata),f,protocol=5)
            csv_write(cell/'measurements.csv',times);save(cell/'telemetry.json',dict(before=before,after=telemetry()))
            summary=dict(model=spec['id'],inference_size=size,condition=condition,images=548,ap50_95=metrics[0]['map50_95'],
                ap50=metrics[0]['map50'],wall_seconds=time.perf_counter()-start,checkpoint_sha256=spec['sha256'],
                artifacts={p.name:sha(p) for p in cell.iterdir()},status='measured',training_started=False)
            save(cell/'complete.json',summary);summaries.append(summary)
            print(f'DONE components {size} {condition} AP={summary["ap50_95"]:.5f}',flush=True)
            del ev,pred,raw
    save(out/'receipt.json',dict(status='complete',cells=10,summaries=summaries,training_started=False))
    print('RESULT '+str(out),flush=True)


if __name__=='__main__':main()
