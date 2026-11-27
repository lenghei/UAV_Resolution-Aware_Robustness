"""Bounded, resumable FP32 inference and evaluation; never trains a detector."""
import argparse
import csv
import gc
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import pickle
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault('YOLO_CONFIG_DIR', str(PROJECT/'datasets/cache/ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(PROJECT/'datasets/cache/matplotlib'))
(Path(os.environ['YOLO_CONFIG_DIR'])/'Ultralytics').mkdir(parents=True, exist_ok=True)
Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from asset_audit import sha, save
from prepare_experiment import digest, CONDITIONS
from evaluation import PROTOCOL, VIS_NAMES, ground_truth, mapped_predictions, evaluate, fixed_recall
from new_ieee_predictor import IEEEDetectionPredictor


class ResearchPredictor(IEEEDetectionPredictor):
    def preprocess(self, im):
        tensor = super().preprocess(im)
        self.last_tensor_shape = list(tensor.shape)
        return tensor


def telemetry():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu,power.draw,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8)
        if r.returncode:
            return {'error': r.stderr.strip()}
        t, p, m, u = r.stdout.strip().splitlines()[0].split(',')
        return dict(temperature_c=float(t), power_w=float(p), memory_mib=float(m), utilization_percent=float(u))
    except Exception as exc:
        return {'error': repr(exc)}


def hardware_gate():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; do not silently switch device')
    if os.name == 'nt':
        import ctypes
        class Power(ctypes.Structure):
            _fields_ = [('ac', ctypes.c_byte), ('flag', ctypes.c_byte), ('percent', ctypes.c_byte),
                        ('reserved', ctypes.c_byte), ('life', ctypes.c_ulong), ('full', ctypes.c_ulong)]
        p = Power()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)) and p.ac == 0:
            raise RuntimeError('Laptop is on battery; sustained experiment stopped')
    t = telemetry()
    if t.get('temperature_c', 0) >= 86:
        raise RuntimeError('GPU temperature >=86C; stop before the next cell')
    if shutil.disk_usage(PROJECT).free < 20*1024**3:
        raise RuntimeError('Less than 20 GiB free; preserve disk headroom')
    return t


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def validate_boxes(data, width, height):
    boxes = np.asarray(data, dtype=float).reshape(-1, 6)
    if not np.isfinite(boxes).all():
        raise ValueError('Non-finite predictions')
    # Preserve finite inverted boxes in the raw export. The existing positive-
    # area conversion excludes them from matching; count the model error openly.
    if len(boxes) and (np.any(boxes[:, :4] < -.01)
        or np.any(boxes[:, [0, 2]] > width+.01) or np.any(boxes[:, [1, 3]] > height+.01)
        or np.any((boxes[:, 4] < 0) | (boxes[:, 4] > 1))
        or np.any(boxes[:, 5] != boxes[:, 5].astype(int)) or np.any((boxes[:, 5] < 0) | (boxes[:, 5] > 9))):
        raise ValueError('Prediction coordinates/class/score validation failed')
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frozen', type=Path, required=True)
    ap.add_argument('--phase', choices=['pilot', 'core'], default='pilot')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--resume', type=Path)
    ap.add_argument('--accept-geometry-amendment', action='store_true',
                    help='resume with explicit audited inverted-box handling; original outputs remain immutable')
    ap.add_argument('--pilot-receipt', type=Path)
    ap.add_argument('--models', nargs='+', default=['yolo26s_finetuned', 'yolov8s_finetuned', 'yolo11s_finetuned',
        'yolov8n_finetuned', 'yolo11n_finetuned', 'yolo26n_finetuned', 'leaf_yolo_n_external'])
    ap.add_argument('--leaf-repo', type=Path, default=PROJECT/'external/LEAF-YOLO')
    ap.add_argument('--max-hours', type=float, default=16.)
    ap.add_argument('--max-output-gib', type=float, default=50.)
    a = ap.parse_args()
    torch.set_num_threads(4); cv2.setNumThreads(1)
    np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    initial_telemetry = hardware_gate()
    frozen = json.loads(a.frozen.read_text(encoding='utf-8'))
    receipt = json.loads(a.frozen.with_name('receipt.json').read_text(encoding='utf-8'))
    if frozen['status'] != 'frozen' or receipt['frozen_sha256'] != sha(a.frozen):
        raise ValueError('Frozen data receipt mismatch')
    if frozen['degradation']['albumentations'] != importlib.metadata.version('albumentations'):
        raise ValueError('Degradation environment changed')
    all_records = frozen['val_records']
    ids = frozen['pilot_image_ids'] if a.phase == 'pilot' else [r['id'] for r in all_records]
    records = [r for r in all_records if r['id'] in ids]
    conditions = ['CLEAN'] if a.phase == 'pilot' else CONDITIONS
    registry = {r['id']:r for r in json.loads((PROJECT/'datasets/checkpoints.local.json').read_text(encoding='utf-8'))}
    source_files = [Path(__file__), Path(__file__).with_name('evaluation.py'),
                    Path(__file__).with_name('prepare_experiment.py'), Path(__file__).with_name('leaf_adapter.py')]
    source_files += [Path(__file__).parent/'legacy'/n for n in
                    ['new_ieee_protocol.py', 'new_ieee_predictor.py', 'new_coco_statistics.py']]
    config = dict(phase=a.phase, protocol=PROTOCOL, frozen_sha256=sha(a.frozen), image_ids=ids,
        models=a.models, checkpoint_sha256={m:registry[m]['sha256'] for m in a.models},
        conditions=conditions, batch=1, precision='FP32', conf=.001, nms_iou=.7, max_det=3000,
        max_nms=30000, nms_multi_label=True, square_letterbox=True, warmups_per_shape=3,
        evaluation_backend='faster-coco-eval-1.8.1; parity checked against pycocotools',
        yolo26_head='one_to_many_with_class_aware_nms', max_hours=a.max_hours,
        max_output_gib=a.max_output_gib, source_sha256={p.name:sha(p) for p in source_files})
    if any(registry[m]['external'] for m in a.models):
        config['leaf_source_files'] = json.loads((a.leaf_repo/'source_manifest.json').read_text(encoding='utf-8'))['files']
    if a.phase == 'core':
        if not a.pilot_receipt:
            raise ValueError('Core requires a completed formal pilot receipt')
        pilot = json.loads(a.pilot_receipt.read_text(encoding='utf-8'))
        pilot_source=dict(pilot['config']['source_sha256'])
        current_source=dict(config['source_sha256'])
        if a.accept_geometry_amendment and a.resume:
            pilot_source.pop('run_experiment.py',None);current_source.pop('run_experiment.py',None)
        if (pilot['status'] != 'complete' or pilot['config']['frozen_sha256'] != sha(a.frozen)
            or len(pilot['config']['image_ids']) < 16
            or any(m not in pilot['config']['models'] for m in a.models)
            or pilot_source != current_source):
            raise ValueError('Pilot did not admit this data/model/code combination')
        config['pilot_receipt_sha256'] = sha(a.pilot_receipt)
    out = a.resume or a.out or PROJECT/'datasets/local_runs'/('exp04_'+a.phase)/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if a.resume:
        old = json.loads((out/'config.json').read_text(encoding='utf-8'))
        allowed_config_hashes={digest(old)}
        if digest(old) != digest(config):
            before=json.loads(json.dumps(old));after=json.loads(json.dumps(config))
            before['source_sha256'].pop('run_experiment.py',None)
            after['source_sha256'].pop('run_experiment.py',None)
            if not a.accept_geometry_amendment or before!=after:
                raise ValueError('Resume configuration/code mismatch: create a new run')
            config['geometry_amendment']='Preserve all raw finite inverted xyxy; count explicitly; existing positive-area conversion excludes them; retain every image/GT. Other inference/evaluation sources and settings unchanged.'
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            save(out/('config_amendment_'+stamp+'.json'),config)
            for p in source_files:
                shutil.copyfile(p,out/('executed_amendment_'+stamp+'_'+p.name))
        allowed_config_hashes.add(digest(config))
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out/'config.json', config)
        for p in source_files:
            shutil.copyfile(p, out/('executed_'+p.name))
        save(out/'environment.json', dict(python=sys.version, platform=platform.platform(),
            packages={p:importlib.metadata.version(p) for p in ['torch','ultralytics','pycocotools','faster-coco-eval','numpy','opencv-python','albumentations']},
            gpu=torch.cuda.get_device_name(), total_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
            cuda=torch.version.cuda, initial_telemetry=initial_telemetry, argv=sys.argv,
            tf32=False, cudnn_benchmark=False, cudnn_deterministic=True, training_started=False))
        allowed_config_hashes={digest(config)}
    print(json.dumps(dict(run=str(out), phase=a.phase, images=len(records))), flush=True)
    gt, regions = ground_truth(records, 'native10')
    gt['info'].update(protocol=PROTOCOL)
    inputs = {r['id']:r for r in frozen['images']}
    native_root = Path(frozen['dataset_root'])/'VisDrone2019-DET-val'
    sizes = {m: ([640,960,1280] if m in ['yolov8s_finetuned','yolo11s_finetuned','yolo26s_finetuned'] else [640]) for m in a.models}
    run_start = time.monotonic(); failures=[]; completed=[]; latencies=[]
    try:
        for mid in a.models:
            spec = registry[mid]
            if sha(spec['path']) != spec['sha256']:
                raise ValueError('Checkpoint SHA mismatch')
            if spec['external']:
                from leaf_adapter import LeafAdapter
                model=LeafAdapter(spec['path'],a.leaf_repo)
            else:
                model = YOLO(spec['path'])
            if [model.names[i] for i in range(len(model.names))] != VIS_NAMES:
                raise ValueError(f'Class order mismatch: {mid}: {model.names}')
            admission_path=out/(mid+'_admission.json')
            if not admission_path.exists():
                save(admission_path,dict(checkpoint_sha256=spec['sha256'], actual_names=model.names,
                    parameters_at_admission=sum(p.numel() for p in model.model.parameters()),
                    training_imgsz_from_adjacent_args=spec.get('training_imgsz'), selected_epoch=spec.get('selected_epoch'),
                    external=spec['external'], split_exposure=spec.get('split_exposure','unknown')))
            for size in sizes[mid]:
                kwargs = dict(predictor=ResearchPredictor, imgsz=size, batch=1, device=0,
                    half=False, rect=False, conf=.001, iou=.7, max_det=3000, verbose=False, save=False)
                if mid.startswith('yolo26'):
                    kwargs['end2end'] = False
                warm = cv2.imread(str(native_root/'images'/records[0]['file_name']), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                for _ in range(3):
                    model.predict(warm, **kwargs)
                torch.cuda.synchronize()
                if not all(t.dtype == torch.float32 for t in model.model.parameters()):
                    raise ValueError('Expected FP32 parameters')
                for condition in conditions:
                    cell_key = f'{mid}_{size}_{condition}'
                    cell = out/cell_key
                    successful=[p for p in [cell,*sorted(out.glob(cell_key+'_attempt_*'))] if (p/'complete.json').is_file()]
                    if len(successful)>1:
                        raise ValueError('Duplicate successful attempts; do not select a best result')
                    if successful:
                        cell=successful[0]
                        old = json.loads((cell/'complete.json').read_text(encoding='utf-8'))
                        if old['config_sha256'] not in allowed_config_hashes:
                            raise ValueError('Completed cell belongs to another configuration')
                        for name, fingerprint in old['artifacts'].items():
                            if sha(cell/name) != fingerprint:
                                raise ValueError('Completed artifact hash mismatch')
                        completed.append(cell_key)
                        continue
                    if cell.exists():
                        # Never overwrite partial predictions; preserve failed attempt.
                        cell = out/(cell_key+'_attempt_'+datetime.now(timezone.utc).strftime('%H%M%S%f'))
                    cell.mkdir()
                    before = hardware_gate()
                    if time.monotonic()-run_start > a.max_hours*3600:
                        raise RuntimeError('Time budget reached')
                    used = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
                    if used > a.max_output_gib*1024**3:
                        raise RuntimeError('Output storage budget reached')
                    print(f'START {cell_key}', flush=True)
                    timings=[]; raw=[]; telemetry_rows=[]; started=time.perf_counter()
                    try:
                        with gzip.open(cell/'predictions.jsonl.gz', 'xt', encoding='utf-8', compresslevel=1) as export:
                            for j, rec in enumerate(records):
                                path = (native_root/'images'/rec['file_name'] if condition == 'CLEAN'
                                    else a.frozen.parent/condition/'images'/rec['file_name'])
                                expected = inputs[rec['id']]['image_sha256'] if condition == 'CLEAN' else inputs[rec['id']]['variants'][condition]['sha256']
                                if sha(path) != expected:
                                    raise ValueError('Input pixels changed after freeze')
                                label = native_root/'annotations'/(rec['stem']+'.txt')
                                if sha(label) != inputs[rec['id']]['annotation_sha256']:
                                    raise ValueError('Native annotations changed after freeze')
                                decode_start = time.perf_counter()
                                array = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                                decode_ms = (time.perf_counter()-decode_start)*1000
                                if array is None or array.shape[:2] != (rec['height'],rec['width']):
                                    raise ValueError('Decode/geometry mismatch')
                                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                                tick = time.perf_counter()
                                result = model.predict(array, **kwargs)[0]
                                torch.cuda.synchronize(); elapsed = (time.perf_counter()-tick)*1000
                                tensor_shape = model.predictor.last_tensor_shape
                                if tensor_shape != [1,3,size,size] or list(result.orig_shape) != [rec['height'],rec['width']]:
                                    raise ValueError('Network or restored native geometry mismatch')
                                boxes = validate_boxes(result.boxes.data.cpu().numpy(), rec['width'], rec['height'])
                                scale = min(size/rec['width'],size/rec['height'])
                                neww, newh = round(rec['width']*scale), round(rec['height']*scale)
                                row = dict(image_id=rec['id'], image_key=rec['stem'], group_id=inputs[rec['id']]['group_id'],
                                    role=inputs[rec['id']]['role'], model=mid, inference_size=size, condition=condition,
                                    pipeline_ms=elapsed, decode_ms=decode_ms, forward_ms=result.speed['inference'],
                                    preprocess_ms=result.speed['preprocess'], postprocess_ms=result.speed['postprocess'],
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                    detections=len(boxes), hit_global_cap=len(boxes)==3000, native_width=rec['width'], native_height=rec['height'],
                                    inverted_geometry_detections=int(np.count_nonzero(np.any(boxes[:,2:4]<boxes[:,:2],axis=1))),
                                    resize_scale=scale, resized_width=neww, resized_height=newh,
                                    pad_left=round((size-neww)/2-.1), pad_top=round((size-newh)/2-.1), tensor_shape='x'.join(map(str,tensor_shape)))
                                timings.append(row)
                                export.write(json.dumps(dict(image_id=rec['id'], input_sha256=expected,
                                    xyxy_conf_class=boxes.tolist()), separators=(',',':'),allow_nan=False)+'\n')
                                for x1,y1,x2,y2,conf,cls in boxes:
                                    if x2 > x1 and y2 > y1:
                                        raw.append(dict(image_id=rec['id'], class_id=int(cls), bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)], score=float(conf)))
                                if j % 100 == 0:
                                    t = telemetry(); telemetry_rows.append(dict(image_index=j, **t))
                                    if t.get('temperature_c',0) >= 86:
                                        raise RuntimeError('Thermal safety gate reached')
                                    print(f'  {cell_key} {j+1}/{len(records)}', flush=True)
                        csv_write(cell/'measurements.csv',timings)
                        pred = mapped_predictions(raw, records, regions, 'native10', 'finetuned', max_det=3000)
                        metrics, classes, ev = evaluate(gt,pred,frozen['quartiles']['area_pixels'],backend='fast')
                        save(cell/'metrics.json',dict(protocol=PROTOCOL, overall_and_size=metrics,per_class=classes,
                            recall_at_fixed_conf=fixed_recall(gt,pred), raw_detections=len(raw), evaluated_detections=len(pred)))
                        # Local trusted cache only: no COCO source objects or repeated box dictionaries.
                        with gzip.open(cell/'matches.pkl.gz','xb',compresslevel=1) as cache:
                            pickle.dump(dict(format='uavres_cpp_matches_v1',params=ev._paramsEval,
                                image_matches=ev._evalImgs_cpp,metadata=ev._new_statistics_metadata),cache,protocol=5)
                        save(cell/'telemetry.json',dict(before=before, during=telemetry_rows, after=telemetry()))
                        artifacts = {p.name:sha(p) for p in cell.iterdir() if p.is_file()}
                        summary = dict(status='measured',model=mid,inference_size=size,condition=condition,images=len(records),
                            config_sha256=digest(config), checkpoint_sha256=spec['sha256'], artifacts=artifacts,
                            wall_seconds=time.perf_counter()-started, ap50_95=metrics[0]['map50_95'], ap50=metrics[0]['map50'],
                            latency_median_ms=float(np.median([r['pipeline_ms'] for r in timings])),
                            latency_p95_ms=float(np.quantile([r['pipeline_ms'] for r in timings],.95)),
                            peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in timings),
                            peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in timings),
                            cap_hit_images=sum(r['hit_global_cap'] for r in timings), training_started=False)
                        summary['inverted_geometry_detections']=sum(r['inverted_geometry_detections'] for r in timings)
                        save(cell/'complete.json',summary)
                        completed.append(cell_key); latencies.append(summary)
                        print(f'DONE {cell_key} AP={summary["ap50_95"]:.5f} p95={summary["latency_p95_ms"]:.1f}ms wall={summary["wall_seconds"]:.1f}s',flush=True)
                        del ev, pred, raw; gc.collect()
                    except Exception as exc:
                        save(cell/'failure.json',dict(error=repr(exc), images_finished=len(timings),config_sha256=digest(config)))
                        raise
            del model; gc.collect(); torch.cuda.empty_cache()
        status='complete'
    except Exception as exc:
        failures.append(repr(exc)); status='stopped'
        print(f'STOPPED {exc!r}',flush=True)
    receipt_path=out/('receipt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    save(receipt_path,dict(status=status,config=config,completed=completed,failures=failures,
        measured_summaries=latencies,elapsed_seconds=time.monotonic()-run_start,training_started=False))
    print(json.dumps(dict(status=status, completed=len(completed), receipt=str(receipt_path))),flush=True)
    if status != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
