"""Explicitly bounded clean inference smoke test; never starts detector training."""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from asset_audit import sha, save

NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
         'tricycle', 'awning-tricycle', 'bus', 'motor']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', help='execute at most 18 image predictions plus 9 warmups')
    a = p.parse_args()
    if not a.run:
        print('Dry run: 3 internally finetuned s checkpoints x 3 sizes x 2 clean images; FP32 batch=1.')
        return
    project = Path(__file__).resolve().parents[2]
    os.environ['YOLO_CONFIG_DIR'] = str(project / 'datasets/cache/ultralytics')
    os.environ['MPLCONFIGDIR'] = str(project / 'datasets/cache/matplotlib')
    (Path(os.environ['YOLO_CONFIG_DIR']) / 'Ultralytics').mkdir(parents=True, exist_ok=True)
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)
    import cv2
    import torch
    from ultralytics import YOLO
    registry = json.loads((project / 'datasets/checkpoints.local.json').read_text())
    weights = [e for e in registry if e['id'] in ['yolov8s_finetuned', 'yolo11s_finetuned', 'yolo26s_finetuned']]
    if len(weights) != 3 or not torch.cuda.is_available():
        raise RuntimeError('Three local weights and CUDA are required')
    candidates = [Path('E:/ForStudy/code/VisDrone_Detection/month1/m1w3/datasets/VisDrone/VisDrone2019-DET-val'),
                  Path('E:/ForStudy/code/uavgap/datasets/VisDrone/VisDrone2019-DET-val')]
    dataset = next((d for d in candidates if (d / 'images').is_dir() and (d / 'annotations').is_dir()), None)
    if dataset is None:
        raise FileNotFoundError('Native VisDrone validation data not found')
    run = project / 'datasets/local_runs/exp02_clean_smoke' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir(parents=True, exist_ok=False)
    config = {'mode': 'engineering_smoke_only', 'sizes': [640, 960, 1280], 'batch': 1,
              'precision': 'FP32', 'images': 2, 'conf': .001, 'iou': .7, 'max_det': 500,
              'warmups_per_shape': 1, 'weights': {e['id']: e['sha256'] for e in weights}}
    manifest = {'argv': sys.argv, 'config': config,
                'config_sha256': hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
                'code_sha256': sha(__file__), 'torch': torch.__version__, 'device': torch.cuda.get_device_name(),
                'vram_total_bytes': torch.cuda.get_device_properties(0).total_memory,
                'status': 'incomplete', 'inputs': [], 'measurements': [], 'training_started': False}
    # Source labels remain native. This smoke does not claim AP or ignore-equivalent scoring.
    paths = sorted((dataset / 'images').glob('*.jpg'))[:2]
    if len(paths) != 2:
        raise ValueError('Two images are required')
    import shutil
    copied = run / 'inputs'
    copied.mkdir()
    arrays = []
    for image in paths:
        label = dataset / 'annotations' / (image.stem + '.txt')
        shutil.copyfile(image, copied / image.name)
        shutil.copyfile(label, copied / label.name)
        array = cv2.imread(str(copied / image.name), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if array is None:
            raise ValueError('Decode failed')
        arrays.append(array)
        manifest['inputs'].append({'id': image.stem, 'image_sha256': sha(image),
                                   'annotation_sha256': sha(label), 'native_shape': list(array.shape)})
    try:
        with (run / 'predictions.jsonl').open('x', encoding='utf-8') as export:
            for e in weights:
                if sha(e['path']) != e['sha256']:
                    raise ValueError('Checkpoint hash mismatch')
                model = YOLO(e['path'])
                actual_names = [model.names[i] for i in range(len(model.names))]
                if actual_names != NAMES:
                    raise ValueError(f'Class order mismatch: {e["id"]} {actual_names}')
                for size in config['sizes']:
                    kwargs = dict(imgsz=size, device=0, half=False, batch=1, rect=False,
                                  conf=config['conf'], iou=config['iou'], max_det=config['max_det'],
                                  verbose=False, save=False)
                    if e['id'].startswith('yolo26'):
                        kwargs['end2end'] = False
                    model.predict(arrays[0], **kwargs)
                    torch.cuda.synchronize()
                    for image, array in zip(paths, arrays):
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        output = model.predict(array, **kwargs)[0]
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                        if not all(t.dtype == torch.float32 for t in model.model.parameters()):
                            raise ValueError('FP32 model check failed')
                        export.write(json.dumps({'model': e['id'], 'image_id': image.stem, 'inference_size': size,
                                     'native_shape': list(output.orig_shape), 'xyxy_conf_class': output.boxes.data.cpu().tolist()}) + '\n')
                        manifest['measurements'].append({'model': e['id'], 'image_id': image.stem,
                            'inference_size': size, 'in_memory_pipeline_ms': elapsed * 1000,
                            'stage_ms': output.speed, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                            'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
                del model
                torch.cuda.empty_cache()
        manifest['status'] = 'complete_engineering_smoke_only'
    except Exception as exc:
        manifest['failure'] = repr(exc)
        raise
    finally:
        save(run / 'manifest.json', manifest)
        print(json.dumps({'run': str(run), 'status': manifest['status'], 'predictions': len(manifest['measurements'])}))


if __name__ == '__main__':
    main()
