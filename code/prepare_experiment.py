"""Freeze native labels, grouped roles, empirical bins and shared corruptions.

Creates a NEW local dataset run; never changes source images or annotations.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import albumentations as A
import cv2
import numpy as np

from asset_audit import sha, save
from evaluation import read_records, keep_outside_ignore, PROTOCOL

PROJECT = Path(__file__).resolve().parents[2]
CONDITIONS = ['CLEAN'] + [f'S{s}T{t}' for s in range(1, 4) for t in range(1, 4)]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def corrupt(bgr, condition, image_key):
    s, t = int(condition[1]), int(condition[3])
    # Common random blur/noise within each image/T level isolates S contrasts.
    seed = int(digest(['uavres-v1', 42, image_key, t])[:8], 16)
    transforms = []
    if s in (2, 3):
        brightness, contrast = ((80/255, .3) if s == 2 else (-50/255, -.2))
        transforms.append(A.RandomBrightnessContrast(brightness_limit=(brightness, brightness),
            contrast_limit=(contrast, contrast), p=1.))
    if t in (2, 3):
        k = 7 if t == 2 else 21
        transforms.append(A.MotionBlur(blur_limit=(k, k), p=1.))
    pipeline = A.Compose(transforms, seed=seed, save_applied_params=True)
    result = pipeline(image=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    rgb = result['image']
    if t == 3:
        noise = np.random.default_rng(seed).normal(0, 5.477226, rgb.shape).astype(np.float32)
        rgb = np.clip(rgb.astype(np.float32)+noise, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return out, dict(seed=seed, applied=jsonable(result.get('applied_transforms', [])),
                    noise_sigma=5.477226 if t == 3 else 0.)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, default=Path('E:/ForStudy/code/uavgap/datasets/VisDrone'))
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    out = a.out or PROJECT / 'datasets/local_runs/exp03_frozen_data' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'started.json', dict(argv=__import__('sys').argv, code_sha256=sha(__file__)))
    train_root, val_root = [a.dataset / ('VisDrone2019-DET-'+s) for s in ('train', 'val')]
    train = read_records(train_root); val = read_records(val_root)
    if (len(train), len(val)) != (6471, 548):
        raise ValueError('Unexpected split counts; investigate before admission')
    areas, train_labels = [], []
    for i, r in enumerate(train):
        regions = r['ignore_regions'] + r['other_regions']
        keep = keep_outside_ignore([o['bbox'] for o in r['objects']], regions, r['width'], r['height'])
        areas.extend(o['bbox'][2]*o['bbox'][3] for o, ok in zip(r['objects'], keep) if ok)
        train_labels.append(dict(file=r['stem']+'.txt', sha256=sha(train_root/'annotations'/(r['stem']+'.txt'))))
        if (i+1) % 1000 == 0:
            print(f'train labels {i+1}/{len(train)}', flush=True)
    q = np.quantile(np.sqrt(areas), [.25, .5, .75], method='linear')
    if not np.all(np.diff(q) > 0):
        raise ValueError('Tied quartiles: revise bins explicitly')
    # Prefixes are a conservative proxy, NOT verified scene identities.
    groups = sorted({r['stem'].split('_')[0] for r in val})
    rng = np.random.default_rng(42); rng.shuffle(groups)
    n_hold = max(1, round(.2*len(groups))); n_cal = max(1, round(.2*len(groups)))
    roles = {g: ('holdout' if i < n_hold else 'calibration' if i < n_hold+n_cal else 'fit')
             for i, g in enumerate(groups)}
    fit = [r for r in val if roles[r['stem'].split('_')[0]] == 'fit']
    # Select pilot on development groups only; max one image per proxy group first.
    pilot, seen = [], set()
    for r in sorted(fit, key=lambda r: digest(['pilot', r['stem']])):
        g = r['stem'].split('_')[0]
        if g not in seen:
            pilot.append(r['id']); seen.add(g)
        if len(pilot) == 24:
            break
    if len(pilot) < 16:
        raise ValueError('Insufficient independent development proxy groups for pilot')
    manifest = dict(protocol=PROTOCOL, dataset_root=str(a.dataset.resolve()), conditions=CONDITIONS,
        source_exposure='val previously used for detector selection; not a blind benchmark',
        grouping='filename_prefix_proxy_unverified_scene_identity', seed=42,
        quartiles=dict(sqrt_area_pixels=q.tolist(), area_pixels=(q*q).tolist(),
            eligible_train_objects=len(areas), fit_split='train', method='linear',
            source_annotations_sha256=digest(train_labels)),
        train_clipped_annotations=sum(r['clipped_annotations'] for r in train),
        excluded_zero_area_train_rows=[dict(file=r['stem']+'.txt', **row) for r in train for row in r['excluded_zero_area_rows']],
        train_annotation_manifest=train_labels, val_records=val, pilot_image_ids=pilot,
        degradation=dict(albumentations=A.__version__, numpy=np.__version__, opencv=cv2.__version__,
            jpeg_quality=95, color='decode BGR -> RGB -> BGR', seed_policy='SHA256(master42,image,T); common random numbers across S',
            original_parameters_source='m1w3/run_data_pipeline.py',
            original_source_sha256=sha('E:/ForStudy/code/VisDrone_Detection/month1/m1w3/run_data_pipeline.py'),
            historical_pixels_reused=False, historical_bitwise_equivalence_claimed=False),
        code_sha256={p.name:sha(p) for p in (Path(__file__), Path(__file__).with_name('evaluation.py'))},
        images=[], training_started=False)
    paths = {c: out / c / 'images' for c in CONDITIONS if c != 'CLEAN'}
    for d in paths.values():
        d.mkdir(parents=True)
    for i, rec in enumerate(val, 1):
        clean = val_root/'images'/rec['file_name']
        bgr = cv2.imread(str(clean), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or list(bgr.shape[:2]) != [rec['height'], rec['width']]:
            raise ValueError('Image decode/geometry mismatch')
        row = dict(id=rec['id'], file_name=rec['file_name'], group_id=rec['stem'].split('_')[0],
            role=roles[rec['stem'].split('_')[0]], image_sha256=sha(clean),
            annotation_sha256=sha(val_root/'annotations'/(rec['stem']+'.txt')), variants={})
        for c, directory in paths.items():
            image, applied = corrupt(bgr, c, rec['stem'])
            dest = directory/rec['file_name']
            ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError('JPEG encode failed')
            with dest.open('xb') as f:
                f.write(encoded.tobytes())
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            row['variants'][c] = dict(sha256=sha(dest), bytes=dest.stat().st_size,
                decoded_sha256=hashlib.sha256(decoded.tobytes()).hexdigest(), **applied)
        manifest['images'].append(row)
        if i % 25 == 0 or i == len(val):
            print(f'materialized {i}/{len(val)} images x 9', flush=True)
    manifest['status'] = 'frozen'
    save(out/'frozen.json', manifest)
    save(out/'receipt.json', dict(frozen_sha256=sha(out/'frozen.json'), images=len(val), variants=9*len(val)))
    print(json.dumps(dict(out=str(out), sha256=sha(out/'frozen.json'), quartiles=q.tolist(), pilot=len(pilot))), flush=True)


if __name__ == '__main__':
    main()
