"""Dataset/label protocol for the post-training benchmark (original pixels)."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VIS_NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
             'tricycle', 'awning-tricycle', 'bus', 'motor']
COMMON_NAMES = ['person', 'car', 'bus', 'truck', 'motorcycle', 'bicycle']
# Zero-based detector class -> one-based common COCO evaluation category.
VIS_TO_COMMON = {0: 1, 3: 2, 8: 3, 5: 4, 9: 5, 2: 6}
COCO_TO_COMMON = {0: 1, 2: 2, 5: 3, 7: 4, 3: 5, 1: 6}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}
VERSION = 'ieee_v3_original_pixels_strict_common6_ignore_union'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    text = json.dumps(
        value,
        indent=None if compact else 2,
        separators=(',', ':') if compact else None,
        ensure_ascii=False,
        allow_nan=False,
    )
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def keep_outside_ignore(boxes, regions, width, height, threshold=0.5):
    """Ignore boxes with >=50% pixel coverage by the union of ignored rectangles.

    This explicitly documented COCO-style protocol uses floor/ceil rasterization;
    it is not a bit-identical port of the MATLAB VisDrone challenge evaluator.
    """
    if not boxes:
        return np.zeros(0, dtype=bool)
    if not regions:
        return np.ones(len(boxes), dtype=bool)
    def raster(values):
        v = np.asarray(values, dtype=np.float64).reshape(-1, 4)
        a = np.floor(v[:, :2]).astype(int)
        b = np.ceil(v[:, :2] + v[:, 2:]).astype(int)
        a = np.clip(a, [0, 0], [width, height])
        b = np.clip(b, [0, 0], [width, height])
        return a, b
    mask = np.zeros((height, width), np.uint8)
    left, right = raster(regions)
    for (x1, y1), (x2, y2) in zip(left, right):
        mask[y1:y2, x1:x2] = 1
    integral = cv2.integral(mask, sdepth=cv2.CV_32S)
    left, right = raster(boxes)
    x1, y1 = left.T
    x2, y2 = right.T
    covered = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
    area = (x2 - x1) * (y2 - y1)
    return (area > 0) & (covered / np.maximum(area, 1) < threshold)


def load_dataset(cfg, limit=0):
    source = Path(cfg['raw_val'])
    clean = source / 'images'
    paths = sorted(p for p in clean.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(paths) != int(cfg.get('expected_images', 548)):
        raise ValueError(f'Expected full validation split, found {len(paths)} images')
    wanted = {p.stem for p in paths}
    matrix = Path(cfg['dataset_root'])
    # Full correspondence checked even for a smoke run; geometry checked by Pillow.
    manifest = {'version': VERSION, 'source': str(source), 'conditions': {}, 'images': []}
    condition_paths = {}
    for condition in cfg['conditions']:
        directory = clean if condition == 'CLEAN' else matrix / condition / 'images'
        found = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if {p.stem for p in found} != wanted or len(found) != len(paths):
            raise ValueError(f'Image correspondence mismatch: {directory}')
        condition_paths[condition] = {p.stem: p for p in found}
        manifest['conditions'][condition] = {'count': len(found), 'files': []}
    records = []
    for iid, p in enumerate(paths, 1):
        if limit and iid > limit:
            break
        width, height = Image.open(p).size
        label = source / 'annotations' / (p.stem + '.txt')
        objects, ignores, others = [], [], []
        for line_no, line in enumerate(label.read_text(encoding='utf-8').splitlines(), 1):
            fields = [float(v) for v in line.split(',') if v.strip()]
            if len(fields) < 8:
                raise ValueError(f'Malformed annotation {label}:{line_no}')
            x, y, w, h, score, category = fields[:6]
            if not np.isfinite(fields).all() or int(category) != category or not 0 <= category <= 11:
                raise ValueError(f'Invalid annotation {label}:{line_no}')
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(width, x + w), min(height, y + h)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f'Degenerate annotation {label}:{line_no}')
            box = [x1, y1, x2-x1, y2-y1]
            if category == 0 or score == 0:
                ignores.append(box)
            elif category == 11:
                others.append(box)
            else:
                objects.append({'bbox': box, 'class_id': int(category)-1})
        rec = {'id': iid, 'file_name': p.name, 'stem': p.stem, 'width': width, 'height': height,
               'objects': objects, 'ignore_regions': ignores, 'other_regions': others}
        records.append(rec)
        manifest['images'].append({'id': iid, 'file_name': p.name, 'width': width, 'height': height,
                                   'annotation_sha256': sha256(label), 'source_sha256': sha256(p)})
        for condition, lookup in condition_paths.items():
            cp = lookup[p.stem]
            if Image.open(cp).size != (width, height):
                raise ValueError(f'Geometry differs: {cp}')
            manifest['conditions'][condition]['files'].append({'file_name': cp.name, 'sha256': sha256(cp)})
    manifest['evaluated_images'] = len(records)
    manifest['raw_valid_objects'] = sum(len(r['objects']) for r in records)
    manifest['ignored_regions'] = sum(len(r['ignore_regions']) for r in records)
    manifest['other_regions'] = sum(len(r['other_regions']) for r in records)
    return records, condition_paths, manifest


def ground_truth(records, protocol):
    common = protocol == 'common6'
    categories = COMMON_NAMES if common else VIS_NAMES
    gt = {'info': {'protocol': protocol, 'version': VERSION, 'area_reference': 'original_image'},
          'licenses': [], 'images': [], 'annotations': [],
          'categories': [{'id': i+1, 'name': n} for i, n in enumerate(categories)]}
    region_map = {}
    for r in records:
        gt['images'].append({k: r[k] for k in ('id', 'file_name', 'width', 'height')})
        # Unsupported categories are ignored spatially in the matched common subset.
        regions = r['ignore_regions'] + r['other_regions']
        if common:
            regions = regions + [o['bbox'] for o in r['objects'] if o['class_id'] not in VIS_TO_COMMON]
        objects = [o for o in r['objects'] if not common or o['class_id'] in VIS_TO_COMMON]
        keep = keep_outside_ignore([o['bbox'] for o in objects], regions, r['width'], r['height'])
        region_map[r['id']] = regions
        for o, valid in zip(objects, keep):
            if not valid:
                continue
            cat = VIS_TO_COMMON[o['class_id']] if common else o['class_id']+1
            gt['annotations'].append({'id': len(gt['annotations'])+1, 'image_id': r['id'],
                                      'category_id': cat, 'bbox': o['bbox'],
                                      'area': o['bbox'][2]*o['bbox'][3], 'iscrowd': 0})
    return gt, region_map


def mapped_predictions(raw, records, regions, protocol, state, max_det=3000):
    lookup = {r['id']: r for r in records}
    groups = defaultdict(list)
    common = protocol == 'common6'
    mapper = COCO_TO_COMMON if state == 'zero_shot' else VIS_TO_COMMON
    for p in raw:
        cls = int(p['class_id'])
        if common and cls not in mapper:
            continue
        cat = mapper[cls] if common else cls+1
        groups[p['image_id']].append({'image_id': p['image_id'], 'category_id': cat,
                                      'bbox': p['bbox'], 'score': p['score']})
    output = []
    for iid in sorted(groups):
        group = sorted(groups[iid], key=lambda p: p['score'], reverse=True)[:max_det]
        rec = lookup[iid]
        keep = keep_outside_ignore([p['bbox'] for p in group], regions[iid], rec['width'], rec['height'])
        output.extend(p for p, valid in zip(group, keep) if valid)
    return output
