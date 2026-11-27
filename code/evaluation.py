"""Native-ten-class COCO-style evaluation with train-fitted size ranges.

This is a named custom protocol, not the official VisDrone challenge score.
Legacy code supplies tested ignore-union geometry and COCO accumulation only.
"""
import contextlib
import copy
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).parent / 'legacy'))
from new_ieee_protocol import VIS_NAMES, ground_truth, keep_outside_ignore, mapped_predictions
from new_coco_statistics import _validated_records, _metric_rows, resample_evaluator

PROTOCOL = 'uavres_native10_ignore_union_dense3000_train_quartiles_v1'


def read_records(root):
    root = Path(root)
    images = sorted((root / 'images').glob('*.jpg'))
    labels = {p.stem for p in (root / 'annotations').glob('*.txt')}
    if not images or labels != {p.stem for p in images}:
        raise ValueError('Native image/annotation membership mismatch')
    records = []
    for iid, image in enumerate(images, 1):
        with Image.open(image) as im:
            w, h = im.size
        rec = dict(id=iid, file_name=image.name, stem=image.stem, width=w, height=h,
                   objects=[], ignore_regions=[], other_regions=[], clipped_annotations=0,
                   excluded_zero_area_rows=[])
        for line_number, line in enumerate((root / 'annotations' / (image.stem + '.txt')).read_text(encoding='utf-8-sig').splitlines(), 1):
            if not line.strip():
                continue
            fields = [int(v) for v in line.rstrip(',').split(',')]
            if len(fields) != 8:
                raise ValueError(f'Expected eight native fields: {image.stem}')
            x, y, bw, bh, score, cat, trunc, occ = fields
            if (bw == 0 or bh == 0) and bw >= 0 and bh >= 0 and score in (0, 1) and 0 <= cat <= 11:
                rec['excluded_zero_area_rows'].append(dict(line=line_number, raw_fields=fields))
                continue
            if bw <= 0 or bh <= 0 or score not in (0, 1) or not 0 <= cat <= 11:
                raise ValueError(f'Invalid native annotation: {image.stem}')
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f'Annotation outside image: {image.stem}')
            box = [x1, y1, x2-x1, y2-y1]
            rec['clipped_annotations'] += int(box != [x, y, bw, bh])
            if cat == 0 or score == 0:
                rec['ignore_regions'].append(box)
            elif cat == 11:
                rec['other_regions'].append(box)
            else:
                rec['objects'].append(dict(bbox=box, class_id=cat-1, truncation=trunc, occlusion=occ))
        records.append(rec)
    return records


def size_ranges(area_quantiles):
    q = [float(x) for x in area_quantiles]
    if len(q) != 3 or not 0 < q[0] < q[1] < q[2]:
        raise ValueError('Three strictly increasing positive train area quantiles required')
    below = lambda x: float(np.nextafter(x, -np.inf))
    return [[0., float('inf')], [0., below(q[0])], [q[0], below(q[1])],
            [q[1], below(q[2])], [q[2], float('inf')], [0., 1024.]]


def evaluate(gt, pred, area_quantiles, max_det=3000, backend='reference'):
    source, detections = _validated_records(gt, pred)
    if backend not in ('reference', 'fast'):
        raise ValueError('Unknown evaluation backend')
    CocoClass, EvalClass = COCO, COCOeval
    if backend == 'fast':
        from importlib.metadata import version
        if version('faster-coco-eval') != '1.8.1':
            raise ValueError('Accelerated evaluator version changed; revalidate parity')
        from faster_coco_eval import COCO as CocoClass, COCOeval_faster as EvalClass
    with contextlib.redirect_stdout(io.StringIO()):
        coco = CocoClass(); coco.dataset = source; coco.createIndex()
        if detections:
            dt = coco.loadRes(detections)
        else:
            dt = CocoClass(); dt.dataset = dict(images=copy.deepcopy(source['images']),
                categories=copy.deepcopy(source['categories']), annotations=[]); dt.createIndex()
        ev = EvalClass(coco, dt, 'bbox', **({'separate_eval':True} if backend=='fast' else {}))
        ev.params.maxDets = [max_det]
        ev.params.areaRng = size_ranges(area_quantiles)
        ev.params.areaRngLbl = ['all', 'tiny', 'small', 'medium', 'large', 'coco_small']
        ev.evaluate(); ev.accumulate()
    ev._new_statistics_metadata = dict(categories=source['categories'], protocol=PROTOCOL,
        area_quantiles=area_quantiles, image_ids=ev.params.imgIds)
    metrics, per_class = _metric_rows(ev, include_gt_counts=backend=='reference')
    if backend == 'fast':
        for row in metrics + per_class:
            lo, hi=ev.params.areaRng[ev.params.areaRngLbl.index(row['size'])]
            row['gt_count']=sum(1 for a in source['annotations'] if not a.get('iscrowd',0)
                and lo <= a['area'] <= hi and ('category_id' not in row or row['category_id']==a['category_id']))
    return metrics, per_class, ev


def resample_fast(ev, indices):
    """Exact paired image resampling using immutable C++ image-match blocks."""
    indices=np.asarray(indices)
    n=len(ev._paramsEval.imgIds)
    if indices.ndim!=1 or not len(indices) or not np.issubdtype(indices.dtype,np.integer):
        raise ValueError('Nonempty integer image indices required')
    if indices.min()<0 or indices.max()>=n:
        raise ValueError('Image index out of range')
    sample=copy.copy(ev)
    sample.params=copy.deepcopy(ev._paramsEval);sample.params.imgIds=list(range(1,len(indices)+1))
    sample._paramsEval=copy.deepcopy(sample.params)
    blocks=len(sample.params.catIds)*len(sample.params.areaRng)
    sample._evalImgs_cpp=[ev._evalImgs_cpp[b*n+int(i)] for b in range(blocks) for i in indices]
    sample.accumulate()
    return sample


def fixed_recall(gt, predictions, threshold=.25, iou=.5):
    """Category-macro recall with score-ordered one-to-one IoU matching."""
    truth, preds = {}, {}
    for a in gt['annotations']:
        truth.setdefault((a['image_id'], a['category_id']), []).append(a['bbox'])
    for p in predictions:
        if p['score'] >= threshold:
            preds.setdefault((p['image_id'], p['category_id']), []).append(p)
    counts = {c['id']: [0, 0] for c in gt['categories']}
    for key, boxes in truth.items():
        b = np.asarray(boxes, dtype=float); matched = np.zeros(len(b), dtype=bool)
        counts[key[1]][1] += len(b)
        for p in sorted(preds.get(key, []), key=lambda v: v['score'], reverse=True):
            d = np.asarray(p['bbox']); left = np.maximum(b[:, :2], d[:2])
            right = np.minimum(b[:, :2]+b[:, 2:], d[:2]+d[2:])
            inter = np.maximum(0, right-left).prod(1)
            overlap = inter/(b[:, 2:].prod(1)+d[2:].prod()-inter)
            overlap[matched] = -1
            best = int(np.argmax(overlap))
            if overlap[best] >= iou:
                matched[best] = True; counts[key[1]][0] += 1
    rows = [dict(category_id=c, matched=tp, gt=n, recall=tp/n if n else None)
            for c, (tp, n) in counts.items()]
    valid = [r['recall'] for r in rows if r['recall'] is not None]
    return dict(confidence_threshold=threshold, iou=iou, macro_recall=float(np.mean(valid)) if valid else None,
                per_class=rows)
