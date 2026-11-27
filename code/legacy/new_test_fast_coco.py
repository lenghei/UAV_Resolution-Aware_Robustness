"""Compare every precision/recall/score entry against official COCO accumulation."""
import contextlib
import io
import json
from pathlib import Path
import time
import numpy as np
from new_coco_statistics import evaluate_coco, resample_evaluator, load_evaluation_cache
from new_fast_coco_accumulate import accumulate_fast


def check(evaluator, indices, label):
    sample = resample_evaluator(evaluator, np.asarray(indices))
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        sample.accumulate()
    official_s = time.perf_counter() - start
    reference = {key: sample.eval[key].copy() for key in ('precision', 'recall', 'scores')}
    start = time.perf_counter()
    accumulate_fast(sample)
    fast_s = time.perf_counter() - start
    for key, value in reference.items():
        np.testing.assert_array_equal(value, sample.eval[key], err_msg=f'{label}: {key}')
    result = {'case':label, 'official_seconds':official_s, 'fast_seconds':fast_s,
              'speedup':official_s/fast_s, 'arrays_bitwise_equal':True}
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    root = Path(__file__).parent
    gt = {'images':[{'id':1}, {'id':2}, {'id':3}], 'categories':[{'id':1,'name':'one'}, {'id':2,'name':'absent'}],
          'annotations':[{'id':1, 'image_id':1, 'category_id':1, 'bbox':[0,0,10,10]},
                         {'id':2, 'image_id':2, 'category_id':1, 'bbox':[0,0,16,16]},
                         {'id':3, 'image_id':3, 'category_id':1, 'bbox':[0,0,32,32]}]}
    pred = [{'image_id':1,'category_id':1,'bbox':[0,0,10,10],'score':0.5},
            {'image_id':2,'category_id':1,'bbox':[100,100,16,16],'score':0.5},
            {'image_id':2,'category_id':1,'bbox':[0,0,16,16],'score':0.5}]
    _, _, toy = evaluate_coco(gt, pred, max_det=2)
    results = [check(toy,[1,0,1], 'ties_repeat_missing_category'),
               check(toy,[2,2,2], 'no_predictions')]
    _, _, empty = evaluate_coco(gt, [], max_det=2)
    results.append(check(empty,[0,1,2], 'empty_predictions'))
    for model, res, cond, protocol in [('yolo26s_ft',1280,'CLEAN','native10'),
                                     ('yolov8s_ft',1280,'S3T3','common6')]:
        cache = root/'ieee_results_v3'/model/str(res)/cond/protocol/'evaluation_cache.pkl.gz'
        evaluator = load_evaluation_cache(cache, trusted=True)
        rng = np.random.default_rng(42)
        for j in range(3):
            ix = rng.integers(0, len(evaluator.params.imgIds), size=len(evaluator.params.imgIds))
            results.append(check(evaluator, ix, f'{model}/{cond}/{protocol}/draw{j}'))
    (root/'new_fast_coco_validation.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
