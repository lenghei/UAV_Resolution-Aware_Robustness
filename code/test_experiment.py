"""Scientific protocol fixtures; no weights, real images or GPU required."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from evaluation import evaluate, fixed_recall, read_records, size_ranges, ground_truth, resample_evaluator, resample_fast
from prepare_experiment import corrupt


def toy():
    return dict(info={},images=[dict(id=i,width=100,height=100,file_name=f'{i}.jpg') for i in [1,2]],
        categories=[dict(id=1,name='pedestrian')],annotations=[dict(id=i,image_id=i,category_id=1,
        bbox=[10,10,10,10],area=100,iscrowd=0) for i in [1,2]])


class ExperimentTests(unittest.TestCase):
    def test_inverted_box_kept_in_raw_but_class_and_bounds_still_checked(self):
        from run_experiment import validate_boxes
        raw=[[20.,10.,19.,15.,.003,1.]]
        self.assertEqual(validate_boxes(raw,100,100).tolist(),raw)
        with self.assertRaises(ValueError):validate_boxes([[20,10,19,15,.003,12]],100,100)
        with self.assertRaises(ValueError):validate_boxes([[-2,10,19,15,.003,1]],100,100)
    def test_quantile_edge_assignment(self):
        ranges=size_ranges([100.,400.,900.])
        self.assertFalse(ranges[1][0] <= 100 <= ranges[1][1])
        self.assertTrue(ranges[2][0] <= 100 <= ranges[2][1])
        gt=toy(); pred=[dict(image_id=i,category_id=1,bbox=[10,10,10,10],score=.9) for i in [1,2]]
        rows,_,_=evaluate(gt,pred,[100.,400.,900.])
        self.assertEqual(rows[1]['gt_count'],0)
        self.assertIsNone(rows[1]['map50_95'])
        self.assertEqual(rows[2]['gt_count'],2)
        self.assertAlmostEqual(rows[0]['map50_95'],1.)

    def test_empty_predictions_and_duplicate_bootstrap(self):
        gt=toy(); pred=[dict(image_id=1,category_id=1,bbox=[10,10,10,10],score=.9)]
        empty,_,_=evaluate(gt,[],[64.,256.,1024.])
        self.assertEqual(empty[0]['map50_95'],0.)
        _,_,ev=evaluate(gt,pred,[64.,256.,1024.])
        repeated=resample_evaluator(ev,[0,0])
        precision=repeated.eval['precision']; valid=precision[precision>-1]
        self.assertAlmostEqual(float(valid.mean()),1.)
        missed=resample_evaluator(ev,[1,1])
        self.assertEqual(float(missed.eval['precision'][missed.eval['precision']>-1].mean()),0.)

    def test_fixed_recall_does_not_count_duplicate_detection(self):
        gt=toy(); one=dict(image_id=1,category_id=1,bbox=[10,10,10,10],score=.9)
        score=fixed_recall(gt,[one,one])
        self.assertEqual(score['macro_recall'],.5)

    def test_degradation_replays_and_common_blur(self):
        im=np.random.default_rng(3).integers(0,256,(40,60,3),dtype=np.uint8)
        a,meta=corrupt(im,'S1T3','test')
        b,meta2=corrupt(im,'S1T3','test')
        self.assertTrue(np.array_equal(a,b));self.assertEqual(meta,meta2)
        _,other=corrupt(im,'S3T3','test')
        self.assertEqual(meta['seed'],other['seed'])
        self.assertEqual(meta['applied'][-1],other['applied'][-1])

    def test_native_ignored_and_invalid_annotations_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'images').mkdir();(root/'annotations').mkdir()
            Image.new('RGB',(100,100)).save(root/'images/a.jpg')
            label=root/'annotations/a.txt'
            text='10,10,10,10,1,1,0,0\n10,10,10,10,0,0,0,0\n20,20,4,0,1,4,0,0\n'
            label.write_text(text)
            rows=read_records(root);gt,_=ground_truth(rows,'native10')
            self.assertEqual(len(gt['annotations']),0)
            self.assertEqual(rows[0]['excluded_zero_area_rows'][0]['line'],3)
            self.assertEqual(label.read_text(),text)

    def test_leaf_nms_objectness_classes_and_global_cap(self):
        import torch
        from leaf_adapter import leaf_nms
        p=torch.zeros((1,3,15));p[0,:,:4]=torch.tensor([20.,20.,10.,10.]);p[0,:,4]=.8
        p[0,:,5]=torch.tensor([.9,.8,0.]);p[0,2,6]=.9
        d=leaf_nms(p)
        self.assertEqual(len(d),2)
        self.assertEqual(set(d[:,5].tolist()),{0.,1.})
        self.assertAlmostEqual(float(d[0,4]),.72,places=5)
        self.assertEqual(len(leaf_nms(p,max_det=1)),1)

    def test_native_and_cpp_precision_arrays_match(self):
        gt=toy()
        predictions=[dict(image_id=1,category_id=1,bbox=[10,10,10,10],score=.8),
                     dict(image_id=1,category_id=1,bbox=[10,10,10,10],score=.8),
                     dict(image_id=2,category_id=1,bbox=[70,70,5,5],score=.9)]
        for pred in [[],predictions]:
            reference, classes, a=evaluate(gt,pred,[100.,400.,900.])
            fast, fast_classes, b=evaluate(gt,pred,[100.,400.,900.],backend='fast')
            np.testing.assert_allclose(a.eval['precision'],b.eval['precision'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(a.eval['recall'],b.eval['recall'],rtol=0,atol=1e-12)
            for ref,actual in zip(reference+classes,fast+fast_classes):
                for key,value in ref.items():
                    if isinstance(value,float):self.assertAlmostEqual(value,actual[key],places=12)
                    else:self.assertEqual(value,actual[key])
            for indices in [[0,0],[1,1],[1,0,1]]:
                slow_sample=resample_evaluator(a,indices);fast_sample=resample_fast(b,indices)
                np.testing.assert_allclose(slow_sample.eval['precision'],fast_sample.eval['precision'],rtol=0,atol=1e-12)

    def test_component_ablation_reconstructs_frozen_compound_pixels(self):
        from run_ablation import component_image
        im=np.random.default_rng(9).integers(0,256,(40,60,3),dtype=np.uint8)
        for s in [1,3]:
            expected,_=corrupt(im,f'S{s}T3','fixture')
            self.assertTrue(np.array_equal(component_image(im,s,'fixture','both'),expected))
            self.assertFalse(np.array_equal(component_image(im,s,'fixture','blur'),expected))
            self.assertFalse(np.array_equal(component_image(im,s,'fixture','noise'),expected))


if __name__=='__main__':
    unittest.main()
