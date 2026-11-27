"""Check paired cache resampling and acquisition leakage without real results."""
import copy
import gzip
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from evaluation import evaluate,resample_evaluator,resample_fast
from analyze_experiment import load_matches,two_areas,ap_values
from compare_sampling import acquire
from run_records import completed_cell_paths
import json


class MeasuredAnalysisTests(unittest.TestCase):
    def test_completed_retry_is_found_without_overwriting_partial_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);partial=root/'model_640_CLEAN';partial.mkdir()
            (partial/'failure.json').write_text('{"error":"interrupted"}')
            retry=root/'model_640_CLEAN_attempt_123456';retry.mkdir()
            (retry/'complete.json').write_text(json.dumps(dict(model='model',inference_size=640,condition='CLEAN')))
            self.assertEqual(completed_cell_paths(root),{'model_640_CLEAN':retry})
            self.assertTrue((partial/'failure.json').exists())
            (partial/'complete.json').write_text((retry/'complete.json').read_text())
            with self.assertRaisesRegex(ValueError,'Duplicate successful attempts'):completed_cell_paths(root)

    def test_saved_cache_repeated_images_and_area_subset_match_reference(self):
        gt=dict(info={},images=[dict(id=i,width=100,height=100) for i in [1,2,3]],
            categories=[dict(id=i,name=str(i)) for i in [1,2]],annotations=[
                dict(id=1,image_id=1,category_id=1,bbox=[10,10,8,8],area=64,iscrowd=0),
                dict(id=2,image_id=2,category_id=2,bbox=[20,20,20,20],area=400,iscrowd=0)])
        pred=[dict(image_id=1,category_id=1,bbox=[10,10,8,8],score=.9),
              dict(image_id=2,category_id=2,bbox=[60,60,20,20],score=.9)]
        _,_,ref=evaluate(gt,pred,[100.,300.,600.])
        _,_,fast=evaluate(gt,pred,[100.,300.,600.],backend='fast')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cache.pkl.gz'
            with gzip.open(path,'wb') as f:pickle.dump(dict(format='uavres_cpp_matches_v1',params=fast._paramsEval,
                image_matches=fast._evalImgs_cpp,metadata=fast._new_statistics_metadata),f)
            restored=load_matches(path)
            for ids in [[0,0,1],[2,0,1,1],[1,2,1]]:
                a=resample_evaluator(ref,ids);b=resample_fast(restored,ids)
                np.testing.assert_allclose(a.eval['precision'],b.eval['precision'],atol=1e-12,rtol=0)
                restricted=resample_fast(two_areas(restored),ids)
                np.testing.assert_allclose(a.eval['precision'][:,:,:,:2,:],restricted.eval['precision'],atol=1e-12,rtol=0)

    def test_active_acquisition_cannot_read_unqueried_labels(self):
        x=np.column_stack([np.ones(10),np.arange(10)/10])
        y=np.arange(10)/20;hidden=y.copy();hidden[2:]=1e6
        # When only the initial query can fit, hidden labels cannot affect anything.
        a=acquire('active',list(range(10)),[0,1],np.ones(10),2.,x,y,np.random.default_rng(2),[])
        b=acquire('active',list(range(10)),[0,1],np.ones(10),2.,x,hidden,np.random.default_rng(2),[])
        self.assertEqual(a,b)
        # A one-step acquisition uses only the common initial measured targets.
        a=acquire('active',list(range(10)),[0,1],np.ones(10),3.,x,y,np.random.default_rng(2),[])
        b=acquire('active',list(range(10)),[0,1],np.ones(10),3.,x,hidden,np.random.default_rng(2),[])
        self.assertEqual(a,b)


if __name__=='__main__':unittest.main()
