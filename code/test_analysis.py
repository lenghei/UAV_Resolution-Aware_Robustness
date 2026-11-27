import unittest
import numpy as np
from analysis import grouped_split, paired_group_bootstrap, fit_surrogate, boundary_state


class AnalysisTests(unittest.TestCase):
    def test_variants_stay_grouped(self):
        groups = ['a','a','b','b','c','c','d','d']
        train,test = grouped_split(groups)
        self.assertFalse(set(groups[i] for i in train) & set(groups[i] for i in test))

    def test_bootstrap_is_paired_and_preserves_clusters(self):
        def difference(ids):
            self.assertEqual(list(ids).count(0),list(ids).count(1))
            return float(np.mean(np.array([1,2,3])[ids]))
        a = paired_group_bootstrap(['a','a','b'],difference,20)
        b = paired_group_bootstrap(['a','a','b'],difference,20)
        self.assertEqual(a,b)

    def test_refuses_unmeasured_surrogate(self):
        with self.assertRaises(ValueError): fit_surrogate([{'status':'planned'}],['x'])

    def test_boundary_uncertainty(self):
        self.assertEqual(boundary_state([.4,.6],[10,20],10,.5,30,100),'uncertain')
        self.assertEqual(boundary_state([.6,.7],[10,20],10,.5,30,100),'supported_pass')
        self.assertEqual(boundary_state([.2,.3],[10,20],10,.5,30,100),'supported_fail')


if __name__ == '__main__': unittest.main()
