import unittest
from pathlib import Path
from make_figures import ROOT,read_rows,metric_map


class PublicDataTests(unittest.TestCase):
    def test_matrix_counts_and_missing_values(self):
        rows=read_rows(ROOT/'reports/core_matrix.csv')
        self.assertEqual(len(rows),130)
        self.assertEqual(sum(r['role']=='core' for r in rows),117)
        self.assertEqual(sum(r['role']=='clean_control' for r in rows),13)
        for r in rows:
            self.assertEqual(r['status'],'planned_redo')
            if r['historical_status']=='not_measured':self.assertEqual(r['historical_ap_percent'],'')
        self.assertEqual(len({(r['model'],r['inference_size'],r['condition']) for r in rows}),130)

    def test_complete_import_and_no_metric_conflicts(self):
        rows=read_rows(ROOT/'reports/legacy_metrics.csv.gz')
        self.assertEqual(len(rows),18895)
        self.assertTrue(metric_map(rows))
        self.assertFalse(any(':\\' in str(r) for r in rows))

    def test_smoke_has_exactly_eighteen_observations(self):
        rows=read_rows(ROOT/'reports/smoke_measurements.csv')
        self.assertEqual(len(rows),18)
        self.assertEqual({int(r['inference_size']) for r in rows},{640,960,1280})


if __name__=='__main__':unittest.main()
