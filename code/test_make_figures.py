import unittest
import gzip
import hashlib
import json
from pathlib import Path
from make_figures import ROOT,read_rows,metric_map


class PublicDataTests(unittest.TestCase):
    def test_matrix_counts_and_missing_values(self):
        rows=read_rows(ROOT/'reports/core_matrix.csv')
        self.assertEqual(len(rows),130)
        self.assertEqual(sum(r['role']=='core' for r in rows),117)
        self.assertEqual(sum(r['role']=='clean_control' for r in rows),13)
        for r in rows:
            self.assertIn(r['status'],['planned_redo','measured'])
            if r['status']=='measured':
                self.assertTrue(0<=float(r['measured_ap50_95'])<=1)
                for field in ['checkpoint_sha256','complete_receipt_sha256','predictions_sha256','metrics_sha256']:
                    self.assertEqual(len(r[field]),64)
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

    def test_measured_predictions_have_complete_unique_image_coverage(self):
        path=ROOT/'reports/measured_measurements.csv.gz'
        if not path.exists():self.skipTest('Measured export not present yet')
        rows=read_rows(path)
        self.assertEqual(len(rows),130*548)
        groups={}
        for r in rows:
            key=(r['model'],r['inference_size'],r['condition'])
            groups.setdefault(key,[]).append(int(r['image_id']))
            self.assertGreater(float(r['pipeline_ms']),0)
            self.assertGreater(int(r['peak_allocated_bytes']),0)
        self.assertEqual(len(groups),130)
        for ids in groups.values():self.assertEqual(sorted(ids),list(range(1,549)))

    def test_measured_groups_do_not_cross_roles(self):
        path=ROOT/'reports/measured_frozen_data.json.gz'
        if not path.exists():self.skipTest('Measured export not present yet')
        with gzip.open(path,'rt',encoding='utf-8') as f:data=json.load(f)
        roles={}
        self.assertEqual(len(data['images']),548)
        for image in data['images']:
            roles.setdefault(image['group_id'],set()).add(image['role'])
            self.assertEqual(len(image['variants']),9)
        self.assertTrue(all(len(v)==1 for v in roles.values()))
        self.assertEqual(set().union(*roles.values()),{'fit','calibration','holdout'})

    def test_sampling_queries_exclude_configuration_holdout(self):
        path=ROOT/'reports/sampling_design.json'
        if not path.exists():self.skipTest('Sampling export not present yet')
        design=json.loads(path.read_text())
        held={(m,str(s),c) for m,s,c in design['configuration_holdout']}
        rows=read_rows(ROOT/'reports/query_sequences.csv.gz')
        self.assertFalse(any((r['model'],r['inference_size'],r['condition']) in held for r in rows))
        for row in read_rows(ROOT/'reports/sampling_trials.csv'):
            self.assertLessEqual(float(row['spent_seconds']),float(row['budget_seconds'])+1e-6)

    def test_public_catalog_hashes(self):
        catalog=json.loads((ROOT/'reports/result_catalog.json').read_text())
        for name,info in catalog['public_files'].items():
            path=ROOT/'reports'/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),info['sha256'],name)


if __name__=='__main__':unittest.main()
