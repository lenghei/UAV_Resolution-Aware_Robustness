"""Verify advisor tables and fit-only decisions against the published source AP."""
import csv,gzip,hashlib,json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
class BriefingTests(unittest.TestCase):
    def test_source_and_output_hashes(self):
        data=ROOT/'reports/briefing';info=json.loads((data/'briefing_summary.json').read_text())
        for name,digest in info['input_sha256'].items():self.assertEqual(hashlib.sha256((data.parent/name).read_bytes()).hexdigest(),digest)
        for name,digest in json.loads((data/'manifest.json').read_text()).items():self.assertEqual(hashlib.sha256((data/name).read_bytes()).hexdigest(),digest)
    def test_rankings_are_exact_source_order(self):
        data=ROOT/'reports/briefing';allrows=read(data/'all_results.csv');self.assertEqual(len(allrows),130)
        self.assertEqual(len(read(data/'normal_baseline.csv')),13)
        for name,key in [('top10_ap','all'),('top10_tiny','tiny')]:
            expected=sorted(allrows,key=lambda r:(-float(r[key]),float(r['latency_p95_ms']),r['model'],r['condition']))[:10]
            actual=read(data/(name+'.csv'))
            self.assertEqual([(r['model'],r['inference_size'],r['condition']) for r in actual],[(r['model'],r['inference_size'],r['condition']) for r in expected])
    def test_fit_only_admission_and_optimal_choice(self):
        data=ROOT/'reports';raw=read(data/'grouped_metrics.csv.gz');g={(r['model'],r['inference_size'],r['condition'],r['image_role'],r['size']):float(r['ap50_95'])*100 for r in raw}
        source=read(data/'measured_summary.csv')
        for d in read(data/'briefing/directed_decisions.csv'):
            candidates=[r for r in source if r['condition']==d['condition'] and not r['model'].startswith('leaf') and float(r['latency_p95_ms'])<=100 and g[(r['model'],r['inference_size'],r['condition'],'fit','tiny')]>float(d['threshold_percent'])]
            self.assertEqual(len(candidates),int(d['eligible_fit_configs']))
            if not candidates:self.assertEqual(d['status'],'no_feasible_measured_config');continue
            selected=max(candidates,key=lambda r:(g[(r['model'],r['inference_size'],r['condition'],'fit','all')],-float(r['latency_p95_ms'])))
            self.assertEqual((d['selected_model'],d['selected_size']),(selected['model'],selected['inference_size']))
            for size in ['all','tiny','small','medium','large']:
                value=g[(selected['model'],selected['inference_size'],d['condition'],'holdout',size)]
                self.assertAlmostEqual(float(d['holdout_'+size]),value)
                self.assertAlmostEqual(float(d['holdout_'+size+'_delta_pp']),value-g[('yolo26s_finetuned','640',d['condition'],'holdout',size)])
if __name__=='__main__':unittest.main()
