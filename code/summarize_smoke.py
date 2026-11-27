"""Create compact engineering timing evidence from one completed smoke run."""
import argparse
import csv
import json
from pathlib import Path
from asset_audit import sha, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    m = json.loads((a.run/'manifest.json').read_text())
    if m['status'] != 'complete_engineering_smoke_only':
        raise ValueError('Incomplete source run')
    public = Path(__file__).resolve().parents[1]/'reports'
    public.mkdir(exist_ok=True)
    table = public/'smoke_metrics.csv'
    if table.exists(): raise FileExistsError(table)
    rows=[]
    for model in m['config']['weights']:
        for size in m['config']['sizes']:
            records=[r for r in m['measurements'] if r['model']==model and r['inference_size']==size]
            times=[r['in_memory_pipeline_ms'] for r in records]
            rows.append({'model':model,'inference_size':size,'images':len(times),
                         'mean_ms':sum(times)/len(times),'min_ms':min(times),'max_ms':max(times),
                         'peak_allocated_mib':max(r['peak_allocated_bytes'] for r in records)/2**20,
                         'peak_reserved_mib':max(r['peak_reserved_bytes'] for r in records)/2**20})
    with table.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for model in m['config']['weights']:
        values=[r for r in rows if r['model']==model]
        ax.plot([r['inference_size'] for r in values],[r['mean_ms'] for r in values],marker='o',label=model)
    ax.set(xlabel='Inference size (pixels)',ylabel='Mean in-memory pipeline time (ms)',
           title='Engineering smoke: two images, FP32, batch 1; not a latency benchmark')
    ax.legend(fontsize=8);ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(public/'smoke_timing.png',dpi=150);plt.close(fig)
    save(public/'smoke_provenance.json',{'status':'engineering_smoke_only','run_id':a.run.name,
         'source_manifest_sha256':sha(a.run/'manifest.json'),'source_predictions_sha256':sha(a.run/'predictions.jsonl'),
         'table_sha256':sha(table),'plot_sha256':sha(public/'smoke_timing.png'),
         'generator_sha256':sha(__file__), 'command':'python -B code/summarize_smoke.py --run <private_run_store>/<run_id>',
         'device':m['device'],'code_sha256_at_execution':m['code_sha256']})
    print(table)


if __name__=='__main__': main()
