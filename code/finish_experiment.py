"""Run the remaining bounded analysis stages after a complete core matrix.

Each child writes to a new directory. The command journal and phase logs are
preserved even on failure. No detector training is available in this workflow.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

from asset_audit import save,sha
from run_records import completed_cell_paths


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['core','frozen','pilot','cap-check','parity']:
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--out',type=Path);ap.add_argument('--components',type=Path)
    ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    if len(completed_cell_paths(a.core))!=130:raise ValueError('The core matrix is not complete')
    root=Path(__file__).resolve().parents[1]
    out=a.out or root.parent/'datasets/local_runs/exp09_finish'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    components=a.components or out/'components'
    if a.components:
        previous=json.loads((components/'receipt.json').read_text())
        if previous['status']!='complete' or previous['cells']!=10:raise ValueError('Reusable controls are incomplete')
        if json.loads((components/'config.json').read_text())['frozen_sha256']!=sha(a.frozen):raise ValueError('Reusable control data mismatch')
    phases=[
        ('components',['run_ablation.py','--core',a.core,'--frozen',a.frozen,'--out',out/'components']),
        ('analysis',['analyze_experiment.py','--run',a.core,'--frozen',a.frozen,'--out',out/'analysis','--trusted-local-cache','--workers',str(a.workers),'--max-bootstrap-hours','2']),
        ('sampling',['compare_sampling.py','--run',a.core,'--grouped',out/'analysis/grouped_metrics.csv.gz','--out',out/'sampling']),
        ('pixel_scale',['analyze_scale.py','--run',a.core,'--frozen',a.frozen,'--out',out/'pixel_scale']),
        ('export',['publish_experiment.py','--run',a.core,'--frozen',a.frozen,'--pilot',a.pilot,
            '--analysis',out/'analysis','--sampling',out/'sampling','--components',components,
            '--pixel-scale',out/'pixel_scale','--cap-check',a.cap_check,'--parity',a.parity,'--out',out/'export'])]
    if a.components:phases=phases[1:]
    plan=[]
    for name,args in phases:
        argv=[sys.executable,'-B',str(root/'code'/str(args[0])),*map(str,args[1:])]
        plan.append(dict(phase=name,argv=argv,entry_sha256=sha(root/'code'/str(args[0]))))
    save(out/'workflow_plan.json',dict(training_started=False,phases=plan,driver_sha256=sha(__file__),
        reused_components=str(a.components) if a.components else None,
        reused_components_receipt_sha256=sha(a.components/'receipt.json') if a.components else None))
    env=dict(os.environ,PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NO_ALBUMENTATIONS_UPDATE='1')
    with (out/'journal.jsonl').open('x',encoding='utf-8') as journal:
        for step in plan:
            print('PHASE '+step['phase']+' '+str(out),flush=True)
            executed_entry_sha256=sha(Path(step['argv'][2]))
            with (out/(step['phase']+'.log')).open('x',encoding='utf-8') as log:
                process=subprocess.Popen(step['argv'],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
                for line in process.stdout:
                    log.write(line);log.flush();print(line.rstrip(),flush=True)
                code=process.wait()
            journal.write(json.dumps(dict(phase=step['phase'],exit_code=code,argv=step['argv'],
                planned_entry_sha256=step['entry_sha256'],executed_entry_sha256=executed_entry_sha256))+'\n');journal.flush()
            if code:raise SystemExit(code)
    save(out/'receipt.json',dict(status='complete',training_started=False,export=str(out/'export')))
    print('WORKFLOW COMPLETE '+str(out),flush=True)


if __name__=='__main__':main()
