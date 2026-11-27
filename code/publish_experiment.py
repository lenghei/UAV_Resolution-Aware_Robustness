"""Stage complete compact data for publication; keep large evidence local.

Writes a new export directory. It does not commit, push, overwrite reports or
redistribute dataset images, annotations, weights, or trusted pickle caches.
"""
import argparse
import base64
import csv
import gzip
import json
import shutil
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

from asset_audit import save,sha
from analyze_experiment import write_csv
from run_records import completed_cell_paths


def compressed_json(path,data):
    with gzip.open(path,'xt',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def sanitize(value):
    if isinstance(value,dict):return {k:sanitize(v) for k,v in value.items()}
    if isinstance(value,list):return [sanitize(v) for v in value]
    if isinstance(value,str) and (':\\' in value or ':/' in value):
        return 'local:'+value.replace('\\','/').split('/')[-1]
    return value


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--frozen',type=Path,required=True)
    ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--analysis',type=Path)
    ap.add_argument('--sampling',type=Path);ap.add_argument('--cap-check',type=Path,required=True)
    ap.add_argument('--parity',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--components',type=Path);ap.add_argument('--pixel-scale',type=Path)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    frozen=json.loads(a.frozen.read_text(encoding='utf-8'))
    config=json.loads((a.run/'config.json').read_text(encoding='utf-8'))
    cells=list(completed_cell_paths(a.run).values())
    if len(cells)!=130:raise ValueError('Refuse to publish incomplete core as a completed matrix')
    if config['frozen_sha256']!=sha(a.frozen):raise ValueError('Frozen-data mismatch')
    public_frozen={k:v for k,v in frozen.items() if k not in ['dataset_root','val_records']}
    public_frozen['val_geometry']=[{k:r[k] for k in ['id','file_name','width','height']} for r in frozen['val_records']]
    public_frozen['area_bin_policy']='Exact recorded float area cutpoints; lower inclusive, upper exclusive via nextafter. Displayed sqrt-area values are descriptive approximations; do not re-bin using rounded display values.'
    compressed_json(a.out/'measured_frozen_data.json.gz',public_frozen)
    executed={}
    for name,digest in config['source_sha256'].items():
        path=a.run/('executed_'+name)
        if sha(path)!=digest:raise ValueError('Executed source snapshot mismatch')
        executed[name]=dict(sha256=digest,encoding='base64',content=base64.b64encode(path.read_bytes()).decode('ascii'))
    compressed_json(a.out/'measured_executed_sources.json.gz',executed)
    amendments=[]
    for path in sorted(a.run.glob('config_amendment_*.json')):
        amendment=json.loads(path.read_text(encoding='utf-8'))
        stamp=path.stem.removeprefix('config_amendment_')
        sources={}
        for name,digest in amendment['source_sha256'].items():
            source=a.run/('executed_amendment_'+stamp+'_'+name)
            if sha(source)!=digest:raise ValueError('Amended executed source snapshot mismatch')
            sources[name]=dict(sha256=digest,encoding='base64',content=base64.b64encode(source.read_bytes()).decode('ascii'))
        amendments.append(dict(config=sanitize(amendment),sources=sources))
    compressed_json(a.out/'measured_source_amendments.json.gz',amendments)
    summaries=[];metrics=[];measurements=[];large=[];raw_metrics={};telemetry={};admissions={}
    for cell in cells:
        r=json.loads((cell/'complete.json').read_text(encoding='utf-8'))
        for name,digest in r['artifacts'].items():
            p=cell/name
            if sha(p)!=digest:raise ValueError('Artifact mismatch: '+str(p))
            if name in ['predictions.jsonl.gz','matches.pkl.gz']:
                large.append(dict(logical_path=f'{a.run.name}/{cell.name}/{name}',bytes=p.stat().st_size,
                    sha256=digest,role='raw_predictions' if name.startswith('predictions') else 'trusted_local_match_cache',
                    public=False,recompute='registered checkpoint + frozen materialized inputs + executed source'))
        public={k:v for k,v in r.items() if k not in ['artifacts']}
        public.setdefault('inverted_geometry_detections',0)
        public.update(cell=cell.name,complete_receipt_sha256=sha(cell/'complete.json'),
            predictions_sha256=r['artifacts']['predictions.jsonl.gz'],metrics_sha256=r['artifacts']['metrics.json'])
        summaries.append(public)
        with (cell/'measurements.csv').open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                row.setdefault('inverted_geometry_detections','0');measurements.append(row)
        m=json.loads((cell/'metrics.json').read_text())
        raw_metrics[f'{r["model"]}_{r["inference_size"]}_{r["condition"]}']=m
        for scope,rows in [('aggregate',m['overall_and_size']),('per_class',m['per_class'])]:
            for row in rows:
                metrics.append(dict(model=r['model'],inference_size=r['inference_size'],condition=r['condition'],scope=scope,
                    category_id=row.get('category_id'),category_name=row.get('category_name'),**{k:row[k] for k in m['overall_and_size'][0]},
                    evidence_sha256=r['artifacts']['metrics.json']))
        telemetry[cell.name]=json.loads((cell/'telemetry.json').read_text())
    for p in a.run.glob('*_admission.json'):admissions[p.stem]=json.loads(p.read_text())
    write_csv(a.out/'measured_summary.csv',summaries)
    write_csv(a.out/'measured_metrics.csv.gz',metrics)
    write_csv(a.out/'measured_measurements.csv.gz',measurements)
    compressed_json(a.out/'measured_source_metrics.json.gz',raw_metrics)
    compressed_json(a.out/'measured_telemetry.json.gz',telemetry)
    save(a.out/'measured_run.json',dict(status='complete',core_cells=117,clean_controls=13,
        images_per_cell=548,total_measured_predictions=len(measurements),config=sanitize(config),
        environment=sanitize(json.loads((a.run/'environment.json').read_text())),admissions=admissions,
        frozen_sha256=sha(a.frozen),run_config_sha256=sha(a.run/'config.json'),
        phase='core',training_started=False,source_amendments=len(amendments),
        inverted_geometry_detections=sum(r['inverted_geometry_detections'] for r in summaries),
        invalid_geometry_policy='raw finite inverted boxes retained and counted; existing positive-area conversion excludes them from matching; every image/GT retained',
        external_comparison='separate track; different training/source; no architecture-only causal claim'))
    supplement=a.run/'environment_supplement.json'
    if supplement.is_file():
        save(a.out/'measured_hardware.json',sanitize(json.loads(supplement.read_text(encoding='utf-8-sig'))))
    pilot=[];pilot_measurements=[];pilot_source={}
    for p in a.pilot.glob('*/complete.json'):
        pilot.append(json.loads(p.read_text()))
        pilot_source[p.parent.name]=json.loads((p.parent/'metrics.json').read_text())
        with (p.parent/'measurements.csv').open(encoding='utf-8',newline='') as f:pilot_measurements.extend(csv.DictReader(f))
        for name in ['predictions.jsonl.gz','matches.pkl.gz']:
            path=p.parent/name
            large.append(dict(logical_path=f'formal_pilot/{a.pilot.name}/{p.parent.name}/{name}',bytes=path.stat().st_size,
                sha256=sha(path),role='pilot_raw_evidence',public=False,recompute='formal pilot command'))
    save(a.out/'formal_pilot.json',dict(status='complete',cells=pilot,config=sanitize(json.loads((a.pilot/'config.json').read_text()))))
    write_csv(a.out/'formal_pilot_measurements.csv.gz',pilot_measurements)
    compressed_json(a.out/'formal_pilot_source_metrics.json.gz',pilot_source)
    reference_pilot=a.parity.parent
    if reference_pilot!=a.pilot and (reference_pilot/'config.json').is_file():
        reference=[];reference_times=[];reference_metrics={}
        for p in sorted(reference_pilot.glob('*/complete.json')):
            reference.append(json.loads(p.read_text()))
            reference_metrics[p.parent.name]=json.loads((p.parent/'metrics.json').read_text())
            with (p.parent/'measurements.csv').open(encoding='utf-8',newline='') as f:reference_times.extend(csv.DictReader(f))
            prediction=p.parent/'predictions.jsonl.gz'
            large.append(dict(logical_path=f'reference_pilot/{reference_pilot.name}/{p.parent.name}/predictions.jsonl.gz',
                bytes=prediction.stat().st_size,sha256=sha(prediction),role='reference_pilot_raw_predictions',public=False,
                recompute='original pycocotools formal pilot snapshot'))
        save(a.out/'reference_formal_pilot.json',dict(status='complete',cells=reference,
            config=sanitize(json.loads((reference_pilot/'config.json').read_text()))))
        write_csv(a.out/'reference_pilot_measurements.csv.gz',reference_times)
        compressed_json(a.out/'reference_pilot_source_metrics.json.gz',reference_metrics)
    cap=json.loads(a.cap_check.read_text(encoding='utf-8'))
    for name,entry in cap['prediction_artifacts'].items():
        large.append(dict(logical_path=f'cap_check/{a.cap_check.parent.name}/{name}',bytes=entry['bytes'],
            sha256=entry['sha256'],role='cap_sensitivity_predictions',public=False,recompute='cap sensitivity command'))
    shutil.copyfile(a.cap_check,a.out/'detection_cap_sensitivity.json')
    shutil.copyfile(a.parity,a.out/'evaluator_parity.json')
    if a.analysis:
        if json.loads((a.analysis/'receipt.json').read_text())['status']!='complete':
            raise ValueError('Refuse to publish a stopped statistical analysis as complete')
        for name in ['grouped_metrics.csv.gz','group_roles.json','paired_bootstrap.csv.gz','paired_effects.csv',
                     'image_bootstrap_indices.jsonl.gz','filename_prefix_proxy_bootstrap_indices.jsonl.gz','observed_pareto.csv',
                     'absolute_bootstrap.csv.gz','absolute_intervals.csv','failure_regions.csv','configuration_scenarios.csv']:
            shutil.copyfile(a.analysis/name,a.out/name)
        save(a.out/'analysis_receipt.json',sanitize(json.loads((a.analysis/'receipt.json').read_text())))
    if a.sampling:
        for name in ['sampling_trials.csv','query_sequences.csv.gz','surrogate_holdout.csv','sampling_design.json']:
            shutil.copyfile(a.sampling/name,a.out/name)
    supplemental_count=0
    if a.components:
        supplemental=[];extra_metrics={};extra_times=[];effects=[]
        for p in sorted(a.components.glob('*/complete.json')):
            r=json.loads(p.read_text());cell=p.parent
            for name,digest in r['artifacts'].items():
                if sha(cell/name)!=digest:raise ValueError('Supplemental artifact mismatch')
                if name in ['predictions.jsonl.gz','matches.pkl.gz']:
                    large.append(dict(logical_path=f'components/{a.components.name}/{cell.name}/{name}',bytes=(cell/name).stat().st_size,
                        sha256=digest,role='supplemental_raw_evidence',public=False,recompute='component/source-half control command'))
            with (cell/'measurements.csv').open(encoding='utf-8',newline='') as f:times=list(csv.DictReader(f))
            extra_times.extend(times)
            row={k:v for k,v in r.items() if k!='artifacts'}
            row.update(latency_p95_ms=float(np.quantile([float(t['pipeline_ms']) for t in times],.95)),
                peak_allocated_bytes=max(int(t['peak_allocated_bytes']) for t in times))
            supplemental.append(row);extra_metrics[cell.name]=json.loads((cell/'metrics.json').read_text())
        if len(supplemental)!=10:raise ValueError('Expected eight component + two source-half cells')
        supplemental_count=len(supplemental)
        for size in [640,1280]:
            for s in [1,3]:
                names=[f'yolo26s_finetuned_{size}_S{s}T3',f'yolo26s_finetuned_{size}_S{s}_blur_only',
                       f'yolo26s_finetuned_{size}_S{s}_noise_only',f'yolo26s_finetuned_{size}_S{s}T1']
                sources=[raw_metrics.get(name,extra_metrics.get(name)) for name in names]
                for i,row in enumerate(sources[0]['overall_and_size']):
                    values=[x['overall_and_size'][i]['map50_95'] for x in sources]
                    effects.append(dict(inference_size=size,s_level=s,size=row['size'],
                        full_minus_blur_minus_noise_plus_control=sum(v*w for v,w in zip(values,[1,-1,-1,1])) if all(v is not None for v in values) else None,
                        full_ap=values[0],blur_ap=values[1],noise_ap=values[2],control_ap=values[3],
                        uncertainty='exploratory point estimate; no significance claim'))
        write_csv(a.out/'component_summary.csv',supplemental)
        write_csv(a.out/'component_effects.csv',effects)
        write_csv(a.out/'component_measurements.csv.gz',extra_times)
        compressed_json(a.out/'component_source_metrics.json.gz',extra_metrics)
        shutil.copyfile(a.components/'input_manifest.json',a.out/'component_input_manifest.json')
        save(a.out/'component_config.json',sanitize(json.loads((a.components/'config.json').read_text())))
    if a.pixel_scale:
        for name in ['pixel_recall.csv','pixel_image_counts.csv.gz','pixel_bin_definition.json']:
            shutil.copyfile(a.pixel_scale/name,a.out/name)
        save(a.out/'pixel_scale_receipt.json',json.loads((a.pixel_scale/'receipt.json').read_text()))
    attempts=[]
    for failure in a.run.glob('*/failure.json'):
        attempts.append(dict(run=a.run.name,cell=failure.parent.name,status='cell_attempt_failed',
            **json.loads(failure.read_text()),counts_as_measured_result=False))
        p=failure.parent/'predictions.jsonl.gz'
        if p.is_file():
            large.append(dict(logical_path=f'failed_attempt/{a.run.name}/{failure.parent.name}/{p.name}',
                bytes=p.stat().st_size,sha256=sha(p),role='failed_attempt_partial_predictions',public=False,
                recompute='failure evidence only; completed retry is separately indexed'))
    for stop in a.run.parent.glob('*/controller_stop.json'):
        attempts.append(dict(run=stop.parent.name,**json.loads(stop.read_text())))
        for p in stop.parent.glob('*/predictions.jsonl.gz'):
            large.append(dict(logical_path=f'aborted_core/{stop.parent.name}/{p.parent.name}/{p.name}',
                bytes=p.stat().st_size,sha256=sha(p),role='incomplete_excluded_predictions',public=False,
                recompute='not a completed experiment; preserve original interrupted artifact'))
    for candidate in a.frozen.parent.parent.iterdir():
        if candidate.is_dir() and (candidate/'started.json').is_file() and not (candidate/'receipt.json').is_file():
            attempts.append(dict(run=candidate.name,status='data_preparation_not_completed',
                started=sanitize(json.loads((candidate/'started.json').read_text())),counts_as_measured_result=False))
    save(a.out/'measured_attempt_log.json',attempts)
    diagnostics=[json.loads(p.read_text()) for p in sorted((a.run.parent.parent/'checks').glob('nano26_coordinate_diagnostic_*.json'))]
    save(a.out/'coordinate_validation_diagnostics.json',diagnostics)
    save(a.out/'measured_large_artifacts.json',dict(artifacts=large,local_only=True))
    # Update the existing matrix in the staged export, preserving its historical columns.
    repo=Path(__file__).resolve().parents[1]
    with (repo/'reports/core_matrix.csv').open(encoding='utf-8',newline='') as f:matrix=list(csv.DictReader(f))
    lookup={(r['model'].replace('_finetuned','_ft'),r['inference_size'],r['condition']):r for r in summaries}
    for row in matrix:
        s=lookup[(row['model'],int(row['inference_size']),row['condition'])]
        row.update(status='measured',new_protocol_admission='custom_native10_v1_measured',
            measured_ap50_95=s['ap50_95'],checkpoint_sha256=s['checkpoint_sha256'],
            complete_receipt_sha256=s['complete_receipt_sha256'],predictions_sha256=s['predictions_sha256'],
            metrics_sha256=s['metrics_sha256'])
    write_csv(a.out/'core_matrix.csv',matrix)
    save(a.out/'measured_export_manifest.json',dict(status='complete',core_completed=117,clean_completed=13,supplemental_completed=supplemental_count,
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.out.iterdir() if p.is_file()},
        code_sha256=sha(__file__),command_template='python code/publish_experiment.py --run <core> --frozen <data>/frozen.json --pilot <pilot> --analysis <analysis> --sampling <sampling> --cap-check <cap>/results.json --parity <parity> --out <new-export>'))
    print(json.dumps(dict(export=str(a.out),core_cells=117,clean_controls=13,measurements=len(measurements))),flush=True)


if __name__=='__main__':main()
