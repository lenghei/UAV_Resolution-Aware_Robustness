"""Export complete compact historical/smoke evidence without copying source media."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_value(value):
    if isinstance(value, dict):
        return {k: safe_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [safe_value(v) for v in value]
    if isinstance(value, str) and re.search(r'[A-Za-z]:[\\/]', value):
        found = re.search(r'sha256[: ]+([0-9a-f]{64})', value, re.I)
        return 'local_asset:' + (found.group(1) if found else Path(value.replace('\\', '/')).name)
    return value


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def gzip_bytes(path, content):
    with Path(path).open('xb') as f:
        with gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as gz:
            gz.write(content)


def csv_bytes(rows, fields):
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode('utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--provenance', type=Path, required=True)
    p.add_argument('--legacy-source', type=Path, required=True)
    p.add_argument('--smoke-run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with a.provenance.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames + ['evidence_status']
        original = list(reader)
    records = []
    source_paths = set()
    for row in original:
        for source in row['source_result_file'].split(';'):
            source_paths.add(source.strip())
        records.append({**safe_value(row), 'evidence_status': 'historical_reported_not_new_measurement'})
    gzip_bytes(a.out/'legacy_metrics.csv.gz', csv_bytes(records, fields))
    source_data, artifacts = {}, []
    for logical in sorted(source_paths):
        relative = logical.removeprefix('data/source_results/').removeprefix('data/')
        src = (a.legacy_source/relative).resolve()
        if not src.is_relative_to(a.legacy_source.resolve()):
            raise ValueError('Source escapes declared root')
        item = {'artifact_id': logical, 'status': 'missing'}
        if src.is_file():
            item.update(status='found_hashed_not_prediction_replayed', sha256=digest(src), bytes=src.stat().st_size)
            if src.suffix == '.json':
                source_data[logical] = safe_value(json.loads(src.read_text(encoding='utf-8-sig')))
            elif src.suffix == '.csv':
                with src.open(encoding='utf-8-sig') as f:
                    source_data[logical] = safe_value(list(csv.DictReader(f)))
        artifacts.append(item)
    gzip_bytes(a.out/'legacy_source_results.json.gz', json.dumps(source_data, ensure_ascii=False, allow_nan=False).encode())
    write_json(a.out/'legacy_artifacts.json', artifacts)
    # Index large raw evidence in source trees without moving or republishing it.
    large = []
    for tree in ['ieee_results_v3', 'ieee_results_resolution_640']:
        if not (a.legacy_source/tree).exists():
            continue
        for src in sorted((a.legacy_source/tree).rglob('*')):
            if src.is_file() and ('predict' in src.name or 'cache' in src.name):
                large.append({'artifact_id':src.relative_to(a.legacy_source).as_posix(),
                              'bytes':src.stat().st_size, 'sha256':digest(src), 'storage':'local_only'})
    write_json(a.out/'large_artifacts.json', large)
    manifest = json.loads((a.smoke_run/'manifest.json').read_text(encoding='utf-8'))
    write_json(a.out/'smoke_run.json', safe_value(manifest))
    gzip_bytes(a.out/'smoke_predictions.jsonl.gz', (a.smoke_run/'predictions.jsonl').read_bytes())
    measure = manifest['measurements']
    flattened = [{**{k:v for k,v in r.items() if k != 'stage_ms'},
                  **{k+'_ms':v for k,v in r['stage_ms'].items()}} for r in measure]
    with (a.out/'smoke_measurements.csv').open('xb') as f:
        f.write(csv_bytes(flattened, list(flattened[0])))
    overall = {}
    for r in records:
        if r['manuscript_metric']=='all.map50_95' and r['metric']=='map50_95_percent' and r['task_label_space']=='native10':
            key=(r['model'], int(r['input_resolution']), r['condition'])
            value=float(r['result_value'])
            if key in overall and overall[key]!=value:
                raise ValueError('Conflicting reported metric')
            overall[key]=value
    rows=[]
    models=[(m,[640,960,1280]) for m in ['yolov8s_ft','yolo11s_ft','yolo26s_ft']]
    models += [(m,[640]) for m in ['yolov8n_ft','yolo11n_ft','yolo26n_ft','leaf_yolo_n_external']]
    for model,sizes in models:
        for size in sizes:
            for condition in ['CLEAN']+[f'S{s}T{t}' for s in range(1,4) for t in range(1,4)]:
                value=overall.get((model,size,condition))
                rows.append({'model':model,'inference_size':size,'condition':condition,
                             'role':'clean_control' if condition=='CLEAN' else 'core',
                             'status':'planned_redo',
                             'historical_status':'historical_reported' if value is not None else 'not_measured',
                             'historical_ap_percent':'' if value is None else value,
                             'new_protocol_admission':'pending',
                             'external':model.startswith('leaf')})
    assert sum(r['role']=='core' for r in rows)==117
    assert sum(r['role']=='clean_control' for r in rows)==13
    with (a.out/'core_matrix.csv').open('xb') as f:
        f.write(csv_bytes(rows,list(rows[0])))
    catalog={'source_zip_provenance_sha256':digest(a.provenance), 'historical_rows':len(records),
             'source_artifacts':len(artifacts),'found_source_artifacts':sum(x['status']!='missing' for x in artifacts),
             'core_cells':117,'clean_controls':13,'new_core_completed':0,'historically_reported_core_cells':sum(r['role']=='core' and r['historical_status']=='historical_reported' for r in rows),
             'smoke_prediction_rows':len(measure),'large_local_files':len(large),
             'historical_status':'Reported metrics preserved; raw prediction replay and protocol admission pending',
             'public_files':{}}
    for path in sorted(a.out.iterdir()):
        if path.is_file():catalog['public_files'][path.name]={'bytes':path.stat().st_size,'sha256':digest(path)}
    write_json(a.out/'result_catalog.json',catalog)
    print(json.dumps({k:v for k,v in catalog.items() if k!='public_files'},indent=2))


if __name__=='__main__':main()
