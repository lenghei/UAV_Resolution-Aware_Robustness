"""Copy selected legacy sources and weights with immutable provenance records."""
import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    import yaml
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--project', type=Path, required=True)
    a = p.parse_args()
    source, project = a.source.resolve(), a.project.resolve()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    archive = project / 'datasets/research_archive' / ('m1w3_import_' + stamp)
    archive.mkdir(parents=True, exist_ok=False)
    records = []

    def copy(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if sha(src) != sha(dst):
                raise FileExistsError(dst)
        else:
            with src.open('rb') as r, dst.open('xb') as w:
                shutil.copyfileobj(r, w)
        digest = sha(src)
        assert digest == sha(dst)
        records.append({'source': str(src), 'destination': str(dst), 'sha256': digest})

    names = ['run_data_pipeline.py', 'new_ieee_protocol.py', 'new_coco_statistics.py',
             'new_bootstrap_ci.py', 'new_ieee_predictor.py', 'new_evaluate_ieee.py',
             'new_config.yaml', 'new_post_training_config.yaml', 'new_requirements.txt',
             'visdrone_10class.yaml', 'new_test_ieee_protocol.py', 'new_test_coco_statistics.py']
    for name in names:
        src = source / name
        if src.is_file():
            copy(src, archive / name)
    leaf_adapter = source / 'new_ieee_access_paper/code/new_leaf_ieee_adapter.py'
    if leaf_adapter.is_file():
        copy(leaf_adapter, archive / leaf_adapter.name)
    registry = []
    for arch in ['yolov8s', 'yolo11s', 'yolo26s', 'yolov8n', 'yolo11n', 'yolo26n']:
        for state in ['zero_shot', 'finetuned']:
            folder = arch + ('_visdrone_ft_640' if arch.endswith('n') else '_visdrone_ft')
            src = source / (arch + '.pt') if state == 'zero_shot' else source / 'runs/finetune_visdrone' / folder / 'weights/best.pt'
            entry = {'id': arch + '_' + state, 'external': False, 'source': str(src),
                     'exists': src.is_file(), 'training_imgsz': None, 'epoch_budget': None,
                     'selected_epoch': None, 'seed': None, 'class_mapping': 'pending_load',
                     'split_exposure': 'unknown', 'admission': 'not_loaded'}
            if src.is_file():
                dst = project / 'models/checkpoints' / entry['id'] / src.name
                copy(src, dst)
                entry.update(path=str(dst), sha256=sha(dst))
                args = src.parent.parent / 'args.yaml' if state == 'finetuned' else None
                if args is not None and args.exists():
                    copy(args, dst.parent / 'args.yaml')
                    meta = yaml.safe_load(args.read_text(encoding='utf-8'))
                    entry.update(training_imgsz=meta.get('imgsz'), epoch_budget=meta.get('epochs'),
                                 seed=meta.get('seed'), architecture_claim=meta.get('model'),
                                 dataset_config=meta.get('data'), args_sha256=sha(args))
            registry.append(entry)
    leaf = Path('E:/ForStudy/code/uavgap/models/checkpoints/external_leaf_yolo_n/best.pt')
    e = {'id': 'leaf_yolo_n_external', 'external': True, 'source': str(leaf),
         'exists': leaf.exists(), 'admission': 'implementation_missing',
         'implementation_expected': 'E:/ForStudy/code/LEAF-YOLO-main',
         'training_imgsz': None, 'selected_epoch': None, 'seed': None,
         'source_repository': 'https://github.com/highquanglity/LEAF-YOLO'}
    if leaf.exists():
        dst = project / 'models/checkpoints/leaf_yolo_n_external/best.pt'
        copy(leaf, dst)
        e.update(path=str(dst), sha256=sha(dst))
        for name in ['opt.yaml', 'hyp.yaml', 'leaf-sizen.yaml']:
            src = leaf.parent / name
            if src.exists():
                copy(src, dst.parent / name)
        meta = yaml.safe_load((leaf.parent / 'opt.yaml').read_text())
        e.update(training_imgsz_record=meta.get('img_size'), epoch_budget=meta.get('epochs'))
    registry.append(e)
    save(archive / 'copy_manifest.json', {'created_utc': stamp, 'files': records, 'checkpoints': registry})
    private = project / 'datasets/checkpoints.local.json'
    if private.exists():
        raise FileExistsError(private)
    save(private, registry)
    summary = [{'id': e['id'], 'exists': e['exists'], 'sha256': e.get('sha256'),
                'training_imgsz': e.get('training_imgsz'), 'epoch_budget': e.get('epoch_budget'),
                'seed': e.get('seed'), 'external': e['external'], 'admission': e['admission']}
               for e in registry]
    save(project / 'main/experiments/exp01_asset_audit/checkpoints.json', summary)
    print(json.dumps({'archive': str(archive), 'files_copied_verified': len(records),
                      'checkpoints_found': sum(x['exists'] for x in registry), 'candidates': len(registry)}))


if __name__ == '__main__':
    main()
