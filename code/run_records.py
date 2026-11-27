"""Index successful cells by measured identity, including preserved retries."""
import json
from pathlib import Path


def completed_cell_paths(root):
    result={}
    for receipt in sorted(Path(root).glob('*/complete.json')):
        data=json.loads(receipt.read_text(encoding='utf-8'))
        key=f'{data["model"]}_{int(data["inference_size"])}_{data["condition"]}'
        if key in result:
            raise ValueError(f'Duplicate successful attempts for {key}; inspect explicitly rather than choose a best result')
        result[key]=receipt.parent
    return result
