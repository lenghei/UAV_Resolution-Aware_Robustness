"""Audit native VisDrone split files without rewriting data or labels."""
import argparse
import collections
import json
from pathlib import Path
from asset_audit import sha, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    import cv2
    rows, counts, issues = [], collections.Counter(), []
    images = sorted((a.split_root / 'images').glob('*.jpg'))
    if not images:
        raise ValueError('No images found')
    labels = {x.stem for x in (a.split_root / 'annotations').glob('*.txt')}
    if labels != {x.stem for x in images}:
        raise ValueError('Image/annotation membership differs')
    for image in images:
        label = a.split_root / 'annotations' / (image.stem + '.txt')
        array = cv2.imread(str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if array is None:
            raise ValueError(image)
        h,w = array.shape[:2]
        for index, line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
            values = line.rstrip(',').split(',')
            if len(values) != 8:
                issues.append([image.stem,index,'field_count']);continue
            x,y,bw,bh,score,cat,trunc,occ = map(int,values)
            counts[str(cat)] += 1
            if cat not in range(12) or score not in (0,1) or bw <= 0 or bh <= 0:
                issues.append([image.stem,index,'invalid_annotation'])
            elif min(x,y) < 0 or x+bw > w or y+bh > h:
                issues.append([image.stem,index,'out_of_bounds_preserved'])
        rows.append({'id':image.stem,'path':str(image),'width':w,'height':h,
                     'image_sha256':sha(image),'native_label_sha256':sha(label),
                     'scene_group':None,'role':'unassigned','exposure':'unknown'})
    result={'status':'inventory_only_not_split_admission','split_root':str(a.split_root),
            'images':rows,'class_row_counts':dict(counts),'issues':issues}
    save(a.out,result)
    print(json.dumps({'images':len(rows),'native_rows':sum(counts.values()),'issues':len(issues),'manifest_sha256':sha(a.out)}))


if __name__ == '__main__':
    main()
