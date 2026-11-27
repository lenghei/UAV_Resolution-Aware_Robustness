"""External LEAF adapter. Author source stays outside this repository.

Uses the author's fused FP32 network and square letterbox. Research NMS uses
multi-label objectness*class scores, IoU .7, cap3000 and no time cutoff, rather
than the author's published FP16/.01/.5 testing settings. Compare re-evaluations
as an external track; do not attribute differences to architecture alone.
"""
import contextlib
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.ops import nms


def leaf_nms(prediction, conf=.001, iou=.7, max_det=3000):
    if prediction.ndim != 3 or prediction.shape[0] != 1 or prediction.shape[2] != 15:
        raise ValueError('Expected decoded batch1 native10 LEAF predictions')
    x=prediction[0]; x=x[x[:,4]>conf].clone()
    if not len(x):
        return prediction.new_zeros((0,6))
    scores=x[:,5:]*x[:,4:5]
    box=torch.cat((x[:,:2]-x[:,2:4]/2,x[:,:2]+x[:,2:4]/2),1)
    indices,classes=(scores>conf).nonzero(as_tuple=True)
    x=torch.cat((box[indices],scores[indices,classes,None],classes[:,None].float()),1)
    x=x[x[:,4].argsort(descending=True)[:30000]]
    selected=nms(x[:,:4]+x[:,5:6]*4096,x[:,4],iou)[:max_det]
    return x[selected]


class LeafAdapter:
    def __init__(self, weights, repo):
        repo=Path(repo)
        source=json.loads((repo/'source_manifest.json').read_text(encoding='utf-8'))
        for row in source['files']:
            data=(repo/row['path']).read_bytes()
            if hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=row['sha']:
                raise ValueError('LEAF source blob mismatch: '+row['path'])
        sys.path.insert(0,str(repo))
        import models.yolo
        from utils.datasets import letterbox
        from utils.general import scale_coords
        self.letterbox,self.scale_coords=letterbox,scale_coords
        checkpoint=torch.load(weights,map_location='cpu',weights_only=False)
        network=checkpoint.get('ema') or checkpoint['model']
        self.names=network.names
        if not isinstance(self.names,dict):
            self.names=dict(enumerate(self.names))
        network=network.float()
        for module in network.modules():
            if isinstance(module,torch.nn.Upsample):
                module.recompute_scale_factor=None
        with contextlib.redirect_stdout(io.StringIO()):
            self.model=network.fuse().eval().to('cuda:0')
        self.predictor=SimpleNamespace(last_tensor_shape=None)

    @torch.inference_mode()
    def predict(self,array,**kwargs):
        size=kwargs['imgsz']
        tick=time.perf_counter()
        image=self.letterbox(array,new_shape=(size,size),auto=False,stride=32)[0]
        image=np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1))
        tensor=torch.from_numpy(image).to('cuda:0').float().unsqueeze(0)/255.
        self.predictor.last_tensor_shape=list(tensor.shape)
        torch.cuda.synchronize();pre=(time.perf_counter()-tick)*1000
        tick=time.perf_counter();raw=self.model(tensor,augment=False)[0]
        torch.cuda.synchronize();forward=(time.perf_counter()-tick)*1000
        tick=time.perf_counter()
        detected=leaf_nms(raw,kwargs['conf'],kwargs['iou'],kwargs['max_det'])
        if len(detected):
            self.scale_coords(tensor.shape[2:],detected[:,:4],array.shape)
        torch.cuda.synchronize();post=(time.perf_counter()-tick)*1000
        return [SimpleNamespace(orig_shape=array.shape[:2],boxes=SimpleNamespace(data=detected),
            speed=dict(preprocess=pre,inference=forward,postprocess=post))]
