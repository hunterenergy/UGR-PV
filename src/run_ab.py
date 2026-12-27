"""Cache I/O and the model file digests used by the training runs."""
import json
import os
import hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'CN':[11,22,33], 'AU':[11,22,33,44,55], 'RO':[11,22,33]}
BASE = '68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a'
E5 = '45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1'

CORE = ('run_fusion.py','fusion_model.py','fusion_history.py','backbone.py',
        'load_data.py','ab_pool.py','knowledge.json','knowledge.py')
POLICY = ('ab_policy.py','run_ab.py')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@lru_cache(maxsize=1)
def check_backbone(size, mtime):
    if sha(ROOT/'models/llama/model.safetensors')!=BASE:
        raise ValueError('Unexpected Llama model')


def validate_base():
    stat = (ROOT/'models/llama/model.safetensors').stat()
    check_backbone(stat.st_size,stat.st_mtime_ns)


def hashes(names):
    return {k: sha(ROOT / ('knowledge' if k == 'knowledge.json' else 'src') / k)
            for k in names}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, data):
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        if path.suffix == '.pt':
            torch.save(data, f)
        elif path.suffix == '.npz':
            if any(np.asarray(v).dtype.hasobject for v in data.values()):
                raise ValueError('Object arrays cannot be safely replayed')
            np.savez_compressed(f, **data)
        else:
            f.write(json.dumps(data,allow_nan=False,ensure_ascii=False).encode('utf8'))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def tensors(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def arrays(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def guard(path, spec):
    if path.exists():
        if read(path)!=spec:
            raise ValueError(f'Incompatible {path}. Use a new output directory or replay tag.')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        write(path,spec)


def check_files(folder, expected):
    for name, digest in expected.items():
        if sha(folder/name) != digest:
            raise ValueError(f'Checksum mismatch for {folder/name}')


def _standardize(x, reference, axis):
    mu = reference.mean(axis, keepdims=True)
    sd = reference.std(axis, keepdims=True)
    return np.clip((x - mu) / np.maximum(sd, 1e-5), -6, 6)


def collect(views, ii):
    from fusion_history import route_and_text
    from knowledge import ITEMS
    data = views['standard']
    state = _standardize(data.state[ii],data.state[data.parts[0]],0)
    day = np.asarray(data.d,dtype='datetime64[D]').astype('int64')[ii]
    out = dict(site=data.s[ii], day=day, part=data.p[ii], index=ii, state=state,
               q=data.q[ii], entries=data.entries, weather=data.w[ii], power=data.x[ii],
               reference=data.reference[ii], state_mean=data.state[data.parts[0]].mean(0),
               state_sd=data.state[data.parts[0]].std(0).clip(min=1e-5))
    routes = route_and_text(ITEMS)[0]
    for pool, obj in views.items():
        ids = obj.ids[ii]
        out.update({pool+'_ids':ids, pool+'_cues':obj.cues[ii],
                    pool+'_profiles':obj.features[ii], pool+'_routes':routes[ids]})
    return out
