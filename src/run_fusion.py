"""Local prompt templates, text embeddings, data assembly and model construction."""
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModel, LlamaConfig, LlamaModel
from ab_pool import _query
from load_data import load_region
from fusion_model import FusionForecaster, attach
from knowledge import TEXTS, retrieve

R = Path(__file__).resolve().parents[1]
T0 = time.perf_counter()
torch.set_float32_matmul_precision('high')


def log(*args):
    print(f'[{time.perf_counter()-T0:.1f}s]', *args, flush=True)


def prompt(hist,wx,site,date):
    # Unit conversions and integer display only. All 24 x 12 forecast fields retained.
    a=wx.astype(float).copy()
    a[:,:2]*=1000; a[:,2]/=100; a[:,4]*=100; a[:,5:7]*=10
    a[:,7]=(a[:,7]-273.15)*10; a[:,11]*=100
    rows=['%02d,'%(h+1)+','.join(map(str,row)) for h,row in enumerate(np.rint(a).astype(int))]
    return (f'Forecast the next 24 hourly normalized PV outputs for site Z{site}, Australia, {date:%Y-%m-%d}. '
            'Tilt, azimuth and panel type unknown. Hour ending, cloud water/ice (g/m2), pressure (hPa), '
            'humidity (%), cloud (%), east/north wind (0.1 m/s), air temperature (0.1 C), '
            'surface solar, thermal and top-of-atmosphere solar irradiance (W/m2), precipitation (0.01 mm):\n'
            +'\n'.join(rows)+f'\nPrevious week mean {hist.mean():.3f}, SD {hist.std():.3f}, max {hist.max():.3f}. '
            f'Next-day peak sunlight {a[:,8].max():.0f} W/m2, mean cloud {a[:,4].mean():.0f}%.')


@torch.no_grad()
def embeddings(texts, device='cuda'):
    t=AutoTokenizer.from_pretrained(R/'models/e5',local_files_only=True)
    m=AutoModel.from_pretrained(R/'models/e5',local_files_only=True).eval().to(device)
    out=[]
    for i in range(0,len(texts),48):
        inp=t(texts[i:i+48],return_tensors='pt',padding=True,truncation=True,max_length=512).to(device)
        h=m(**inp).last_hidden_state.float()
        out.append(F.normalize((h*inp.attention_mask.unsqueeze(-1)).sum(1),dim=-1).cpu().numpy())
    return np.concatenate(out)


def small_sample(s, p):
    # Preserve all sites and time partitions. Sample only dates with real observations.
    return np.concatenate([np.flatnonzero((s == site) & (p == period))[:count]
                           for site in np.unique(s)
                           for period, count in enumerate((25, 2, 4, 2, 2, 3))])



def source_hashes(region):
    files = [R / 'data' / 'solar.csv.gz']
    if region != 'AU':
        names = ['station01', 'station04'] if region == 'CN' else ['a', 'b', 'met']
        files = [R / 'data' / 'pv_real' / (name+'.csv') for name in names]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def prepare(region, smoke=False):
    device = 'cpu' if smoke else 'cuda'
    data = load_region(region, R/'data')
    if smoke:
        idx = small_sample(data.s, data.p)
        for name in ('x', 'y', 'w', 's', 'd', 'p'):
            setattr(data, name, getattr(data, name)[idx])
        data.parts = [np.flatnonzero(data.p==k) for k in range(6)]
    x, y, w, s, d, names = data.x, data.y, data.w, data.s, data.d, data.names
    data.power = torch.from_numpy(x).to(device)
    data.targets = torch.from_numpy(y).to(device)
    cyc = d.dayofyear.to_numpy()*2*np.pi/365.25
    data.state = np.column_stack([x,w.reshape(len(x),-1),np.sin(cyc),np.cos(cyc),
                                  np.eye(3)[s-1],np.ones((len(s),3))]).astype('float32')
    tok = AutoTokenizer.from_pretrained(R/'models/llama',local_files_only=True)
    if region == 'AU':
        inputs = [prompt(*z) for z in zip(x,w,s,d)]
    else:
        head = 'Global and direct irradiance W/m2, temperature C, humidity %, wind m/s'
        if region == 'RO':
            head += ', cloud %, diffuse W/m2'
        inputs = []
        for i, row in enumerate(w):
            txt = f'Forecast 24 hourly power values as fractions of nameplate for {region}-{names[s[i]-1]}, {d[i]:%Y-%m-%d}. {head}. Start at hour 00.\n'
            txt += '\n'.join(','.join(map(str,v)) for v in np.rint(row).astype(int))
            inputs.append(txt)
    data.prefix = tok(inputs,add_special_tokens=True,return_attention_mask=False)['input_ids']
    data.length = np.array(list(map(len,data.prefix)))
    qp = [_query(ww,h,region) for ww,h in zip(w,x)]
    e = embeddings(['passage: '+v for v in TEXTS]+['query: '+q for q,_ in qp], device=device)
    data.entries, data.q = e[:len(TEXTS)], e[len(TEXTS):]
    pairs = [retrieve(q,m,c,16 if region=='AU' else 8) for (q,m),c in zip(qp,data.q@data.entries.T)]
    data.ids = np.stack([i for i,c in pairs])
    data.cues = np.stack([c for i,c in pairs])
    attach(data, tok, region)
    if smoke:
        # Shorten prompts only for the CPU plumbing test. Exercise variable-length padding.
        data.prefix = [[t % 512 for t in v[:10+i%4]] for i,v in enumerate(data.prefix)]
        data.suffix = [[t % 512 for t in v[-(5+i%3):]] for i,v in enumerate(data.suffix)]
        data.length = np.array(list(map(len, data.prefix)))
    return data


def create_model(smoke):
    if smoke:
        cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        return FusionForecaster(LlamaModel(cfg), device='cpu', dtype=torch.float32, checkpoint=False)
    return FusionForecaster(R/'models/llama', device='cuda', dtype=torch.bfloat16, checkpoint=False)
