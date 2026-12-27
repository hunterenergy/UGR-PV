"""Count parameters from tensor metadata and paired 24-hour outputs from the B inputs.

The nominal active count keeps embeddings and all non-FFN parameters. It counts
3/16 of the feedforward matrices per token. The implementation evaluates the
full-width matrices before masking. This is not a measure of runtime or FLOPs.
"""
import argparse
from pathlib import Path
import json
import math
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import torch


def counts(root, output):
    with (root/'models/llama/model.safetensors').open('rb') as stream:
        header_size = int.from_bytes(stream.read(8),'little')
        header = json.loads(stream.read(header_size))
    sizes = {key: math.prod(value['shape']) for key,value in header.items() if key.startswith('model.')}
    frozen = sum(sizes.values())
    ffn = sum(value for key,value in sizes.items() if '.mlp.' in key)
    adapter = torch.load(output/'AU/sensitivity/11/model.pt',weights_only=True,map_location='cpu')['weights']
    trainable = sum(value.numel() for key,value in adapter.items() if not key.endswith('.load_bias'))
    total = frozen + trainable
    assert ffn>0 and ffn%16==0
    print('Forecast model only, excluding retrieval and scoring')
    print('Frozen',frozen,'trainable',trainable,'total',total)
    print('FFN weights, full',ffn,'per-token nominal',3*ffn//16)
    active = total-13*ffn//16
    print('Nominal active with embedding table',active,'excluding it',active-sizes['model.embed_tokens.weight'])
    outputs = 0
    for r in ['AU','CN','RO']:
        folder = output/r
        with np.load(folder/'sensitivity/inputs.npz') as z:
            n = int((z['part']<4).sum())
        seeds = len(json.loads((folder/'spec.json').read_text('utf8'))['seeds'])
        outputs += n*seeds*10
        print(r, 'B site-days',n,'K=8 outputs per seed',10*n,'expanded K=16 outputs per seed',18*n,'seeds',seeds)
    print('K=8 paired forecasts, all standard seeds in B',outputs)


def processor_name():
    import platform
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    if Path('/proc/cpuinfo').exists():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':',1)[1].strip()
    return platform.processor()


@torch.inference_mode()
def benchmark(output):
    """Time one site-day at a time with contiguous, pre-standardized CPU features."""
    import time
    from ab_policy import _compact, _net
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = output/'AU'
    local = folder/'local_replay/sensitivity/11'
    rank = torch.load(local/'policies.pt',weights_only=True,map_location='cpu')['k8']['pair']
    with np.load(folder/'sensitivity/inputs.npz') as z:
        d = z['part']==5
        q = d[z['part']>=4]
        x = {key:z[key][d] for key in ('state','reference','weather')}
        x.update({key:z['standard_'+key][d,:8] for key in ('profiles','routes','cues')})
    mu,sd = [v.numpy() for v in rank['norm']]
    z = np.clip((_compact(x)-mu)/sd,-6,6).astype(np.float32)
    assert z.shape[1:] == (8,50)
    models = []
    for member in rank['members']:
        net = _net(50,rank['width'],0.).eval()
        net.load_state_dict(member)
        models.append(net)
    assert len(models)==3
    # Each call performs three 50-32-1 forwards, item centering, ensemble averaging,
    # and argmax. No I/O, feature construction, vote, retrieval or power prediction.
    def choose(t):
        result = []
        for model in models:
            score = model(t).squeeze(-1)
            result.append(score-score.mean(1,keepdim=True))
        return torch.stack(result).mean(0).argmax(1).item()+1

    cases = torch.from_numpy(np.ascontiguousarray(z)).split(1)
    with np.load(local/'scores.npz') as ref:
        np.testing.assert_array_equal([choose(t) for t in cases],ref['k8_top'][q])
    rounds = []
    for _ in range(21):
        start = time.perf_counter_ns()
        for t in cases:
            choose(t)
        rounds.append((time.perf_counter_ns()-start)/len(cases)/1000.)
    print('CPU',processor_name(),'torch',torch.__version__,'threads',torch.get_num_threads())
    print('AU, seed 11, one window per call. Warm-up calls',len(cases),'timed sweeps',len(rounds),
          'calls per sweep',len(cases))
    print('Ranker only, microseconds per window, median [Q1, Q3]',
          np.round(np.percentile(rounds, [50,25,75]),3).tolist())


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args = cli.parse_args()
    counts(args.root, args.root/'extra_results')
    benchmark(args.root/'extra_results')
