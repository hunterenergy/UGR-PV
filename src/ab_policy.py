"""Ranking model for nested candidate sets."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _scale(x, axis):
    return (torch.from_numpy(x.mean(axis, keepdims=True).copy()),
            torch.from_numpy(x.std(axis, keepdims=True).clip(min=1e-5).copy()))


def _norm(x, norm):
    mean, sd = [t.numpy() for t in norm]
    return np.clip((x - mean) / sd, -6, 6).astype('f')


def _compact(f):
    """Specialist minus fixed, ensemble and recent 7-day profiles, before forecasting."""
    mu, sd, dist, count, recent, g = np.moveaxis(f['profiles'], -1, 0)
    ref, rsd, rd = np.moveaxis(f['reference'][:, None, :, :3], -1, 0)
    mask = (g > .015).astype('f')
    weight = mask / mask.sum(-1, keepdims=True).clip(min=1)
    def avg(a):
        return np.sum(a * weight, axis=-1)
    def rms(a):
        return np.sqrt(avg(a*a))
    def diff(a):
        return np.abs(np.diff(a, axis=-1)).max(-1)
    mid = mu.mean(1, keepdims=True)
    delta = mu-ref
    local = [avg(delta), rms(delta), avg(mu-mid), rms(mu-mid), diff(delta),
             avg(mu-recent), rms(mu-recent)-rms(ref-recent),
             avg(sd-rsd), rms(sd), avg(np.log1p(dist)-np.log1p(rd)),
             avg(sd / np.abs(mu).clip(min=.05)), avg(delta*g),
             avg(delta*(ref-recent)), avg(delta*(mid-ref)),
             avg(delta*rsd), avg(mu), diff(mu), avg(count)/12.]
    day = [avg(g), g.max(-1), diff(g), mask.mean(-1), avg(recent), avg(ref),
           avg(rsd), avg(np.log1p(rd)), rms(ref-recent), avg(mid-ref),
           avg(mu.std(1, keepdims=True)), avg(sd.mean(1,keepdims=True))]
    # Include site, annual phase, temperature, humidity, wind and a sky proxy.
    w = f['weather']
    if w.shape[-1] == 12:
        weather = [w[:,:,7]-273.15, w[:,:,3], np.hypot(w[:,:,5],w[:,:,6]), w[:,:,4]]
    else:
        weather = [w[:,:,2], w[:,:,3], w[:,:,4], w[:,:,1]]
    day.extend(avg(v[:,None]) for v in weather)
    site_season = np.broadcast_to(f['state'][:,None,-8:-3], (*mu.shape[:2], 5))
    return np.concatenate([np.eye(8,dtype='f')[f['routes']], f['cues'],
                           np.stack(local+day,axis=-1), site_season],axis=-1).astype('f')


def _net(n, width, drop):
    return nn.Sequential(nn.Linear(n, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, 1))


def _rank(x, cost, seed, mode, smoke):
    """Fixed budget in every chronological fold, no later labels for early stopping."""
    scale = max(float(np.sqrt(np.mean((cost-cost.mean(1,keepdims=True))**2))), 1e-9)
    target = torch.tensor((cost.mean(1,keepdims=True)-cost)/scale, dtype=torch.float32)
    gap = target[:,:,None]-target[:,None,:]
    weight = gap.clamp(0, 3.)
    norm = _scale(x, (0,1))
    z = torch.from_numpy(_norm(x, norm))
    width = 32
    members = []
    for j in range(3):
        torch.manual_seed(int(seed)+j*971)
        net = _net(x.shape[-1], width, .1)
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.04)
        for _ in range(2 if smoke else 22):
            for idx in torch.randperm(len(z)).split(48):
                s = net(z[idx]).squeeze(-1)
                s = s-s.mean(1,keepdim=True)
                reg = F.smooth_l1_loss(s, target[idx])
                if mode == 'pair':
                    w = weight[idx]
                    ranking = (w * F.softplus(s[:,None,:]-s[:,:,None])).sum()/w.sum().clamp_min(1.)
                    loss = ranking + .15*reg
                else:
                    loss = reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        members.append(net.state_dict())
    return dict(norm=norm, members=members, width=width)


@torch.no_grad()
def _scores(x, rank):
    z = torch.from_numpy(_norm(x, rank['norm']))
    model = _net(x.shape[-1], rank['width'], 0.).eval()
    out = []
    for weights in rank['members']:
        model.load_state_dict(weights)
        s = model(z).squeeze(-1).numpy()
        out.append(s-s.mean(1,keepdims=True))
    return np.stack(out)
