"""Controlled UGR-PV retraining and paired forecasts for candidate-count tests.

The 8-item forecaster, including its early stopping rule, stays fixed across
candidate counts. The final column after the k items always holds the fixed
numeric control. Variants are trained from the same initial shared tensors.
"""
from copy import copy

import numpy as np
import torch
from torch import nn

from ab_pool import _ab, _indices, offline_ab
from fusion_model import ARMS, alternatives, inputs
from run_fusion import create_model, log


def _new(seed, smoke, variant):
    if variant not in ('full', 'no_moe', 'no_ia3'):
        raise ValueError(f'Unknown forecaster variant: {variant}')
    torch.manual_seed(int(seed))
    # Build once with the same initialization order for all variants.
    # Removing the router before construction would shift the seed stream
    # for all of the projection, residual, forecasting and fusion layers.
    model = create_model(smoke)
    for block in model.layers:
        if variant == 'no_moe':
            block.moe = False
            del block.router, block.load_bias
        if variant == 'no_ia3':
            block.ia3 = False
            del block.kv_scale, block.ffn_scale
    return model


def restore(weights, seed, smoke, variant):
    """Strictly reload the matching adapter, routing buffers and fusion layers."""
    model = _new(seed, smoke, variant)
    model.load_trainable_state(weights)
    return model.eval().requires_grad_(False)


def train(data, seed, epochs, batch, smoke, variant):
    """Run the original eight-item A/Av protocol with the selected architecture."""
    tr, va = data.parts[:2]
    if (epochs < 1 or batch < 1 or data.ids.shape != (len(data.s), 8)
            or data.bank.shape != (len(data.s), 10, 24, 6)):
        raise ValueError('Expected positive epochs/batch and eight training candidates')
    if (not len(tr) or not len(va) or not (data.p[tr] == 0).all()
            or not (data.p[va] == 1).all() or data.d[tr].max() >= data.d[va].min()):
        raise ValueError('Expect chronological A-fit and A-validation only')
    model = _new(seed, smoke, variant)
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('gate.')]
    with torch.no_grad():
        model.head.bias.copy_(data.targets[tr.tolist()].mean(0))
    rates = [('head.', 5e-5), (('proj.', 'pos', 'residual.'), 1.5e-4),
             ('layers.', 3e-4), ('numeric.', 5e-4), ('gate.', .002)]
    groups = [dict(lr=lr, params=[v for n, v in model.named_parameters()
                                  if v.requires_grad and n.startswith(key)]) for key, lr in rates]
    if {id(p) for g in groups for p in g['params']} != {id(p) for p in params}:
        raise RuntimeError('Unassigned trainable parameters')
    opt = torch.optim.AdamW(groups, weight_decay=.01, fused=not smoke)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best, best_epoch = np.inf, 0
    for epoch in range(1, epochs+1):
        model.train()
        mode = rng.choice(4, len(tr), p=[.4, .2, .1, .3])
        slot = rng.integers(1, 9, len(tr))
        slot[(mode == 0) | ~data.available[tr]] = 0
        text = (mode == 1) | (mode == 3)
        token = (mode == 2) | (mode == 3)
        order = np.argsort(data.length[tr]+rng.random(len(tr)))
        batches = [order[j:j+batch] for j in range(0, len(tr), batch)]
        rng.shuffle(batches)
        for q in batches:
            rows = tr[q]
            ids, mask, power, feat, enable, active = inputs(data, rows, slot[q], text[q], token[q])
            forecast0 = model(ids, mask, power, profile=feat, token=enable)
            y = data.targets[rows.tolist()]
            mix, _ = model.blend(forecast0.detach(), feat, active)
            loss = (forecast0-y).square().mean()
            gate_loss = ((mix-y).square().mean(-1)*active).sum() / active.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            (loss+gate_loss).backward()
            nn.utils.clip_grad_norm_(backbone, 1., error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(model.gate.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        sched.step()
        model.eval()
        val = alternatives(model, data, va, batch=min(batch, 6))
        losses = {k: float(np.square(val[k][:, 1:]-data.y[va, None, :]).mean()) for k in ARMS}
        losses['reject'] = float(np.square(val['A'][:, 0]-data.y[va]).mean())
        objective = .4*losses['reject'] + .6*np.mean([losses[k] for k in ARMS])
        if not np.isfinite(objective):
            raise FloatingPointError('Non-finite validation loss')
        if not smoke:
            log(variant, 'epoch', epoch, 'validation MSE', round(float(objective), 7))
        if objective < best:
            best, best_epoch = float(objective), epoch
            state = model.trainable_state()
        elif epoch-best_epoch >= 3:
            break
    model.load_trainable_state(state)
    model.eval().requires_grad_(False)
    return model, dict(best_epoch=best_epoch, validation_mse=best), state


def _half(data, start):
    if data.ids.shape != (len(data.s), 16) or data.bank.shape != (len(data.s), 18, 24, 6):
        raise ValueError('Expected a 16-item view with two controls')
    view = copy(data)
    for key in ('ids', 'cues', 'features'):
        setattr(view, key, getattr(data, key)[:, start:start+8])
    # The eight-item kernels put the fixed control in slot 9. In the 16-item
    # parent view that same slot is the ninth candidate, so remap explicitly.
    view.bank = torch.cat((data.bank[:, :1], data.bank[:, start+1:start+9],
                           data.bank[:, 17:18]), dim=1)
    return view


@torch.no_grad()
def tail(model, data, ii, batch):
    """Forecast items 9..16 only, reusing the shared prompt KV cache per batch."""
    if model.training or not isinstance(batch, (int, np.integer)) or batch < 1:
        raise ValueError('Use eval mode and a positive batch size')
    view = _half(data, 8)
    ii = _indices(view, ii)
    step = min(batch, 6)
    result = np.empty((len(ii), 8, 24), dtype=np.float32)
    order = view.length[ii].argsort()
    for start in range(0, len(ii), step):
        loc = order[start:start+step]
        rows = ii[loc]
        length = int(view.length[rows].min())
        prefix = torch.tensor([view.prefix[i][:length] for i in rows], device=view.power.device)
        cache = model.encode_prefix(prefix)
        kv = [(a.repeat_interleave(8, 0), b.repeat_interleave(8, 0)) for a, b in cache]
        out = _ab(model, view, np.repeat(rows, 8), np.tile(np.arange(1, 9), len(rows)), length, kv)
        result[loc] = out.reshape(len(rows), 8, 24).float().cpu().numpy()
        del kv, cache
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite 16-candidate forecasts')
    return result


def forecast(model, data, ii, batch):
    """Return predictions [n, k+2, 24], with slots 0 and k+1 as controls."""
    k = data.ids.shape[1]
    if k not in (8, 16) or data.bank.shape != (len(data.s), k+2, 24, 6):
        raise ValueError('Supply eight or sixteen items. Four uses the first four of eight.')
    first = data if k == 8 else _half(data, 0)
    baseline = offline_ab(model, first, ii, batch=min(batch, 6))
    if k == 8:
        return baseline
    return np.concatenate((baseline[:, :9], tail(model, data, ii, batch), baseline[:, 9:]), axis=1)
