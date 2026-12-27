"""Numeric knowledge as an attention token (A), a per-hour gate (B), or both."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from backbone import Forecaster

# A/B share the same predictors, candidate set and weights. A decision is the
# position in the retrieval list (1..8). Zero always means no item.
ARMS = ('text', 'numeric', 'A', 'B', 'AB')


class FusionForecaster(Forecaster):
    def __init__(self, model_dir, **kwargs):
        super().__init__(model_dir, **kwargs)
        dev = self.pos.device
        hidden = self.pos.shape[-1]
        self.numeric = nn.Sequential(nn.Linear(48, 128), nn.GELU(),
                                     nn.Linear(128, hidden)).to(dev)
        nn.init.normal_(self.numeric[-1].weight, std=.003)
        nn.init.zeros_(self.numeric[-1].bias)
        self.gate = nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 1)).to(dev)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, ids, attention, power, prefix=None, profile=None, token=None):
        """Insert one continuous token before the 13 power patches when enabled."""
        if profile is None:
            return super().forward(ids, attention, power, prefix=prefix)
        if prefix is not None and self.training:
            raise ValueError('Prefix reuse requires evaluation mode')
        if profile.shape != (len(ids), 24, 6) or power.shape != (len(ids), 168):
            raise ValueError('Expected 24 hourly profiles and 168 past power observations')
        valid = profile[..., 3].gt(0).all(1)
        if token is not None:
            valid = valid & token.bool()
        # Keep the same magnitude and time coordinates as the original power patches.
        # A masked position is skipped both by RoPE and by causal attention.
        mean, sd = profile[..., 0].float(), profile[..., 1].float()
        with torch.autocast(device_type=power.device.type, enabled=False):
            numeric = self.proj(mean) + self.numeric(torch.cat((mean, sd), -1))
            numeric = torch.where(valid[:, None], numeric, 0.)
            patches = self.proj(power.float().unfold(-1, 24, 12)) + self.pos
            patches = patches + .02 * self.residual(patches)
        text = self.embed(ids)
        x = torch.cat([text, numeric[:, None].to(text.dtype), patches.to(text.dtype)], 1)
        mask = torch.ones_like(ids, dtype=torch.bool) if attention is None else attention.bool()
        mask = F.pad(torch.cat([mask, valid[:, None]], 1), (0, 13), value=True)
        last = self._run(x, mask, prefix)
        with torch.autocast(device_type=power.device.type, enabled=False):
            return self.head(last)

    def blend(self, forecast, profile, adopt):
        """Fuse on the original power scale, conditional on one chosen item."""
        mu, sd, dist, count, recent, irradiance = profile.float().unbind(-1)
        use = adopt[:, None].bool() & (count > 0)
        x = torch.stack([mu, sd, torch.log1p(dist), count / 12., recent, irradiance,
                         forecast, mu-forecast, (mu-recent).abs(),
                         (sd / mu.abs().clamp_min(.05)).clamp_max(5.)], -1)
        alpha = self.gate(x).squeeze(-1).sigmoid()
        alpha = torch.where(use, alpha, 0.)
        return torch.where(use, torch.lerp(forecast, mu, alpha), forecast), alpha


def attach(data, tok, region):
    from fusion_history import build_history, route_and_text
    from knowledge import ITEMS, TEXTS
    routes, rules = route_and_text(ITEMS)
    text = ['\nPV mechanism: '+t+' '+r for t, r in zip(TEXTS, rules)]
    data.suffix = tok(text, add_special_tokens=False, return_attention_mask=False)['input_ids']
    data.ids, data.cues = data.ids[:, :8], data.cues[:, :8]
    if data.ids.shape != (len(data.s), 8):
        raise ValueError('Expected eight retrieved items per window')
    history = build_history(data, region)
    data.reference = history[:, 0].copy()
    data.features = history[np.arange(len(history))[:, None], routes[data.ids]]
    data.available = (data.reference[..., 3] > 0).all(-1)
    if not data.available[np.concatenate(data.parts[1:])].all():
        raise ValueError('Insufficient historical matches after training')
    # Slot 0 is never allowed to carry numeric information. Slot 9 is a
    # separately labelled fixed GHI/season control, outside candidate selection.
    bank = np.concatenate([np.zeros_like(data.reference[:, None]),
                           data.features, data.reference[:, None]], axis=1)
    data.bank = torch.from_numpy(bank).to(data.power.device)
    return data


def pack_text(data, ii, slots, text, skip=0):
    seq = []
    for i, pos, use_text in zip(ii, slots, text):
        tokens = data.prefix[i][skip:]
        if use_text and 1 <= pos <= 8:
            tokens = tokens + data.suffix[data.ids[i, pos-1]]
        seq.append(tokens)
    length = np.array(list(map(len, seq)))
    pad = np.zeros((len(seq), int(length.max())), dtype=np.int64)
    for i, row in enumerate(seq):
        pad[i, :len(row)] = row
    mask = np.arange(pad.shape[1])[None, :] < length[:, None]
    device = data.power.device
    return torch.from_numpy(pad).to(device), torch.from_numpy(mask).to(device)


def inputs(data, ii, slots, use_text, use_numeric, skip=0):
    slots = np.where(data.available[ii], slots, 0)
    ids, mask = pack_text(data, ii, slots, use_text, skip)
    rows = torch.as_tensor(ii, dtype=torch.long, device=data.power.device)
    pos = torch.as_tensor(slots, dtype=torch.long, device=rows.device)
    prof = data.bank[rows, pos]
    enable = torch.as_tensor(use_numeric, dtype=torch.bool, device=rows.device) & (pos > 0)
    return ids, mask, data.power[rows], prof, enable, pos > 0


@torch.no_grad()
def one_pass(model, data, ii, slots, arm):
    """Online path. Decisions precede forecasting. Never access observed targets."""
    if model.training or arm not in ARMS:
        raise ValueError('Use eval mode and a known arm')
    ii, slots = np.asarray(ii), np.asarray(slots)
    if ii.ndim != 1 or slots.shape != ii.shape or slots.dtype.kind not in 'ui' or np.any((slots < 0) | (slots > 8)):
        raise ValueError('Specify one reject/accept decision per window')
    text = np.full(len(ii), arm != 'numeric')
    token = np.full(len(ii), arm in ('numeric', 'A', 'AB'))
    ids, mask, power, prof, enable, active = inputs(data, ii, slots, text, token)
    pred = model(ids, mask, power, profile=prof, token=enable)
    if arm in ('B', 'AB'):
        return model.blend(pred, prof, active)
    return pred, torch.zeros_like(pred)


@torch.no_grad()
def alternatives(model, data, ii, batch=8):
    """Offline paired labels and counterfactual controls. Cache the common prefix.

    Evaluate three text/token layouts. The two gated outputs reuse the same
    hidden forecasts. Prefix caches, targets and predictions stay in memory.
    """
    if model.training:
        raise ValueError('Freeze the predictor before comparing alternatives')
    order = data.length[ii].argsort()
    result = {arm: np.empty((len(ii), 9, 24), np.float32) for arm in ARMS}
    result.update({k: np.empty((len(ii), 24), np.float32)
                   for k in ('fixed_token', 'fixed_gate', 'fixed_token_gate')})
    # 0 reject, 1:9 text, 9:17 numeric only, 17:25 text and numeric, 25 fixed token.
    pos = np.array([0, *range(1, 9), *range(1, 9), *range(1, 9), 9])
    text = np.r_[False, np.ones(8, bool), np.zeros(8, bool), np.ones(8, bool), False]
    token = np.arange(len(pos)) >= 9
    dev = data.power.device
    for beg in range(0, len(ii), batch):
        loc = order[beg:beg+batch]
        rows = ii[loc]
        length = int(data.length[rows].min())
        prefix = torch.tensor([data.prefix[i][:length] for i in rows], device=dev)
        cache = model.encode_prefix(prefix)
        # Bound replicated K/V memory even for long meteorological prompts.
        plain, mixed = [], []
        for start in range(0, len(pos), 9):
            sub = slice(start, start+9)
            n = len(pos[sub])
            repeat = lambda v: np.tile(v[sub], len(rows))
            cfg = inputs(data, np.repeat(rows, n), repeat(pos), repeat(text), repeat(token), length)
            ids, mask, power, prof, enable, active = cfg
            kv = [(a.repeat_interleave(n, 0), b.repeat_interleave(n, 0)) for a, b in cache]
            pred = model(ids, mask, power, prefix=kv, profile=prof, token=enable)
            gate, _ = model.blend(pred, prof, active)
            plain.append(pred.reshape(len(rows), n, 24))
            mixed.append(gate.reshape(len(rows), n, 24))
            del kv
        p, g = torch.cat(plain, 1), torch.cat(mixed, 1)
        fixed = data.bank[torch.as_tensor(rows, device=dev), 9]
        fixed_gate, _ = model.blend(p[:, 0], fixed, fixed[:, 0, 3] > 0)
        p, g = p.cpu().numpy(), g.cpu().numpy()
        for name, matrix, start in [('text', p, 1), ('numeric', p, 9), ('A', p, 17),
                                    ('B', g, 1), ('AB', g, 17)]:
            result[name][loc, 0] = p[:, 0]
            result[name][loc, 1:] = matrix[:, start:start+8]
        result['fixed_token'][loc] = p[:, 25]
        result['fixed_gate'][loc] = fixed_gate.cpu().numpy()
        result['fixed_token_gate'][loc] = g[:, 25]
        del cache
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError('Nonfinite offline forecasts')
    return result
