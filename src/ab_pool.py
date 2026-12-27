"""Weather queries, single actions and candidate forecasts."""
import numpy as np
import torch

from knowledge import ITEMS, summarize


def _query(weather, power, region):
    if region == 'AU':
        return summarize(weather, power)
    g, direct, temp, rh, wind = weather[:, :5].T
    daylight = g > 15
    peak = int(g.max())
    wet = float(rh[daylight].mean()) if daylight.any() else 0
    flags = dict(day=True, night=True, dim=True, shoulder=True, beam=direct.max() > 150,
                 bright=peak > 630, clear=peak > 550 and wet < 65,
                 variable=abs(np.diff(g)).max() > 160, diffuse=wet > 60 or peak < 500,
                 hot=temp.max() > 30, warm=temp.max() > 20, cool=temp.mean() < 16,
                 cool_bright=temp.mean() < 16 and peak > 630, windy=wind.max() > 5,
                 calm=wind.mean() < 2.5, weak_history=power.max() < .5)
    query = (f'PV output. Irradiance peak {peak} W/m2. Humidity {wet:.0f}%. '
             f'Air {temp.mean():.0f} C, wind {wind.mean():.1f} m/s. ')
    query += ' '.join(k for k in flags if flags[k])
    return query, np.array([flags[item['condition']] for item in ITEMS])


def _indices(data, ii):
    ii = np.asarray(ii)
    if (ii.ndim != 1 or ii.dtype.kind not in 'iu' or not len(ii)
            or np.any((ii < 0) | (ii >= len(data.s)))):
        raise ValueError('Expected a nonempty vector of valid window indices')
    return ii.astype(np.int64, copy=False)


def _ab(model, data, ii, slots, skip=0, cache=None):
    from fusion_model import inputs
    use_text = (slots >= 1) & (slots <= 8)
    ids, mask, power, prof, enable, active = inputs(data, ii, slots, use_text, slots > 0, skip)
    pred = model(ids, mask, power, prefix=cache, profile=prof, token=enable)
    return model.blend(pred, prof, active)[0]


@torch.no_grad()
def online_ab(model, data, ii, slots):
    """One batched forward for previously selected slots, without target access."""
    ii = _indices(data, ii)
    slots = np.asarray(slots)
    if (model.training or slots.shape != ii.shape or slots.dtype.kind not in 'iu'
            or np.any((slots < 0) | (slots > 9))):
        raise ValueError('Use eval mode and one A+B action in [0, 9] per window')
    return _ab(model, data, ii, slots.astype(np.int64, copy=False))


@torch.no_grad()
def offline_ab(model, data, ii, batch=6):
    """Enumerate the 10 paired forecasts for offline labels, replay and evaluation."""
    if model.training or not isinstance(batch, (int, np.integer)) or batch < 1:
        raise ValueError('Use eval mode and a positive batch size')
    ii = _indices(data, ii)
    result = np.empty((len(ii), 10, 24), dtype=np.float32)
    order = data.length[ii].argsort()
    for start in range(0, len(ii), batch):
        loc = order[start:start+batch]
        rows = ii[loc]
        length = int(data.length[rows].min())
        prefix = torch.tensor([data.prefix[i][:length] for i in rows], device=data.power.device)
        cache = model.encode_prefix(prefix)
        # Keep both controls in an identical batch in both candidate pools.
        for slots in (np.array([0, 9]), np.arange(1, 9)):
            k = len(slots)
            kv = [(a.repeat_interleave(k, 0), b.repeat_interleave(k, 0)) for a, b in cache]
            out = _ab(model, data, np.repeat(rows, k), np.tile(slots, len(rows)), length, kv)
            result[loc[:, None], slots] = out.reshape(len(rows), k, 24).float().cpu().numpy()
            del kv
        del cache
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite A+B forecasts')
    return result
