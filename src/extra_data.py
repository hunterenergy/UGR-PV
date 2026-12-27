"""Nested retrieval and source-only history for the additional PV experiments.

All views preserve the original row numbering. Access a fold through .parts.
Slot 0 is knowledge-free, slots 1..K are distinct retrieved entries, and
slot K+1 is the fixed historical reference. No fitting occurs in this module.
"""
from copy import copy
import numpy as np
import torch

from ab_pool import _query
from fusion_history import build_history, route_and_text
from knowledge import ITEMS, retrieve

REGIONS = {'AU': ('Z1', 'Z2', 'Z3'), 'CN': ('station01', 'station04'), 'RO': ('a', 'b')}


def prepare(region, smoke):
    """Prepare the original 8-item forecaster data without changing its protocol."""
    from run_fusion import prepare as base_prepare
    if region not in REGIONS:
        raise ValueError('Unknown region')
    data = base_prepare(region, smoke)
    data.names = list(getattr(data, 'names', REGIONS[region]))
    if tuple(data.names) != REGIONS[region] or data.ids.shape != (len(data.s), 8):
        raise ValueError('Unexpected stations or base candidate count')
    return data


def _attach_bank(view, profiles):
    """Build a new tensor even when the input is a shallow copy of the base."""
    routes = route_and_text(ITEMS)[0][view.ids]
    view.reference = profiles[:, 0].copy()
    view.features = profiles[np.arange(len(view.s))[:, None], routes]
    view.available = (view.reference[..., 3] > 0).all(-1)
    if not view.available[np.concatenate(view.parts[1:])].all():
        raise ValueError('Missing numeric references beyond the A-fit period')
    bank = np.concatenate((np.zeros_like(view.reference[:, None]), view.features,
                           view.reference[:, None]), axis=1)
    view.bank = torch.from_numpy(bank).to(view.power.device)


def expand(data, region):
    """Preserve the first eight and extend the list with eight distinct entries."""
    n = len(data.s)
    if (region not in REGIONS or data.ids.shape != (n, 8)
            or getattr(data, 'held', 0)):
        raise ValueError('Expansion expects the original full eight-item data')
    view = copy(data)
    view.ids, view.cues = data.ids.copy(), data.cues.copy()
    tail = np.empty_like(view.ids)
    tail_cues = np.empty_like(view.cues)
    reordered = different_set = 0
    minimum = len(ITEMS)
    for i, sim in enumerate(view.q @ view.entries.T):
        query, mask = _query(view.w[i], view.x[i], region)
        ids, cues = retrieve(query, mask, sim, 16)
        prefix = view.ids[i]
        if (len(ids) != 16 or len(np.unique(prefix)) != 8 or not mask[prefix].all()):
            raise ValueError(f'Insufficient eligible items or invalid prefix at row {i}')
        minimum = min(minimum, int(mask.sum()))
        reordered += int(not np.array_equal(ids[:8], prefix))
        different_set += int(not np.array_equal(np.sort(ids[:8]), np.sort(prefix)))
        keep = np.flatnonzero(~np.isin(ids, prefix))[:8]
        tail[i], tail_cues[i] = ids[keep], cues[keep]
    view.ids = np.concatenate((view.ids, tail), axis=1)
    view.cues = np.concatenate((view.cues, tail_cues), axis=1)
    if np.any(np.diff(np.sort(view.ids, axis=1), axis=1) == 0):
        raise ValueError('Duplicate candidate in 16-item retrieval')
    _attach_bank(view, build_history(view, region))
    np.testing.assert_array_equal(view.features[:, :8], data.features)
    np.testing.assert_array_equal(view.reference, data.reference)
    view.retrieval_audit = dict(rows=n, min_eligible=minimum, reranked_vs_prefix=reordered,
                                different_prefix_set=different_set)
    return view


def _source_profiles(view, region, fit, evaluate, k=12):
    """Same distances as fusion_history, now over all source station-days.

    For a held-out plant the source A-fit dates may be shared across plants.
    Each source plant/date pair is one observation. The target contributes
    only its issue-time weather and preceding 168 hours of power to matching.
    """
    dates = np.asarray(view.d, dtype='datetime64[D]').astype('int64')
    if len(fit) < k or dates[fit].max() >= dates[evaluate].min()-7:
        raise ValueError('Insufficient or noncausal source library')
    if len(set(zip(view.s[fit], dates[fit]))) != len(fit):
        raise ValueError('Duplicate source plant/day')
    w = view.w
    if region == 'AU':
        g, sky, temp, rh = w[:, :, 8], w[:, :, 4], w[:, :, 7] - 273.15, w[:, :, 3]
        wind, sky_scale = np.hypot(w[:, :, 5], w[:, :, 6]), .25
    else:
        g, sky, temp, rh, wind = w[:, :, :5].transpose(2, 0, 1)
        sky_scale = 180.
    recent = view.x.reshape(-1, 7, 24).mean(1)
    ramp = np.gradient(g, axis=1)
    fields = [(sky, sky_scale), (temp, 8.), (rh, 20.), (wind, 3.),
              (ramp, 115.), (recent, .16)]
    out = np.zeros((len(evaluate), 8, 24, 6), dtype=np.float32)
    out[..., 4] = recent[evaluate, None, :]
    out[..., 5] = g[evaluate, None, :] / 1000.
    src_y = view.y[fit]
    hour = np.arange(24)
    for j, i in enumerate(evaluate):
        season = np.sin(np.pi * (dates[fit] - dates[i]) / 365.25)[:, None] ** 2
        base = np.square((g[fit] - g[i]) / 100.) + .6 * season
        costs = [base] + [base + np.square((field[fit]-field[i])/scale)
                          for field, scale in fields] + [base + 2.*season]
        for r, cost in enumerate(costs):
            nearest = np.argpartition(cost, k - 1, axis=0)[:k]
            y = src_y[nearest, hour]
            out[j, r, :, 0] = y.mean(0)
            out[j, r, :, 1] = y.std(0, ddof=1)
            out[j, r, :, 2] = cost[nearest, hour].mean(0)
            out[j, r, :, 3] = k
    if not np.isfinite(out).all():
        raise ValueError('Invalid held-site profiles')
    return out


def held_view(data, region, held):
    """Rebuild an 8-item fold without target labels or target-plant analogs.

    The only target outcomes returned in .y are the D rows for evaluation.
    The tensor used to train the forecaster contains only source A/Av labels.
    """
    if (region not in REGIONS or data.ids.shape != (len(data.s), 8)
            or held not in np.unique(data.s) or getattr(data, 'held', 0)):
        raise ValueError('Expected original eight-item data and a 1-based site ID')
    view = copy(data)
    view.held = int(held)
    view.parts = [np.flatnonzero((data.p == phase) &
                                 ((data.s == held) if phase == 5 else (data.s != held)))
                  for phase in range(6)]
    if not all(map(len, view.parts)):
        raise ValueError('Missing fold partition')
    for a, b in zip(view.parts, view.parts[1:]):
        if data.d[a].max() >= data.d[b].min():
            raise ValueError('Overlapping time splits')
    source = np.concatenate(view.parts[:5])
    fit, valid, test = view.parts[0], view.parts[1], view.parts[5]
    if np.any(view.s[source] == held) or np.any(view.s[test] != held):
        raise ValueError('Target station leakage')
    # Rebuild profiles before exposing validation, calibration or test outcomes.
    view.y = np.full_like(data.y, np.nan)
    view.y[fit] = data.y[fit]
    profiles = build_history(view, region)
    profiles[test] = _source_profiles(view, region, fit, test)
    _attach_bank(view, profiles)
    np.testing.assert_array_equal(view.reference[source], data.reference[source])
    np.testing.assert_array_equal(view.features[source], data.features[source])
    view.y[valid] = data.y[valid]
    view.targets = torch.from_numpy(view.y.copy()).to(data.power.device)
    view.y[source] = data.y[source]
    view.y[test] = data.y[test]
    view.history_audit = dict(held=int(held), source_sites=np.unique(view.s[fit]).tolist(),
                              source_fit_rows=len(fit), target_test_rows=len(test),
                              source_only=True, neighbors=12)
    return view
