"""Paired ranking and five fixed-fallback scores for the extra experiments.

Only B and Bv counterfactuals are accepted. Inputs are ordered B, Bv, C, D.
The frozen control, candidates 1..K and fixed fusion occupy slots 0, 1..K, K+1.
"""
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor

from ab_policy import _compact, _rank, _scores
from risk_hour import _features, _ridge, score_hour
from risk_prior import risk_prior

VOTERS = ('hour', 'daybias', 'ridge', 'tree', 'prior')
POOL = 'standard'


def _rm(x):
    return np.sqrt(np.mean(x*x, axis=-1))


def _reg(train, target, test, penalty, out, key):
    mean = train.mean(0)
    sd = train.std(0).clip(min=1e-5)
    a = ((train-mean)/sd).clip(-4, 4)
    b = ((test-mean)/sd).clip(-4, 4)
    intercept = target.mean(0)
    beta = np.linalg.solve(a.T@a + np.eye(a.shape[1])*penalty*len(a),
                           a.T@(target-intercept))
    for suffix, value in zip(('mean', 'sd', 'intercept', 'beta'),
                             (mean, sd, intercept, beta)):
        out[key+'_'+suffix] = value
    return intercept + b@beta


def _without_state(x, n, out):
    """Keep issued IDs, semantic categories and retrieval cues unchanged.

    The five heads and the pairwise net retain their architectures. Their
    numerical inputs become B+Bv constants or static prototypes by route.
    The prediction model and its numeric inputs are deliberately untouched.
    """
    result = {name: x[name] for name in ('part', 'standard_ids', 'standard_routes',
                                         'standard_cues')}
    for key in ('power', 'weather', 'reference', 'state'):
        value = x[key][:n].mean(0, dtype=float).astype(x[key].dtype)
        result[key] = np.broadcast_to(value, x[key].shape)
        out['constant_'+key] = value
    result['site'] = np.zeros_like(x['site'])
    # Only chronology checks use this artificial index. The lag lookup is off.
    result['day'] = np.arange(len(x['day']), dtype=np.int64)
    routes = x['standard_routes']
    historical = x['standard_profiles'][:n]
    profiles = np.repeat(out['constant_reference'][None], 8, axis=0)
    for route in range(8):
        selected = historical[routes[:n] == route]
        if len(selected):
            profiles[route, :, :4] = selected[..., :4].mean(0, dtype=float)
    out['constant_routes'] = profiles
    result['standard_profiles'] = profiles[routes]
    return result


def _physical(x, y, out, no_state):
    """Fit site-specific conversions and residuals on B+Bv only.

    For an unseen site, pool the sources in both equations. In particular,
    the target site never updates a coefficient or uses its other test dates.
    """
    h = x['standard_profiles'].astype(float)
    ref = x['reference'].astype(float)
    routes = x['standard_routes']
    g, mu, sd = ref[:, :, 5].clip(min=0), ref[:, :, 0], ref[:, :, 1]
    am, ax = h[..., 0], h[..., 1]
    mid = np.median(am, axis=1)
    n, nb, site, day = len(g), len(y), x['site'], x['day']
    past = x['power'].reshape(n, 7, 24).astype(float)
    med, peak, recent = np.median(past, 1), past.max(1), past.mean(1)
    w = x['weather'].astype(float)
    rh = w[:, :, 3]
    if w.shape[-1] == 12:
        t, sky, wind = w[:, :, 7]-273.15, w[:, :, 4], np.hypot(w[:, :, 5], w[:, :, 6])
    else:
        t, sky, wind = w[:, :, 2], w[:, :, 1]/np.maximum(g*1000, 100), w[:, :, 4]

    sources = np.unique(site[:nb])
    groups = [(str(s), site[:nb] == s, site == s) for s in sources]
    new = ~np.isin(site, sources)
    if new.any():
        groups.append(('pooled', np.ones(nb, bool), new))
    baseline = np.empty_like(g)
    for name, fit, ix in groups:
        e, v = g[:nb][fit], y[fit]
        gain = np.sum(e*v)/max(np.sum(e**2), .01)
        coef = ((e*v).sum(0)+gain*1.5)/((e*e).sum(0)+1.5)
        baseline[ix] = coef
        out['site_'+name+'_ghi'] = coef
    ratio = baseline.copy()
    if not no_state:
        key = {(s, d): i for i, (s, d) in enumerate(zip(site, day)) if not new[i]}
        for i, (s, d) in enumerate(zip(site, day)):
            if new[i]:
                continue
            pairs = [(k, key[s, d-7+k]) for k in range(7) if (s, d-7+k) in key]
            if len(pairs) >= 2:
                pos, idx = map(list, zip(*pairs))
                eg, pv = g[idx], past[i, pos]
                r = (eg*pv).sum()/(np.square(eg).sum()+1e-6)
                b = .55*baseline[i]+.45*r
                ratio[i] = ((eg*pv).sum(0)+.5*b)/(np.square(eg).sum(0)+.5)
    slope = g*ratio
    hour = np.broadcast_to(np.arange(24), g.shape)
    sin, cos = np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)
    maxg = np.broadcast_to(g.max(1, keepdims=True), g.shape)
    scale = np.maximum(_rm(mu), .085)
    f = np.stack([g, g**2, g*sky, g*t, g*rh, g*wind, g*maxg, g*peak, g*recent, g*sin,
                  g*cos, mu, slope, mid, g*sd, g*sd**2, g*mu, mu-slope, med*g,
                  g*np.log1p(ref[:, :, 2]), np.gradient(g, axis=1), np.gradient(mu, axis=1),
                  np.gradient(peak, axis=1), np.gradient(np.gradient(g, axis=1), axis=1)], -1)
    offset = .40*mu+.35*slope+.25*mid
    proxy = np.empty_like(g)
    for name, fit, ix in groups:
        train = f[:nb][fit].reshape(-1, f.shape[-1])
        target = (y-offset[:nb])[fit].reshape(-1)
        adjust = _reg(train, target.clip(-.32, .32), f[ix].reshape(-1, f.shape[-1]),
                      .10, out, 'site_'+name+'_proxy')
        proxy[ix] = offset[ix]+adjust.reshape(-1, 24)
    delta, spread = am-mu[:, None], np.maximum(am.std(1), .012)
    level, irr = scale[:, None, None], g[:, None]

    def relative(estimate):
        return ((mu[:, None]-estimate[:, None])**2 - (am-estimate[:, None])**2).mean(-1)

    fields = [relative(v) for v in (recent, peak, slope, proxy, mid, baseline*g)]
    fields += [np.mean(sd[:, None]**2-ax**2, -1)/12, _rm(delta)**2,
               (delta*irr).mean(-1), (delta*np.gradient(irr, axis=2)).mean(-1),
               (delta*(am-mid[:, None])).mean(-1), (delta*sd[:, None]).mean(-1),
               _rm(np.gradient(delta, axis=2))**2, (delta*level).mean(-1),
               (np.maximum(mu[:, None]-peak[:, None], 0)**2 -
                np.maximum(am-peak[:, None], 0)**2).mean(-1)]
    fixed = np.stack([scale, np.maximum(_rm(g), .075), t.mean(1), rh.mean(1),
                      sky.mean(1), wind.mean(1), _rm(mu-slope)/scale, _rm(mu-peak)/scale,
                      _rm(spread)/scale, _rm(sd)/scale], -1)
    condition = np.broadcast_to(fixed[:, None], (*routes.shape, fixed.shape[1]))
    features = np.concatenate([np.stack(fields, -1)/np.square(level), np.eye(8)[routes],
                               condition, x['standard_cues']], -1)
    return features, scale, fields[3][nb:] / (scale[nb:, None]**2)


def _daily(features, scale, predicted, y, out):
    n, k = len(y), predicted.shape[1]-2
    errors = predicted.astype(float)-y[:, None]
    mse, mae = (errors**2).mean(-1), np.abs(errors).mean(-1)
    d2 = mse[:, -1:]-mse[:, 1:-1]
    d1 = mae[:, -1:]-mae[:, 1:-1]
    gain = d2/scale[:n, None]**2 + .55*d1/scale[:n, None]
    vmax = max(np.percentile(abs(gain), 95), 1e-4)
    target = gain.clip(-vmax, vmax).ravel()
    train = features[:n].reshape(-1, features.shape[-1])
    test = features[n:].reshape(-1, features.shape[-1])
    reg = _reg(train, target, test, .9, out, 'daily').reshape(-1, k)
    forest = ExtraTreesRegressor(n_estimators=52, min_samples_leaf=max(12, n//7),
                                 max_features=.45, max_depth=7, random_state=726, n_jobs=1)
    tree = forest.fit(train, target).predict(test).reshape(-1, k)
    nodes = [t.tree_ for t in forest.estimators_]
    out['tree_offset'] = np.cumsum([0]+[t.node_count for t in nodes])
    for field in ('children_left', 'children_right', 'feature', 'threshold', 'value'):
        out['tree_'+field] = np.concatenate([getattr(t, field).ravel() for t in nodes])
    return reg, tree


def _hourly(x, pred, y, out):
    n = len(y)
    sites = np.unique(x['site'][:n])
    bias, shift = _features(x, POOL, slice(n), sites)
    fixed = pred[:, -1].astype(float)
    delta = pred[:, 1:-1] - fixed[:, None]
    beta = _ridge(bias, y-fixed, .006*n)
    alpha = _ridge(shift, delta, .0001*n)
    noise = delta - shift @ alpha
    fitted = dict(sites=sites, beta=beta, alpha=alpha, offset=noise.mean((0, 1)),
                  variance=noise.var((0, 1)).mean(), last_day=x['day'][:n].max())
    out.update({'hour_'+k: v for k, v in fitted.items()})
    return score_hour(x, dict(pool=POOL, **fitted), slice(n, None))


def _prior(x, n, top):
    # risk_prior accepts a selected position up to 8, but computes consensus
    # over the whole bank. For K=16 move the selected item to position 1
    # without dropping any profiles. Identical route IDs have identical data.
    if top.max() <= 8:
        return risk_prior(x, POOL, top)
    fields = {k: x[k][n:] for k in ('part', 'reference', 'power')}
    rows = np.arange(len(top))
    order = np.broadcast_to(np.arange(x['standard_ids'].shape[1]), (len(top), x['standard_ids'].shape[1])).copy()
    order[rows, top-1] = 0
    order[:, 0] = top-1
    for name in ('standard_profiles', 'standard_routes'):
        fields[name] = x[name][n:][rows[:, None], order]
    return risk_prior(fields, POOL, np.ones_like(top))


def fit_scores(x, pred_b, y_b, seed, no_state=False, smoke=False):
    """Fit only on B+Bv, then score C and D without their forecasts or labels."""
    part = x['part']
    n = int((part < 4).sum())
    k = x['standard_ids'].shape[1]
    if (k not in (4, 8, 16) or pred_b.shape != (n, k+2, 24) or y_b.shape != (n, 24)
            or set(part) != {2, 3, 4, 5} or np.any(np.diff(part.astype(int)) < 0)
            or any(x['day'][part == i].max() >= x['day'][part == i+1].min() for i in range(2, 5))):
        raise ValueError('Require ordered B, Bv, C, D and only B+Bv paired forecasts and labels')
    if not np.isfinite(pred_b).all() or not np.isfinite(y_b).all():
        raise ValueError('Invalid fitting data')
    for name in ('standard_profiles', 'standard_routes', 'standard_ids', 'standard_cues'):
        if x[name].shape[:2] != (len(part), k):
            raise ValueError('Mismatched candidate field: '+name)
    if np.any(np.diff(np.sort(x['standard_ids'], axis=1), axis=1) == 0):
        raise ValueError('Duplicate candidate ids in a retrieval pool')
    weights = {}
    if no_state:
        x = _without_state(x, n, weights)
    f = {key: x[key] for key in ('state', 'reference', 'weather')}
    f.update({key: x['standard_'+key] for key in ('profiles', 'routes', 'cues')})
    features = _compact(f)
    cost = np.square(pred_b.astype(float)-y_b[:, None]).mean(2)
    rank = _rank(features[:n], cost[:, 1:-1], seed, 'pair', smoke)
    top = _scores(features[n:], rank).mean(0).argmax(1)+1
    design, scale, physical = _physical(x, y_b, weights, no_state)
    hour = _hourly(x, pred_b, y_b, weights)/(scale[n:, None]**2)
    reg, tree = _daily(design, scale, pred_b, y_b, weights)
    take = np.arange(len(top)), top-1
    scores = np.column_stack([hour[take], physical[take], reg[take], tree[take],
                              _prior(x, n, top)/scale[n:]])
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite gate scores')
    frozen = {key: torch.as_tensor(np.asarray(v).copy()) for key, v in weights.items()}
    frozen.update(pair=rank, voters=VOTERS, seed=int(seed), no_state=bool(no_state), k=int(k))
    return top, scores, frozen
