"""C-only vote selection and station-balanced D metrics for UGR-PV."""
import numpy as np

def _groups(sites, n):
    sites = np.asarray(sites)
    if sites.shape != (n,) or not n or (sites.dtype.kind == 'f' and not np.isfinite(sites).all()):
        raise ValueError('Expected one valid station ID per window')
    return {str(s): np.flatnonzero(sites == s) for s in np.unique(sites)}


def _errors(mse, mae, groups):
    per_site = {s: [float(np.sqrt(mse[ix].mean())), float(mae[ix].mean())]
                for s, ix in groups.items()}
    return np.mean(list(per_site.values()), axis=0), per_site


def macro(y, sites, forecast):
    """Equally weighted mean of station RMSE and MAE for one forecast per day."""
    y = np.asarray(y, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if y.ndim != 2 or y.shape[1] != 24 or y.shape != forecast.shape:
        raise ValueError('Expected aligned [windows, 24] forecasts and observations')
    err = forecast - y
    if not np.isfinite(err).all():
        raise ValueError('Nonfinite errors')
    return _errors((err**2).mean(1), np.abs(err).mean(1), _groups(sites, len(y)))[0]


QUANTILES = (10, 20, 30)


def pool(x, pred, k):
    if pred.shape != (len(x['site']), x['standard_ids'].shape[1]+2, 24) or k > pred.shape[1]-2:
        raise ValueError('Candidate/forecast mismatch')
    z = {key:(v[:, :k] if key.startswith('standard_') else v) for key, v in x.items()}
    return z, np.concatenate((pred[:, :k+1], pred[:, -1:]), 1)


def action(top, values, tau, k):
    if values.shape != (len(top), 5) or np.any((top < 1) | (top > k)):
        raise ValueError('Invalid vote inputs')
    return np.where((values < tau).sum(1) >= 4, k+1, top)


def calibrate(sites, trials, k):
    """trials is a dictionary of (C forecasts, C labels, C top, C scores)."""
    table, thresholds = {}, {}
    for q in QUANTILES:
        detail, cuts = [], {}
        for seed, (p, y, top, values) in trials.items():
            if p.shape != (len(sites), k+2, 24) or len(top) != len(sites):
                raise ValueError('Only calibration rows expected')
            tau = np.minimum(0., np.percentile(values, q, axis=0))
            take = action(top, values, tau, k)
            rows = np.arange(len(y))
            detail.append([(take == k+1).mean(), *macro(y, sites, p[rows,take]),
                           *macro(y, sites, p[rows,top])])
            cuts[str(seed)] = tau.tolist()
        m = np.mean(detail, 0)
        gain = 1.-m[1:3]/m[3:5].clip(min=1e-12)
        table[str(q)] = dict(fallback=float(m[0]), gain=gain.tolist(), objective=float(gain.mean()))
        thresholds[str(q)] = cuts
    pick = max(table, key=lambda q:table[q]['objective'])
    return dict(k=k, quantile=int(pick), calibration=table, tau=thresholds[pick])


def decide(x, p, y, top, values, tau, k, controls):
    """Reconstruct C+D actions and per-window predictions. Evaluate only on D."""
    cd = x['part'] >= 4
    rows = x['part'] == 5
    d = x['part'][cd] == 5
    sites = x['site'][rows]
    a = action(top, values, tau, k)
    picks = dict(selected=a, forced=top, plain=np.zeros_like(top),
                 fixed=np.full_like(top, k+1),
                 semantic=x['standard_cues'][cd,:,2].argmax(1)+1)
    archive = dict(action=a.astype('i1'), forecast=p[cd, a],
                   entry=np.where(a<=k, x['standard_ids'][cd, np.minimum(a,k)-1], -1))
    test, obs = p[rows].astype(float), y[rows].astype(float)
    err = test-obs[:, None]
    sq, ab = (err**2).mean(2), np.abs(err).mean(2)
    if not np.isfinite(sq).all():
        raise ValueError('Nonfinite errors')
    groups = {str(s):sites==s for s in np.unique(sites)}
    def score(mse, mae, used=None, harmful=None, harmful_fixed=None):
        per_site = {}
        for key, m in groups.items():
            per_site[key] = [float(np.sqrt(mse[m].mean())), float(mae[m].mean())]
        out = dict(errors=np.mean(list(per_site.values()),0).tolist(), sites=per_site)
        if used is not None:
            out.update(adopt=float(used.mean()), adopted=int(used.sum()), windows=len(used),
                       harmful=float(harmful.sum()/used.sum()) if used.any() else None,
                       harmful_fixed=float(harmful_fixed.sum()/used.sum()) if used.any() else None)
        return out
    result = {}
    ii = np.arange(len(obs))
    for name, take in picks.items():
        use = take[d]
        on = (use >= 1) & (use <= k)
        m = sq[ii,use]
        result[name] = score(m, ab[ii,use], on, on & (m > sq[:,0]), on & (m > sq[:,-1]))
    # Uniform choice over the K actual items. Integrate daily losses before RMSE.
    m = sq[:,1:-1]
    result['random'] = score(m.mean(1), ab[:,1:-1].mean(1), np.ones(len(obs), bool),
                             (m>sq[:,:1]).mean(1), (m>sq[:, -1:]).mean(1))
    for name, forecast in dict(raw=x['reference'][rows,:,0], persistence=x['power'][rows,-24:],
                               **controls).items():
        if forecast.shape != obs.shape or not np.isfinite(forecast).all():
            raise ValueError('Invalid control: '+name)
        e = forecast.astype(float)-obs
        result[name] = score((e**2).mean(1), np.abs(e).mean(1))
    return archive, result


def stats(values):
    a = np.asarray([v for v in values if v is not None],float)
    return dict(mean=a.mean(0).tolist() if len(a) else None,
                sd=a.std(0,ddof=1).tolist() if len(a)>1 else None, n=len(a))


def summarize(trials):
    out = {}
    for name in next(iter(trials.values())):
        group = [v[name] for v in trials.values()]
        info = stats([v['errors'] for v in group])
        info['sites'] = {s:stats([v['sites'][s] for v in group]) for s in group[0]['sites']}
        for rate in ('adopt','harmful','harmful_fixed'):
            if rate in group[0]:
                info[rate] = stats([v[rate] for v in group])
        out[name] = info
    for name, values in out.items():
        values['selected_gain_over_this'] = (
            1.-np.array(out['selected']['mean'])/np.maximum(values['mean'],1e-12)).tolist()
    return dict(summary=out, trials=trials)


def region_summary(stations, groups):
    """Average entire held sites once per seed before computing seed variability."""
    folds = [groups['held_'+str(j+1)]['loso']['trials'] for j in range(len(stations))]
    combined = {}
    for seed in folds[0]:
        combined[seed] = {}
        for name in folds[0][seed]:
            by_station = {s:f[seed][name]['errors'] for s,f in zip(stations,folds)}
            combined[seed][name] = dict(sites=by_station,
                errors=np.mean(list(by_station.values()),0).tolist())
    report = dict(loso=summarize(combined)['summary'],
                  target_sites={s:groups['held_'+str(j+1)]['loso']['summary']
                                for j,s in enumerate(stations)})
    reference = groups['sensitivity']['k8']['summary']['selected']['mean']
    for key, names in [('ablation', ('k8','no_moe','no_ia3','no_state')),
                       ('sensitivity', ('k4','k8','k16'))]:
        report[key] = {}
        for name in names:
            g = name if name in ('no_moe','no_ia3') else 'sensitivity'
            case = groups[g][name]
            row = case['summary']['selected']
            change = np.asarray(row['mean'])/np.maximum(reference,1e-12)-1
            report[key][name] = dict(**row, change_vs_k8=change.tolist(), q=case['quantile'])
    return report
