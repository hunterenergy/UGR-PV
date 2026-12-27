"""Hourly paired risk, using the B+Bv labels only. NumPy, no model calls."""
import numpy as np


def _ridge(a, b, penalty):
    m = a.reshape(-1, a.shape[-1])
    return np.linalg.solve(m.T @ m + penalty * np.eye(m.shape[1]), m.T @ b.ravel())


def _features(x, pool, rows, sites):
    """Issue-local design. The reference and candidate profiles use A-fit only."""
    ref = x['reference'][rows].astype(float)
    mu, sd, _, _, recent, ghi = ref.transpose(2, 0, 1)
    hist = x['power'][rows].astype(float).reshape(-1, 7, 24)
    w = x['weather'][rows].astype(float)
    spec = x[pool + '_profiles'][rows].astype(float)
    d = spec[..., 0] - mu[:, None]
    ds = spec[..., 1] - sd[:, None]
    shift = np.stack([d, ds, d*mu[:, None], d*sd[:, None], d*d], -1)

    # Scale contrasts to express ridge priors in power units. Daylight suppresses
    # irrelevant night weather. All temporal operations are within a single issue.
    light = np.clip(ghi / .08, 0., 1.)
    au = w.shape[-1] == 12
    sky = (.5 - w[..., 4])*light if au else w[..., 1]/1000 - ghi
    temp = w[..., 7]-273.15 if au else w[..., 2]
    bias = [1.25*ghi-mu, sky, d.mean(1), .4*sd, .2*mu, .1*light,
            .25*(recent-mu), .25*(hist.max(1)-mu), .1*(hist[:, -1]-recent),
            .3*np.gradient(ghi, axis=1), .25*np.gradient(mu, axis=1),
            .15*light*(w[..., 3]-60)/40, .08*light*(temp-15)/15,
            .15*light*np.log1p(ref[..., 2])]
    if au:
        # GEFCom fields include cloud ice and water, wind, radiation and rain.
        bias += [light*np.log1p(20*w[..., 1])*.12, light*np.log1p(5*w[..., 0])*.08,
                 light*w[..., 6]*.04, light*w[..., 5]*.02, .3*(w[..., 10]/1000-ghi),
                 light*np.sqrt(w[..., 11])*.15]
    bias.extend(.2*mu*(x['site'][rows, None] == site) for site in sites)
    return np.stack(bias, -1), shift


def score_hour(x, fitted, rows=slice(None)):
    """[issues, candidates] approximate MSE savings. Accepts a single-issue input bundle."""
    if (not np.isin(x['part'][rows], [4, 5]).all()
            or np.any(x['day'][rows] <= fitted['last_day'])):
        raise ValueError('Score only post-fit C/D issues')
    bias, shift = _features(x, fitted['pool'], rows, fitted['sites'])
    residual = np.clip(bias @ fitted['beta'], -.25, .25)
    change = shift @ fitted['alpha'] + fitted['offset']
    # (y-f)^2 - (y-f-change)^2 = 2*(y-f)*change - change^2
    gain = (change*(2*residual[:, None]-change)).mean(-1) - fitted['variance']
    if not np.isfinite(gain).all():
        raise FloatingPointError('Nonfinite utility')
    return gain
