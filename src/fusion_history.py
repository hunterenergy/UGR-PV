"""Causal, same-site hourly PV profiles shared by token and gated fusion."""
import numpy as np


_ROUTE = {
    'day': 0, 'diffuse': 3, 'beam': 1, 'variable': 5, 'bright': 0,
    'dim': 3, 'weak_history': 6, 'night': 7, 'clear': 1, 'cool_bright': 2,
    'shoulder': 7, 'hot': 2, 'warm': 2, 'cool': 2, 'windy': 4, 'calm': 4,
}
_RULES = (
    'During daylight, compare power at similar irradiance. Check for flattening near inverter capacity.',
    'Separate direct light from global light. Oblique beam losses can differ across morning and afternoon.',
    'At equal irradiance, hotter cells can reduce voltage and power. Air temperature is only a proxy.',
    'High humidity can accompany cloud or haze. Retain diffuse production when direct light is weak.',
    'At equal irradiance, wind can cool modules. Do not add a cooling gain during darkness.',
    'A cloud passage can shift the ramp. Treat steep hourly changes as timing-sensitive.',
    'Check recent production at the same hour. A weak week can reflect either cloud cover or derating.',
    'At the edge of daylight, local shading and seasonal geometry can change the production window.',
)


def route_and_text(items):
    """Return profile IDs and supplementary rules in knowledge-library order."""
    route = np.asarray([_ROUTE[item['condition']] for item in items], dtype=np.int64)
    return route, [_RULES[j] for j in route]


def build_history(data, region, k=12):
    """Return float32 [window, route, hour, feature] using A-fit references only.

    Features are mean power, sample SD, mean matching cost, count, prior-week
    same-hour mean, and GHI / 1000. A count of zero disables numeric knowledge.
    Each hour independently uses its k nearest eligible days. The matching
    cost is the sum of the scaled squared differences used for ranking.
    """
    if not isinstance(k, (int, np.integer)) or not 2 <= k <= 12:
        raise ValueError('k must be an integer from 2 to 12')
    parts = data.parts if hasattr(data, 'parts') else data.splits(0)
    fit = np.asarray(parts[0], dtype=np.int64)
    sites = np.asarray(data.s)
    days = np.asarray(data.d, dtype='datetime64[D]')
    n = len(days)
    if days.shape != (n,) or sites.shape != (n,) or np.isnat(days).any():
        raise ValueError('Expected one site and one valid date per window')
    days = days.astype(np.int64)
    if fit.ndim != 1 or np.any((fit < 0) | (fit >= n)) or len(np.unique(fit)) != len(fit):
        raise ValueError('Invalid or duplicate A-fit indices')
    if hasattr(data, 'p') and np.any(np.asarray(data.p)[fit] != 0):
        raise ValueError('References must belong to the A-fit split')
    x, w, y = data.x, data.w, data.y
    if x.shape != (n, 168) or y.shape != (n, 24) or w.shape[:2] != (n, 24):
        raise ValueError('Expected 168 past hours and 24 forecast hours')
    if region == 'AU' and w.shape[-1] == 12:
        # experiment.windows() already converts accumulated radiation to W/m².
        # No direct-beam field here. Cloud fraction distinguishes clear skies.
        g, temp, rh = w[:, :, 8], w[:, :, 7] - 273.15, w[:, :, 3]
        wind = np.hypot(w[:, :, 5], w[:, :, 6])
        sky, sky_scale = w[:, :, 4], 0.25
    elif region in ('CN', 'RO') and w.shape[-1] >= 5:
        g, sky, temp, rh, wind = w[:, :, :5].transpose(2, 0, 1)
        sky_scale = 180.0
    else:
        raise ValueError('Expected AU, CN or RO with its corresponding NWP fields')

    recent = x.reshape(n, 7, 24).mean(axis=1)
    ramp = np.gradient(g, axis=1)
    out = np.zeros((n, 8, 24, 6), dtype=np.float32)
    out[:, :, :, 4] = recent[:, None, :]
    out[:, :, :, 5] = g[:, None, :] / 1000.0
    hour = np.arange(24)
    for site in np.unique(sites):
        pool = fit[sites[fit] == site]
        if len(np.unique(days[pool])) != len(pool):
            raise ValueError('A-fit has duplicate dates for one site')
        for i in np.flatnonzero(sites == site):
            # Exclude the entire 168-hour input horizon, today and all future days.
            ref = pool[days[pool] < days[i] - 7]
            if len(ref) < k:
                continue
            season = np.sin(np.pi * (days[ref] - days[i]) / 365.25)[:, None] ** 2
            base = np.square((g[ref] - g[i]) / 100.0) + 0.6 * season
            costs = [base]
            for field, scale in ((sky, sky_scale), (temp, 8.), (rh, 20.),
                                 (wind, 3.), (ramp, 115.), (recent, .16)):
                costs.append(base + np.square((field[ref] - field[i]) / scale))
            costs.append(base + 2.0 * season)
            for j, cost in enumerate(costs):
                nearest = np.argpartition(cost, k - 1, axis=0)[:k]
                matched = y[ref[nearest], hour]
                out[i, j, :, 0] = matched.mean(axis=0)
                out[i, j, :, 1] = matched.std(axis=0, ddof=1)
                out[i, j, :, 2] = cost[nearest, hour].mean(axis=0)
                out[i, j, :, 3] = k
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite features in matched historical profiles')
    return out
