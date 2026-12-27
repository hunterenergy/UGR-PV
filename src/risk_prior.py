"""Issue-time physical plausibility of one selected PV profile versus route 0."""

import numpy as np


def risk_prior(x, pool, top):
    """Return fixed minus specialist proxy risk for C+D in input row order.

    Positive favors the specialist. All reductions are local to an issue,
    over available routes, the issued 24 h forecast or the preceding 168 h.
    """
    rows = np.flatnonzero(np.isin(x['part'], (4, 5)))
    top = np.asarray(top)
    if (pool not in ('standard', 'diverse') or top.shape != rows.shape
            or top.dtype.kind not in 'iu' or np.any((top < 1) | (top > 8))):
        raise ValueError('Expected standard/diverse pool and one slot 1..8 per C+D row')
    ref = x['reference'][rows].astype(float)
    bank = x[pool + '_profiles'][rows]
    spec = bank[np.arange(len(rows)), top.astype(np.intp) - 1].astype(float)
    past = x['power'][rows].reshape(len(rows), 7, 24)

    # Repeated retrievals for one route carry the same numeric evidence.
    # Include route 0 exactly once, even if absent from the shortlist.
    routes = np.column_stack((np.zeros(len(rows), int), x[pool + '_routes'][rows]))
    means = np.concatenate((ref[:, None, :, 0], bank[..., 0]), axis=1)
    duplicate = np.tril(routes[:, :, None] == routes[:, None, :], -1).any(axis=2)
    consensus = np.nanmedian(np.where(duplicate[..., None], np.nan, means), axis=1)

    # Locally proportional power response to GHI. A three-hour window
    # allows the conversion factor to vary with solar angle across the day.
    def local(a):
        padded = np.pad(a, ((0, 0), (1, 1)))
        return padded[:, :-2] + a + padded[:, 2:]

    g = np.maximum(ref[..., 5], 0.)
    expected = g * local(g * consensus) / np.maximum(local(g * g), 1e-12)
    ceiling = past.max(axis=1)
    valid = (ref[..., 3] > 0) & (spec[..., 3] > 0)

    def risk(profile):
        mu, sd, _, count = np.moveaxis(profile[..., :4], -1, 0)
        # The recent same-hour maximum is a soft constraint. Uncertainty
        # refers to the estimated historical mean, not individual days.
        cost = ((mu - expected)**2 + np.maximum(mu - ceiling, 0.)**2
                + sd**2 / np.maximum(count, 1.))
        return np.sqrt(np.where(valid, cost, 0.).mean(axis=1))

    return risk(ref) - risk(spec)
