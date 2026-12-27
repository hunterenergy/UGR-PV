"""Condition-specific error checks and Supplementary Table S5.

Run with Python, numpy and pandas:
    python src/conditions.py --root PATH_TO_PROJECT --out PATH_TO_OUTPUT
The root contains data/ and extra_results/. No network or model evaluation.
All statistics refer to K=8 on the ordinary (training-site) D windows.
The input files, date order and stored Table 2 metrics are checked before export.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

REGIONS = {"AU": "Australia", "CN": "China", "RO": "Romania"}
A_END = {"AU": "2013-03-01", "CN": "2018-12-01", "RO": "2025-10-01"}
METHODS = ("plain", "fixed", "selected")
NAMES = {"plain": "0", "fixed": "F", "selected": "UGR-PV"}


def read(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def check(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected file contents: {path}")


def raw_windows(root, region, station, sid):
    """Reproduce only the original windows, target power and forecast irradiance."""
    if region == "AU":
        f = pd.read_csv(root / "data/solar.csv.gz", parse_dates=["timestamp"])
        f = f.loc[f.site == sid].set_index("timestamp")
        # Hour ending to hour beginning. The first radiation value starts at zero.
        f.index -= pd.Timedelta(hours=1)
        assert f.index[0].hour == 0
        g = np.diff(f.VAR169.to_numpy().reshape(-1, 24), axis=1, prepend=0.)
        g = np.maximum(0., g / 3600.).ravel()
        y = f.power.to_numpy()
        wx = np.column_stack([g, f.filter(regex="^VAR").to_numpy()])
    else:
        path = root / "data/pv_real"
        f = pd.read_csv(path / (station + ".csv"), header=int(region == "CN"))
        f.index = pd.to_datetime(f.iloc[:, 0])
        if region == "CN":
            assert (np.diff(f.index) == np.timedelta64(15, "m")).all()
            f = f.iloc[:, [1, 2, 3, 4, 5, -1]].resample("1h").mean()
            wx = f.iloc[:, :5].to_numpy()
            y = f.power.to_numpy() / 20.
        else:
            z = pd.read_csv(path / "met.csv", parse_dates=[0]).set_index("valid_time_utc")
            z.index -= pd.Timedelta(hours=1)
            wx = z.reindex(f.index)[["ghi_wm2", "dni_wm2", "temp_c", "humidity_pct",
                                    "wind_speed_kmh", "cloud_cover_pct", "dhi_wm2"]].to_numpy()
            y = f.active_power_kw.to_numpy() / 50.
    assert (np.diff(f.index) == np.timedelta64(1, "h")).all()
    rows = []
    for i in np.flatnonzero(f.index.hour == 0):
        if i < 168 or i + 24 > len(y):
            continue
        if np.isfinite(y[i-168:i+24]).all() and np.isfinite(wx[i:i+24]).all():
            rows.append((f.index[i], wx[i:i+24, 0], y[i:i+24]))
    ts, irradiance, actual = zip(*rows)
    return (np.asarray(ts, dtype="datetime64[D]"), np.asarray(irradiance, np.float32),
            np.asarray(actual, np.float32))


def maximum_ramp(ghi):
    return np.abs(np.diff(ghi.astype(float), axis=1)).max(axis=1)


def read_region(root, r):
    base = root / "extra_results" / r
    pred_dir = base / "sensitivity"
    policy_dir = base / "local_replay/sensitivity"
    spec = read(base / "spec.json")
    meta = read(pred_dir / "data.json")
    for filename, sha in spec["sources"].items():
        folder = root / ("data" if r == "AU" else "data/pv_real")
        check(folder / filename, sha)
    check(pred_dir / "inputs.npz", meta["input_hash"])
    with np.load(pred_dir / "inputs.npz", allow_pickle=False) as arc:
        use = arc["part"] == 5
        d = arc["day"][use].astype("datetime64[D]")
        sites = arc["site"][use]
        ix = arc["index"][use]
        ghi = arc["weather"][use, :, 8 if r == "AU" else 0]
    assert len(ix) == meta["sizes"][-1] and len(np.unique(ix)) == len(ix)
    assert np.isfinite(ghi).all() and ghi.min() >= 0
    assert len(set(zip(sites, d))) == len(d)
    threshold = np.zeros(len(d))
    target = np.empty_like(ghi)
    cuts = []
    for sid, name in enumerate(spec["stations"], 1):
        dates, ins, power = raw_windows(root, r, name, sid)
        mask = sites == sid
        idx = np.searchsorted(dates, d[mask])
        np.testing.assert_array_equal(dates[idx], d[mask])
        np.testing.assert_array_equal(ins[idx], ghi[mask])
        target[mask] = power[idx]
        fit = dates < np.datetime64(A_END[r])
        assert dates[fit].max() < d.min()
        cut = np.median(maximum_ramp(ins[fit]))
        threshold[mask] = cut
        cuts.append(dict(region=r, station=name, fit_days=fit.sum(),
                         first_fit=str(dates[fit].min()), last_fit=str(dates[fit].max()),
                         median_max_hourly_change_W_m2=cut))
    assert sum(c["fit_days"] for c in cuts) == meta["sizes"][0]
    assert (threshold > 0).all()
    reports = read(policy_dir / "results.json")["k8"]
    forecast = {k: [] for k in METHODS}
    for seed in spec["seeds"]:
        sub = pred_dir / str(seed)
        check(sub / "predictions.npz", read(sub / "cache.json")["files"]["predictions.npz"])
        with np.load(sub / "predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["y"][use], target)
            paired = z["paired"][use].astype(float)
        with np.load(policy_dir / str(seed) / "decisions.npz", allow_pickle=False) as z:
            md = z["part"] == 5
            for key, expected in [("site", sites), ("day", d.astype(int)), ("index", ix)]:
                np.testing.assert_array_equal(z[key][md], expected)
            slot = z["k8_action"][md].astype(int)
            assert ((slot >= 1) & (slot <= 9)).all()
            selected = z["k8_forecast"][md].astype(float)
            np.testing.assert_array_equal(paired[np.arange(len(ix)), np.where(slot == 9, -1, slot)], selected)
        for method, pred in zip(METHODS, [paired[:, 0], paired[:, -1], selected]):
            assert np.isfinite(pred).all()
            forecast[method].append(pred)
            e = pred-target
            by_site = [[np.sqrt(np.mean(e[sites == i]**2)), np.mean(np.abs(e[sites == i]))]
                       for i in np.unique(sites)]
            np.testing.assert_allclose(np.mean(by_site, axis=0),
                reports["trials"][str(seed)][method]["errors"], rtol=0, atol=1e-12)
    return (cuts, sites, d, ghi, threshold, target.astype(float),
            {k: np.stack(p) for k, p in forecast.items()})


def groups(d, g, threshold):
    all_hours = np.ones_like(g, dtype=bool)
    high = maximum_ramp(g) > threshold
    month = d.astype("datetime64[M]").astype(int) % 12 + 1
    yield "all", "all", all_hours
    for label, mask in [("daylight_proxy", g > 15), ("low_light", g <= 15),
                        ("zero_irradiance", g == 0), ("twilight_proxy", (g > 0) & (g <= 15))]:
        yield "light", label, mask
    for label, mask in [("low", ~high), ("high", high)]:
        yield "ramp", label, all_hours & mask[:, None]
    for label, months in [("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)),
                          ("JJA", (6, 7, 8)), ("SON", (9, 10, 11))]:
        m = np.isin(month, months)
        if m.any():
            yield "season", label, all_hours & m[:, None]
    for m in np.unique(month):
        yield "month", f"M{m:02d}", all_hours & (month == m)[:, None]
    for first in range(1, 25, 6):
        h = np.arange(1, 25)
        yield "lead", f"H{first:02d}-{first+5:02d}", all_hours & (h >= first) & (h < first+6)
    for h in range(24):
        yield "hour", f"H{h+1:02d}", all_hours & (np.arange(24) == h)


def summarize(sites, d, mask, y, p):
    """Equal weight across contributing sites within seed, then across seeds."""
    included = mask.any(axis=1)
    active = np.unique(sites[included])
    assert len(active)
    row = dict(sites=len(active), seeds=len(p), site_days=int(included.sum()),
               site_hours=int(mask.sum()), first_day=str(d[included].min()),
               last_day=str(d[included].max()))
    seed_values = []
    for pred in p:
        metrics = []
        for sid in active:
            keep = mask & (sites == sid)[:, None]
            err = pred[keep]-y[keep]
            values = pred[keep]
            truth = y[keep]
            neg = values < 0
            over = values > 1
            metrics.append(dict(
                rmse=np.sqrt(np.mean(err**2)), mae=np.abs(err).mean(),
                bias=err.mean(), mean_abs_forecast=np.abs(values).mean(),
                negative_pct=100*neg.mean(), over_one_pct=100*over.mean(),
                observed_negative_pct=100*(truth < 0).mean(),
                observed_over_one_pct=100*(truth > 1).mean(),
                mean_abs_negative=-values[neg].mean() if neg.any() else np.nan,
                mean_excess_over_one=(values[over]-1).mean() if over.any() else np.nan))
            # Only complete days have a daily energy statistic.
            if np.all(mask[included]):
                energy = (pred-y)[(sites == sid) & included].sum(axis=1)
                metrics[-1].update(daily_energy_mae_h=np.abs(energy).mean(),
                                   daily_energy_bias_h=energy.mean())
        # Undefined conditional means use only sites where the event was observed.
        seed_values.append(pd.DataFrame(metrics).mean().to_dict())
    row.update(pd.DataFrame(seed_values).mean().to_dict())
    return row


def evaluate(root):
    thresholds = []
    outputs = []
    for r in REGIONS:
        cuts, sites, d, g, threshold, y, forecasts = read_region(root, r)
        thresholds.extend(cuts)
        for dimension, group, mask in groups(d, g, threshold):
            for method, p in forecasts.items():
                outputs.append(dict(region=r, grouping=dimension, subset=group, method=NAMES[method],
                                    **summarize(sites, d, mask, y, p)))
    result = pd.DataFrame(outputs)
    for (_, _), a in result.groupby(["region", "method"]):
        n = a.loc[a.grouping == "all", "site_hours"].item()
        for group in ("ramp", "season", "month", "lead", "hour"):
            assert a.loc[a.grouping == group, "site_hours"].sum() == n
        assert a.loc[a.subset.isin(["daylight_proxy", "low_light"]), "site_hours"].sum() == n
    assert result[(result.method == "UGR-PV") & (result.grouping == "all")].site_days.sum() == 904
    return result, pd.DataFrame(thresholds)



def render(stats, cuts, out):
    labels = dict(all="All hours", daylight_proxy="Daylight proxy", low_light="Low light",
                  low="Smaller ramp", high="Larger ramp", **{"H01-06":"Lead 1--6 h",
                  "H07-12":"Lead 7--12 h", "H13-18":"Lead 13--18 h", "H19-24":"Lead 19--24 h"})
    months = {"AU": ["Jan--Feb", "Mar--May", "Jun"], "CN": ["Apr--May", "Jun"],
              "RO": ["Feb", "Mar--May", "Jun (site a)"]}
    tbl = stats.set_index(["region", "subset", "method"])
    methods = list(NAMES.values())
    tex = [r"""\newpage
\sh{Table S5. Power and daily energy errors at sites used for training}
\begingroup\small
\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{0.94}
For each seed we averaged errors over sites with observations in D, then averaged across seeds.
The counts are site-hours, each counted once. Action \(0\) omits the item and profile.
Action \(F\) uses a fixed matching rule. UGR-PV uses eight candidates.
Forecast global irradiance \(G>15\) W\,m\(^{-2}\) serves as a daylight proxy. The other hours form the low-light group.
A day falls in the larger-ramp group if the largest absolute change between consecutive hours of \(G\) exceeds
the site's median in A fit. Calendar groups cover the available months of each season.
Leads count from the start of each forecast window.
\par
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}
\toprule
 & & & \multicolumn{2}{c}{Action \(0\)} & \multicolumn{2}{c}{Action \(F\)} & \multicolumn{2}{c}{UGR-PV}\\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Dataset & Subset & Hours & RMSE & MAE & RMSE & MAE & RMSE & MAE\\
\midrule"""]
    for r, region in REGIONS.items():
        if r != "AU":
            tex.append(r"\midrule")
        groups_r = labels.copy()
        seasons = stats[(stats.region == r) & (stats.grouping == "season")].subset.unique()
        assert len(seasons) == len(months[r])
        groups_r.update(zip(seasons, months[r]))
        for key in ["all", "daylight_proxy", "low_light", "low", "high",
                    *seasons, "H01-06", "H07-12", "H13-18", "H19-24"]:
            rows = [tbl.loc[(r, key, m)] for m in methods]
            cells = [region if key == "all" else "", groups_r[key], str(rows[0].site_hours)]
            cells.extend(f"{a:.5f}" for row in rows for a in (row.rmse, row.mae))
            tex.append(" & ".join(cells)+r" \\")
    tex.append(r"""\bottomrule
\end{tabular*}
\par\smallskip
\textbf{Daily energy and power limits.} Bias is mean forecast minus measured power.
For each site-day we summed the 24 hourly errors and multiplied by one hour.
Energy MAE is the mean absolute value of this sum in equivalent full-load hours.
The last four columns give the share of negative forecasts, their mean magnitude, the share above one
and mean absolute forecast power at \(G=0\). Power is in per unit.
\par
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}
\toprule
Dataset & Action & Days & Bias & Energy MAE (h) & \(<0\) (\%) & Magnitude & \(>1\) (\%) & \(\lvert\hat y\rvert\) at \(G=0\)\\
\midrule""")
    for r, region in REGIONS.items():
        for m in methods:
            row = tbl.loc[(r, "all", m)]
            zero = tbl.loc[(r, "zero_irradiance", m)]
            cells = [region if m == "0" else "", m if m == "UGR-PV" else rf"\({m}\)",
                     str(row.site_days), rf"\({row.bias:+.5f}\)", f"{row.daily_energy_mae_h:.3f}",
                     f"{row.negative_pct:.2f}", f"{row.mean_abs_negative:.5f}",
                     f"{row.over_one_pct:.3f}", f"{zero.mean_abs_forecast:.5f}"]
            tex.append(" & ".join(cells)+r" \\")
    obs = [tbl.loc[(r, "all", "UGR-PV")].observed_over_one_pct for r in REGIONS]
    tex.append(r"""\bottomrule
\end{tabular*}
\par
Measured power exceeded one in """ + (
        rf"{obs[0]:.2f}\% of hours in Australia, {obs[1]:.2f}\% in China and {obs[2]:.2f}\% in Romania."
        ) + r"""
The repository file \texttt{results/conditions.csv} gives the results for each of the 24 leads and each month.
\par\endgroup""")
    (out/"conditions_s5.tex").write_text("\n".join(tex)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Project containing data and extra_results")
    p.add_argument("--out", type=Path, default=Path.cwd())
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    stats, cuts = evaluate(args.root)
    stats.to_csv(args.out/"conditions.csv", index=False, float_format="%.12g")
    cuts.to_csv(args.out/"condition_thresholds.csv", index=False, float_format="%.12g")
    render(stats, cuts, args.out)
    print(cuts.to_string(index=False))

    print(stats[(stats["method"]=="UGR-PV") & ~stats["grouping"].isin(["hour","month"])][
        ["region","subset","sites","site_days","site_hours","rmse","mae","bias","daily_energy_mae_h"]].to_string(index=False))


if __name__ == "__main__":
    main()
