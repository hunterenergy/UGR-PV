"""Create 168-hour power histories, 24-hour targets and day-ahead weather inputs.

Run python src/load_data.py after src/fetch_data.py. No torch, tokenization or model weights
are needed to inspect the splits. Dates refer to the start of each target day.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pv_real"
REGIONS = {"AU": ("Z1", "Z2", "Z3"), "CN": ("station01", "station04"), "RO": ("a", "b")}
# First day of each successive partition after A fit.
CUTS = {
    "AU": ("2013-03-01", "2013-04-01", "2013-09-01", "2013-10-01", "2014-01-01"),
    "CN": ("2018-12-01", "2018-12-20", "2019-02-17", "2019-03-04", "2019-04-03"),
    "RO": ("2025-10-01", "2025-11-01", "2025-12-25", "2026-01-10", "2026-02-15")
}
EXPECTED = {"AU": (981, 93, 459, 90, 276, 543), "CN": (294, 38, 118, 30, 60, 142),
            "RO": (399, 49, 94, 32, 72, 219)}
PHASES = ("A fit", "A validation", "B early", "B late", "C", "D")


def phases(region, dates):
    boundaries = np.array(CUTS[region], dtype="datetime64[D]")
    return np.searchsorted(boundaries, dates.to_numpy().astype("datetime64[D]"), side="right")


def windows(data_dir=None):
    """Australia. The archive timestamps mark the ends of hourly intervals."""
    path = DATA.parent if data_dir is None else Path(data_dir)
    df = pd.read_csv(path / "solar.csv.gz", parse_dates=["timestamp"])
    features = [f"VAR{x}" for x in (78, 79, 134, 157, 164, 165, 166, 167, 169, 175, 178, 228)]
    if df.columns[3:].tolist() != features or not df.notna().all().all():
        raise ValueError("Unexpected Australian columns or missing values")
    history, future, weather, sites, dates = [], [], [], [], []
    for sid, f in df.groupby("site"):
        t = f.timestamp
        if not (t.diff().dropna() == pd.Timedelta(hours=1)).all() or t.iloc[0].hour != 1 or t.iloc[-1].hour:
            raise ValueError(f"Unexpected time grid in zone {sid}")
        y = f.power.to_numpy().reshape(-1, 24)
        w = f.iloc[:, 3:].to_numpy().reshape(-1, 24, 12).copy()
        # Reset accumulated radiation and precipitation at the beginning of each forecast day.
        w[:, :, 8:] = np.diff(w[:, :, 8:], axis=1, prepend=0.)
        w[:, :, 8:11] /= 3600.  # J m^-2 to W m^-2
        w[:, :, 11] *= 1000.    # m to mm
        w[:, :, 8:] = np.maximum(0., w[:, :, 8:])
        history.append(np.lib.stride_tricks.sliding_window_view(y.reshape(-1), 168)[::24][:-1])
        future.append(y[7:])
        weather.append(w[7:])
        sites.extend([int(sid)] * (len(y)-7))
        dates.extend((t.iloc[168::24]-pd.Timedelta(hours=1)).tolist())
    d = pd.DatetimeIndex(dates)
    x, y, w = [np.concatenate(a).astype(np.float32) for a in (history, future, weather)]
    return x, y, w, np.array(sites), d, phases("AU", d)


def station(name, data_dir=None):
    """Return complete daily windows in timestamp order for a Chinese or Romanian site."""
    folder = DATA if data_dir is None else Path(data_dir) / "pv_real"
    cn = name in REGIONS["CN"]
    if not cn and name not in REGIONS["RO"]:
        raise ValueError(f"Unsupported site {name}")
    frame = pd.read_csv(folder / f"{name}.csv", header=int(cn))
    frame.index = pd.to_datetime(frame.iloc[:, 0])
    if cn:
        if not (np.diff(frame.index) == np.timedelta64(15, "m")).all():
            raise ValueError("Irregular quarter-hourly grid")
        # Preserve the source clock. Average the five NWP channels and power only.
        # The measured weather columns never enter these forecasts.
        hourly = frame.iloc[:, [1, 2, 3, 4, 5, -1]].resample("1h").mean()
        g, beam, air, rh, wind, power = hourly.to_numpy().T
        weather = np.stack([g, beam, air, rh, wind], -1)
        y, time = power / 20., hourly.index
    else:
        met = pd.read_csv(folder / "met.csv", parse_dates=[0]).set_index("valid_time_utc")
        # Hour-ending forecast to hour-beginning power interval, both in UTC.
        met.index -= pd.Timedelta(hours=1)
        fields = ["ghi_wm2", "dni_wm2", "temp_c", "humidity_pct",
                  "wind_speed_kmh", "cloud_cover_pct", "dhi_wm2"]
        weather = met.reindex(frame.index)[fields].to_numpy().copy()
        weather[:, 4] /= 3.6
        y, time = frame.active_power_kw.to_numpy() / 50., frame.index
    if not (np.diff(time) == np.timedelta64(1, "h")).all():
        raise ValueError(f"Unexpected hourly grid at {name}")
    rows = []
    for i in np.flatnonzero(time.hour == 0):
        if i < 168 or i + 24 > len(y):
            continue
        x, target, w = y[i-168:i], y[i:i+24], weather[i:i+24]
        if all(np.isfinite(v).all() for v in (x, target, w)):
            rows.append((x, target, w, time[i]))
    return rows


def load_region(region, data_dir=None):
    """Return plain arrays. Each site has a one-based ID and phases are numbered 0 to 5."""
    names = list(REGIONS[region])
    if region == "AU":
        x, y, w, s, d, p = windows(data_dir)
    else:
        rows = [(*row, sid) for sid, name in enumerate(names, 1) for row in station(name, data_dir)]
        x, y, w, d, s = zip(*rows)
        x, y, w = [np.asarray(a, np.float32) for a in (x, y, w)]
        s, d = np.array(s), pd.DatetimeIndex(d)
        p = phases(region, d)
    parts = [np.flatnonzero(p == k) for k in range(6)]
    sizes = tuple(map(len, parts))
    if sizes != EXPECTED[region] or len(set(zip(s, d))) != len(s):
        raise ValueError(f"Unexpected split or duplicate days in {region}, {sizes}")
    if any(d[a].max() >= d[b].min() for a, b in zip(parts, parts[1:])):
        raise ValueError("Overlapping phases")
    return SimpleNamespace(x=x, y=y, w=w, s=s, d=d, p=p, names=names, parts=parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA.parent)
    parser.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    args = parser.parse_args()
    print("Partition counts by site in the order", ", ".join(PHASES))
    for r in args.regions:
        data = load_region(r, args.data_dir)
        for sid, name in enumerate(data.names, 1):
            idx = data.s == sid
            print(r, name, np.bincount(data.p[idx], minlength=6).tolist(),
                  data.d[idx].min().date(), data.d[idx].max().date())
        print(r, "total", list(map(len, data.parts)))
