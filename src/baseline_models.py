"""UGR-PV baseline models, fold definitions and the GHI-temperature proxy.

TinyTFT and TinyTimeXer are compact point forecasters. TimeXer-PV uses
the global-token and cross-attention design from TimeXer, with forecast
weather channels covering the next 24 hours as separate tokens.
See https://github.com/thuml/Time-Series-Library/blob/main/models/TimeXer.py
"""

from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
SEEDS = {"AU": [11, 22, 33, 44, 55], "CN": [11, 22, 33], "RO": [11, 22, 33]}
# The keys inside the checkpoints are kept compatible with the original fits.
LABELS = {"R": "reference", "S": "reduced"}
CONFIG = {
    "R": dict(eta=0.10, h=16, epochs=12, pv_h=64, pv_epochs=40),
    "S": dict(eta=0.03, h=8, epochs=3, pv_h=16, pv_epochs=3),
}
NETS = ("SmallPatch", "TinyTFT", "TinyTimeXer", "TimeXer_PV")
TREES = dict(
    n_estimators=20,
    max_depth=2,
    subsample=0.85,
    colsample_bytree=0.90,
    objective="reg:squarederror",
    n_jobs=1,
    tree_method="hist",
)


def digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fold_indices(data, held):
    """A-fit, A-val, B-fit, B-val in order, then C for validation and D for evaluation."""
    source = data.s != held
    train = np.concatenate([np.flatnonzero((data.p == part) & source) for part in range(4)])
    cal = np.flatnonzero((data.p == 4) & source)
    test = np.flatnonzero((data.p == 5) & (~source if held else source))
    if not all(map(len, (train, cal, test))):
        raise ValueError("Empty split")
    if not data.d[train].max() < data.d[cal].min() <= data.d[cal].max() < data.d[test].min():
        raise ValueError("Overlapping time splits")
    if held and np.intersect1d(data.s[test], data.s[np.r_[train, cal]]).size:
        raise ValueError("Target site included in fitting")
    return train, cal, test


def source_fingerprint(data, held):
    train, cal, _ = fold_indices(data, held)
    source = np.r_[train, cal]
    sha = hashlib.sha256()
    for values in (data.x, data.w, data.y, data.s, data.p, data.d.to_numpy(dtype="datetime64[D]")):
        sha.update(np.ascontiguousarray(values[source]).tobytes())
    return sha.hexdigest()


def fold_name(held):
    return f"held_{held}" if held else "seen"


def irradiance_temperature(weather, region):
    """GHI (W/m²) and air temperature (°C) with common illustrative constants."""
    w = weather.astype(float)
    if region == "AU":
        g, temperature = w[:, :, 8] / 1000.0, w[:, :, 7] - 273.15
    else:
        g, temperature = w[:, :, 0] / 1000.0, w[:, :, 2]
    tc = temperature + 30.0 * g
    return g * (1.0 - 0.004 * (tc - 25.0))


def fit_proxy(data, region, held):
    """One nonnegative slope through the origin, all source hours in A-fit."""
    tr = (data.p == 0) & (data.s != held)
    x = irradiance_temperature(data.w[tr], region).reshape(-1)
    y = data.y[tr].astype(float).reshape(-1)
    denominator = x @ x
    if not np.isfinite(denominator) or denominator <= 0 or not np.isfinite(y).all():
        raise ValueError("Invalid proxy fit data")
    beta = max(0.0, float(x @ y / denominator))
    return dict(
        coefficient=beta,
        fit_days=int(tr.sum()),
        fit_hours=len(y),
        source_station_ids=np.unique(data.s[tr]).tolist(),
    )


class SmallPatch(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(24, width)
        self.pos = nn.Parameter(torch.randn(1, 13, width) * 0.02)
        self.enc = nn.TransformerEncoderLayer(
            width, 1, 2 * width, 0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(13 * width, 24))

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        sd = x.std(1, keepdim=True).clamp_min(0.01)
        z = self.proj(((x - avg) / sd).unfold(1, 24, 12)) + self.pos
        return self.head(self.enc(z)) * sd + avg


class TinyTimeXer(nn.Module):
    # Endogenous patches and one global token, exogenous variables as separate series tokens.
    def __init__(self, h):
        super().__init__()
        self.power = nn.Linear(24, h)
        self.position = nn.Parameter(torch.randn(1, 7, h) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        self.weather = nn.Linear(24, h)
        self.feature = nn.Parameter(torch.randn(1, 12, h) * 0.02)
        self.enc = nn.MultiheadAttention(h, 1, dropout=0.1, batch_first=True)
        self.cross = nn.MultiheadAttention(h, 1, dropout=0.1, batch_first=True)
        self.n1 = nn.LayerNorm(h)
        self.n2 = nn.LayerNorm(h)
        self.n3 = nn.LayerNorm(h)
        self.ff = nn.Sequential(
            nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * h, h)
        )
        self.out = nn.Sequential(nn.Flatten(), nn.Linear(8 * h, 24))

    def forward(self, x, w):
        z = self.power(x.reshape(-1, 7, 24)) + self.position
        v = self.weather(w.transpose(1, 2)) + self.feature
        z = torch.cat([z, self.cls.expand(len(x), 1, -1)], 1)
        z = self.n1(z + self.enc(z, z, z, need_weights=False)[0])
        g = z[:, -1:]
        g = self.n2(g + self.cross(g, v, v, need_weights=False)[0])
        z = torch.cat([z[:, :-1], g], 1)
        return self.out(self.n3(z + self.ff(z)))


class Gate(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.g = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, h * 2), nn.GLU())
        self.norm = nn.LayerNorm(h)

    def forward(self, x, skip):
        return self.norm(skip + self.g(x))


class GRN(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(h, h), nn.ELU(), nn.Linear(h, h))
        self.add = Gate(h)

    def forward(self, x):
        return self.add(self.f(x), x)


class TinyTFT(nn.Module):
    # Known-input variable selection, past/future LSTM, gated temporal attention.
    # No static covariates or quantile head. One step predicts one normalized scalar.
    def __init__(self, h):
        super().__init__()
        self.p = nn.Linear(1, h)
        self.v = nn.Parameter(torch.randn(12, h) * 0.2)
        self.bias = nn.Parameter(torch.randn(12, h) * 0.02)
        self.choose = nn.Sequential(nn.Linear(12, h), nn.ELU(), nn.Linear(h, 12), nn.Softmax(-1))
        self.vgr = GRN(h)
        self.enc = nn.LSTM(h, h, batch_first=True)
        self.dec = nn.LSTM(h, h, batch_first=True)
        self.res = Gate(h)
        self.enrich = GRN(h)
        self.att = nn.MultiheadAttention(h, 1, dropout=0.1, batch_first=True)
        self.res2 = Gate(h)
        self.post = GRN(h)
        self.res3 = Gate(h)
        self.head = nn.Linear(h, 1)
        self.register_buffer("mask", torch.ones(24, 192, dtype=torch.bool).triu(169))

    def forward(self, x, w):
        hx = self.p(x[:, :, None])
        fx = (self.vgr(w[:, :, :, None] * self.v + self.bias) * self.choose(w)[:, :, :, None]).sum(
            2
        )
        hist, state = self.enc(hx)
        future, _ = self.dec(fx, state)
        z = self.res(torch.cat([hist, future], 1), torch.cat([hx, fx], 1))
        v = self.enrich(z)
        a = self.att(v[:, -24:], v, v, attn_mask=self.mask, need_weights=False)[0]
        r = self.post(self.res2(a, v[:, -24:]))
        return self.head(self.res3(r, z[:, -24:])).squeeze(-1)


class Mixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.temporal = nn.MultiheadAttention(width, 4, 0.1, batch_first=True)
        self.weather = nn.MultiheadAttention(width, 4, 0.1, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        self.before, self.after, self.last = [nn.LayerNorm(width) for _ in range(3)]
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * width, width)
        )

    def forward(self, power, nwp):
        z = self.temporal(power, power, power, need_weights=False)[0]
        h = self.before(power + self.dropout(z))
        global_token = h[:, -1:]
        context = self.weather(global_token, nwp, nwp, need_weights=False)[0]
        updated = self.after(global_token + self.dropout(context))
        u = torch.cat((h[:, :-1], updated), dim=1)
        return self.last(u + self.dropout(self.mlp(u)))


class TimeXerPV(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.power = nn.Linear(24, width, bias=False)
        self.exogenous = nn.Linear(24, width)
        self.marker = nn.Parameter(torch.randn(1, 1, width))
        days = torch.arange(7)[:, None]
        angle = days * (10000.0 ** (-torch.arange(0, width, 2) / width))
        self.register_buffer("phase", torch.stack((angle.sin(), angle.cos()), -1).flatten(1))
        self.dropout = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([Mixer(width) for _ in range(2)])
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Flatten(), nn.Linear(8 * width, 24), nn.Dropout(0.1)
        )

    def forward(self, x, w):
        mean = x.mean(1, keepdim=True)
        scale = (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        h = self.power(((x - mean) / scale).reshape(-1, 7, 24)) + self.phase
        z = self.dropout(torch.cat([h, self.marker.expand(len(x), -1, -1)], 1))
        weather = self.dropout(self.exogenous(w.transpose(1, 2)))
        for layer in self.blocks:
            z = layer(z, weather)
        return self.head(z) * scale + mean


def tree_features(data, idx):
    x, w, dates = data.x[idx], data.w[idx], data.d[idx]
    angle = dates.dayofyear.to_numpy() * (2 * np.pi / 365.25)
    station = np.eye(len(data.names))[data.s[idx] - 1]
    globals_ = np.column_stack([station, np.sin(angle), np.cos(angle), x.mean(1), x.max(1)])
    hours = np.broadcast_to(np.arange(24)[None, :, None], (len(x), 24, 1))
    return np.concatenate(
        (
            x.reshape(-1, 7, 24).transpose(0, 2, 1),
            w,
            np.repeat(globals_[:, None], 24, axis=1),
            hours,
        ),
        2,
    ).reshape(len(x) * 24, -1)


def net(key, cfg, c):
    # Initialize the 12-channel modules first, as during the original runs,
    # so the RNG sequence for 5- and 7-channel folds is unchanged.
    h = cfg["h"]
    if key == "SmallPatch":
        return SmallPatch(h)
    if key == "TimeXer_PV":
        return TimeXerPV(cfg["pv_h"])
    if key == "TinyTimeXer":
        m = TinyTimeXer(h)
        if c != 12:
            m.feature = nn.Parameter(m.feature[:, :c].detach().clone())
    elif key == "TinyTFT":
        m = TinyTFT(h)
        if c != 12:
            m.v = nn.Parameter(m.v[:c].detach().clone())
            m.bias = nn.Parameter(m.bias[:c].detach().clone())
            m.choose = nn.Sequential(nn.Linear(c, h), nn.ELU(), nn.Linear(h, c), nn.Softmax(-1))
    else:
        raise ValueError(key)
    return m
