"""PV library and fixed retrieval heuristics for the revised experiments.

Sources: King et al., SAND2004-3535, doi:10.2172/919131 and Dobos,
NREL/TP-6A20-62641, doi:10.2172/1158421.  The applicability thresholds
below are fixed retrieval heuristics, not estimates of plant characteristics.
"""
from collections import Counter
import json
from pathlib import Path
import re
import numpy as np

ITEMS = json.loads((Path(__file__).resolve().parents[1] / "knowledge" / "knowledge.json").read_text(encoding="utf-8-sig"))
TEXTS = [item["text"] for item in ITEMS]
assert len(set(TEXTS)) == len(ITEMS) == 87
assert [obj["id"] for obj in ITEMS] == list(range(len(ITEMS)))
_STOP = set("a an and are as at by can do does for from has have if in into is it of on or that the their this to when with".split())


def _words(text):
    return [t for t in re.findall(r"[a-z]+", text.lower()) if t not in _STOP]


# Okapi BM25 (k1=1.5, b=.75). Cache a score vector per document term.
_counts = [Counter(_words(text)) for text in TEXTS]
_n = len(_counts)
_len = np.array([sum(c.values()) for c in _counts])
_norm = 1.5 * (0.25 + 0.75 * _len / _len.mean())
_terms = {}
for _t in sorted(set().union(*_counts)):
    _f = np.array([doc.get(_t, 0) for doc in _counts])
    _df = (_f > 0).sum()
    _terms[_t] = np.log1p((_n - _df + 0.5) / (_df + 0.5)) * (2.5 * _f) / (_f + _norm)


def summarize(weather, power=None):
    """One forecast in VAR78/79/134/157/164/165/166/167/169/175/178/228 order.
    Forecast radiation is hourly W/m2, temperature K, wind m/s, cloud 0..1.
    Use only the unstandardized issue-time inputs, with imputation upstream.
    """
    w = np.asarray(weather, dtype=float)
    if w.shape != (24, 12) or not np.isfinite(w).all():
        raise ValueError("Expected a finite (24, 12) weather forecast")
    ghi = np.maximum(w[:, 8], 0.0)
    toa = np.maximum(w[:, 10], 0.0)
    day = toa > 10.0
    if not day.any():
        day = ghi > 5
    mask = day if day.any() else np.ones(24, dtype=bool)
    peak = ghi.max()
    rolling = (toa > 100) & (np.roll(toa, 1) > 100)
    rolling[0] = False
    trans = ghi / np.maximum(toa, 100.0)
    drift = np.max(np.abs(np.diff(trans))[rolling[1:]], initial=0.0)
    clearness = ghi[mask].sum() / max(toa[mask].sum(), 1.0)
    wind = np.hypot(w[:, 5], w[:, 6])[mask]
    temp = w[mask, 7] - 273.15
    cloud = np.clip(w[mask, 4], 0, 1)
    cloud_change = np.max(np.abs(np.diff(cloud)), initial=0.0)
    hist = np.asarray([] if power is None else power, dtype=float).ravel()
    if not np.isfinite(hist).all():
        raise ValueError("Use only finite past power values")
    variable = drift >= 0.18 or cloud_change >= 0.30
    weak = hist.size > 0 and np.quantile(hist, 0.95) < 0.45
    flags = {
        "night": bool((~day).any()), "day": bool(day.any()),
        "dim": peak < 500 or np.count_nonzero(day & (ghi < 125)) >= 3,
        "bright": peak >= 700, "clear": cloud.mean() < 0.25 and clearness > 0.55,
        "variable": variable, "diffuse": cloud.mean() >= 0.4 or clearness < 0.5,
        "beam": clearness > 0.45 and peak >= 350,
        "shoulder": bool(((toa > 10) & (toa < 250)).any()),
        "warm": temp.max() >= 23.0, "hot": temp.max() >= 30.0,
        "cool": temp.mean() <= 16.0, "cool_bright": temp.mean() <= 16 and peak >= 700,
        "windy": wind.mean() > 4.0 or wind.max() > 7.0,
        "calm": wind.mean() < 2.5 and peak > 450, "weak_history": bool(weak),
    }
    cues = []
    if flags["clear"]:
        cues.append("clear sky and direct sunlight on the array")
    if flags["diffuse"]:
        cues.append("cloud cover and diffuse sky radiation")
    if variable:
        cues.append("rapidly changing irradiance and thermal lag")
    if flags["bright"]:
        cues.append("strong sunlight with possible inverter clipping")
    if flags["dim"]:
        cues.append("low light and part-load conversion efficiency")
    if flags["hot"] or flags["warm"]:
        cues.append("cell heating and temperature losses")
    if flags["cool"]:
        cues.append("cool cells and conversion efficiency")
    if flags["windy"]:
        cues.append("wind cooling of illuminated modules")
    if flags["calm"]:
        cues.append("weak wind and module heat buildup")
    if weak:
        cues.append("low recent production and possible system losses")
    query = (f"Day-ahead solar power. Peak irradiance {peak:.0f} W/m2, "
             f"daylight cloud cover {cloud.mean():.0%}, ambient temperature "
             f"{temp.min():.0f} to {temp.max():.0f} C, mean wind {wind.mean():.1f} m/s. ")
    if hist.size:
        query += f"Past normalized power averaged {hist.mean():.2f} and peaked at {hist.max():.2f}. "
    query += "Consider " + ", ".join(cues or ["solar geometry and array output"]) + "."
    return query, np.array([flags[k["condition"]] for k in ITEMS], dtype=bool)


def retrieve(query, mask, similarities, k=8):
    """Return zero-based ids and [reciprocal lexical/semantic rank, cosine].
    Rank each full list, fuse with c=60, then filter. Missing ranks contribute
    zero. Ties use corpus order. Semantic similarities must align with TEXTS.
    """
    ok = np.asarray(mask, dtype=bool).reshape(_n)
    cosine = np.asarray(similarities, dtype=float).reshape(_n)
    if not np.isfinite(cosine).all():
        raise ValueError("E5 similarities must be finite")
    lex = np.zeros(_n)
    for term in sorted(set(_words(query))):
        if term in _terms:
            lex += _terms[term]
    rlex = (-lex).argsort(kind="stable").argsort() + 1
    rsem = (-cosine).argsort(kind="stable").argsort() + 1
    fused = (lex > 0) / (60 + rlex) + 1.0 / (60 + rsem)
    order = (-fused).argsort(kind="stable")
    ids = order[ok[order]][:k]
    features = np.column_stack(((lex > 0) / rlex, 1.0 / rsem, cosine))
    return ids, features[ids].astype(np.float32)
