"""Table S7. Apply the source forecasters, ranking weights and P30 cutoffs to the eight other Hebei stations."""

import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch

from ab_pool import _query, offline_ab
from extra_data import _source_profiles
from fusion_history import route_and_text
from knowledge import ITEMS, TEXTS, retrieve
from load_data import load_region
from run_ab import ROOT, SEEDS, tensors
from run_fusion import embeddings

PIN = "https://raw.githubusercontent.com/zhy76969-afk/regional-pv-power-dataset/aca15d4f106628841a3ef36e54fb8a8bb13d61ce/"
START, END = pd.Timestamp("2019-04-03"), pd.Timestamp("2019-06-12")
CUTOFF = START - pd.Timedelta(days=7)
GROUPS = {"new": (0, 2, 5, 6), "old": (3, 7, 8, 9)}
POWER_MW = {0: 6.6, 2: 17.0, 5: 35.0, 6: 15.0, 3: 20.0, 7: 20.0, 8: 20.0, 9: 20.0}
NWP = ["nwp_globalirrad", "nwp_directirrad", "nwp_temperature", "nwp_humidity", "nwp_windspeed"]
CHECKSUMS = {
    "station00.csv": "0aa6ce7ec3d8eed68a0c5488a8566d0510296dd1124f2d3cdd507235fed2e566",
    "station02.csv": "c55dc60ff8d500a2067d9775bbcee02520107be2fda87c2d9fe5a9b81f3c32de",
    "station05.csv": "2d13b2b82e6885ceb9c50f54ea23bc2e7634c45d240083fae6f92ed41d732466",
    "station06.csv": "09f5d559ccf246ab4c7e4251d66d389e302555de0c7ee0df7c5c687cc17fc3dd",
    "station03.csv": "65eaa35c7ca0fced5dce18b3253df8d452569d8c0a89394a0cd2ba90b80f127a",
    "station07.csv": "e42d8fc203770903b02d079eac2e1e7154429e19be737e3edb4711a150212239",
    "station08.csv": "2ff1738f952322fa90ace7296c5ba85d7612a0ba4a0deda8af9772b2b1e26519",
    "station09.csv": "cc4587f432b990656fa14093bf649e273eb7fe5231dac6d304fb73a4e345acae",
}


def read_station(n, folder, fetch):
    name = f"station{n:02d}.csv"
    path = folder / name
    if not path.exists() and fetch:
        with urlopen(PIN + name, timeout=90) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != CHECKSUMS[name]:
            raise ValueError("Check source file: " + name)
        folder.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[name]:
        raise ValueError("Expected the pinned station file: " + name)
    if n == 0:
        df = pd.read_csv(path, encoding="utf-8-sig").iloc[:, [0, 1, 2, 3, 4, 5, -1]].copy()
        df.columns = ["date_time", *NWP, "power"]
    else:
        df = pd.read_csv(path, header=1, encoding="gb18030")
    df.index = pd.to_datetime(df.date_time, format="mixed")
    grid = pd.date_range(
        df.index.min().normalize(), END + pd.Timedelta(days=1), freq="15min", inclusive="left"
    )
    df = df.loc[~df.index.duplicated(keep=False), NWP + ["power"]]
    blocks = df.sort_index().reindex(grid).resample("1h")
    hourly = blocks.mean().where(blocks.count() == 4)
    power = hourly.power.to_numpy() / POWER_MW[n]
    w = hourly[NWP].to_numpy()
    history, test = [], []
    for i in range(168, len(hourly), 24):
        date = hourly.index[i]
        if CUTOFF <= date < START:
            continue
        row = power[i - 168 : i], w[i : i + 24], power[i : i + 24]
        if all(np.isfinite(arr).all() for arr in row):
            # Keep target IDs distinct from the source indices 1 and 2.
            (history if date < CUTOFF else test).append((*row, date, n + 10))
    return history, test


def profiles(records, query):
    # Only history labels enter the matching library.
    x, w, y, d, s = map(list, zip(*records))
    a, b, dates, sites = query
    n = len(x)
    view = SimpleNamespace(
        x=np.vstack([x, a]).astype("f"),
        w=np.concatenate([w, b]).astype("f"),
        y=np.vstack([y, np.full((len(a), 24), np.nan)]).astype("f"),
        d=pd.DatetimeIndex(d).append(dates),
        s=np.r_[s, sites],
    )
    return _source_profiles(view, "CN", np.arange(n), n + np.arange(len(a)))


def prepare(rows, group, source, folder):
    ids = GROUPS[group]
    tests = [r for n in ids for r in rows[n][1]]
    x, w, y, d, s = zip(*tests)
    x, w, y = [np.asarray(m, np.float32) for m in (x, w, y)]
    d = pd.DatetimeIndex(d)
    s = np.asarray(s)
    with np.load(folder / "inputs.npz", allow_pickle=False) as orig:
        mu, sd, entries = orig["state_mean"], orig["state_sd"], orig["entries"]
    queries = [_query(ww, xx, "CN") for xx, ww in zip(x, w)]
    vec = embeddings(["query: " + q for q, _ in queries], device="cpu")
    choices = [retrieve(q, m, z, 8) for (q, m), z in zip(queries, vec @ entries.T)]
    candidates, cues = map(np.stack, zip(*choices))
    routes = route_and_text(ITEMS)[0][candidates]
    cyc = d.dayofyear.to_numpy() * 2 * np.pi / 365.25
    raw = np.column_stack(
        [
            x,
            w.reshape(len(s), -1),
            np.sin(cyc),
            np.cos(cyc),
            np.zeros((len(s), 3)),
            np.ones((len(s), 3)),
        ]
    ).astype("f")
    common = dict(
        site=s,
        day=d.to_numpy().astype("datetime64[D]").astype("int64"),
        part=np.full_like(s, 5),
        state=np.clip((raw - mu) / sd, -6, 6),
        power=x,
        weather=w,
        standard_routes=routes,
        standard_ids=candidates,
        standard_cues=cues,
    )
    src = profiles(source, (x, w, d, s))
    local = np.empty_like(src)
    for n in ids:
        idx = s == 10 + n
        local[idx] = profiles(rows[n][0], (x[idx], w[idx], d[idx], s[idx]))
    return {
        tag: dict(
            common, reference=p[:, 0], standard_profiles=p[np.arange(len(s))[:, None], routes]
        )
        for tag, p in (("source", src), ("local", local))
    }, y


def package(data, tok):
    x, w, s = data["power"], data["weather"], data["site"]
    d = pd.to_datetime(data["day"], unit="D")
    names = [f"station{int(n) - 10:02d}" for n in s]
    ids, profiles, ref = data["standard_ids"], data["standard_profiles"], data["reference"]
    head = "Global and direct irradiance W/m2, temperature C, humidity %, wind m/s"
    texts = []
    for t, name, row in zip(d, names, w):
        st = f"Forecast 24 hourly power values as fractions of nameplate for CN-{name}, {t:%Y-%m-%d}. {head}. Start at hour 00.\n"
        texts.append(st + "\n".join(",".join(map(str, v)) for v in np.rint(row).astype(int)))
    prefix = tok(texts, add_special_tokens=True, return_attention_mask=False)["input_ids"]
    _, rules = route_and_text(ITEMS)
    suffix = tok(
        ["\nPV mechanism: " + t + " " + u for t, u in zip(TEXTS, rules)],
        add_special_tokens=False,
        return_attention_mask=False,
    )["input_ids"]
    bank = np.concatenate([np.zeros_like(ref[:, None]), profiles, ref[:, None]], axis=1)
    return SimpleNamespace(
        s=s,
        prefix=prefix,
        length=np.array(list(map(len, prefix))),
        suffix=suffix,
        ids=ids,
        available=(ref[..., 3] > 0).all(-1),
        power=torch.from_numpy(x).to("cuda"),
        bank=torch.from_numpy(bank).to("cuda"),
    )


def stage(root, fetch):
    from hebei_policy import decide

    folder = root / "extra_results/CN/sensitivity"
    rows = {n: read_station(n, root / "data/pv_real", fetch) for n in POWER_MW}
    base = load_region("CN", root / "data")
    source = [(base.x[i], base.w[i], base.y[i], base.d[i], base.s[i]) for i in base.parts[0]]
    if len(source) != 294:
        raise ValueError("Check the source A-fit windows")
    out = {"archive_days": np.array([len(rows[n][0]) if n in rows else 0 for n in range(10)])}
    views = {}
    for group in GROUPS:
        targets, y = prepare(rows, group, source, folder)
        for archive, data in targets.items():
            tag = group + "_" + archive
            out[tag + "_site"] = data["site"] - 10
            out[tag + "_day"] = data["day"]
            top, act = [], []
            for seed in SEEDS["CN"]:
                choice, _, a = decide(data, folder, seed)
                top.append(choice)
                act.append(a)
            out[tag + "_top"] = np.stack(top)
            out[tag + "_action"] = np.stack(act)
            views[tag] = (data, y)
    return views, out


def predict(views, out, root):
    from transformers import AutoTokenizer
    from extra_model import restore

    tok = AutoTokenizer.from_pretrained(ROOT / "models/llama", local_files_only=True)
    packages = {k: package(x, tok) for k, (x, _) in views.items()}
    for j, seed in enumerate(SEEDS["CN"]):
        ck = tensors(root / "extra_results/CN/sensitivity" / str(seed) / "model.pt")
        if int(ck["seed"]) != seed or ck["variant"] != "full":
            raise ValueError("Expected the full CN model")
        model = restore(ck["weights"], seed, False, "full")
        for tag, view in packages.items():
            order = view.length.argsort()
            p = np.empty((len(order), 10, 24), np.float32)
            for start in range(0, len(order), 2):
                ix = order[start : start + 2]
                p[ix] = offline_ab(model, view, ix, batch=2)
            i = np.arange(len(order))
            top, act = out[tag + "_top"][j], out[tag + "_action"][j]
            arms = np.stack([p[:, 0], p[:, 9], p[i, top], p[i, act]])
            out[tag + "_" + str(seed)] = arms.astype(float) - views[tag][1]
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing station files from the pinned data release",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/hebei_errors.npz")
    args = parser.parse_args()
    torch.set_num_threads(1)
    views, out = stage(ROOT, args.fetch)
    predict(views, out, ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        np.savez_compressed(f, **out)
