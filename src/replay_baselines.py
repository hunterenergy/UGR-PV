"""Replay raw baseline forecasts and compute paired intervals against UGR-PV.

Run after src/train_baselines.py and the UGR-PV experiments. This step uses CPU.
Per-seed files under raw/ contain the D site IDs, day numbers since 1970-01-01,
indices, targets, and hourly forecasts. Random is integrated over eight possible
choices in loss space. Its eight alternatives are stored as Random_candidates.
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)
import numpy as np
import torch
import xgboost as xgb

from baseline_models import (
    CONFIG,
    LABELS,
    NETS,
    ROOT,
    SEEDS,
    TREES,
    digest,
    fit_proxy,
    fold_indices,
    fold_name,
    irradiance_temperature,
    net,
    source_fingerprint,
    tree_features,
)
from load_data import load_region

EXT = ("XGBoost", *NETS)


def read(file):
    return json.loads(file.read_text("utf-8-sig"))


def load_weights(folder, data, region, held, seed):
    path = folder / "weights.pt"
    if (folder / "manifest.json").exists():
        manifest = read(folder / "manifest.json")
        spec = manifest["spec"]
        expected = dict(
            config=CONFIG,
            trees=TREES,
            region=region,
            fold=fold_name(held),
            seed=seed,
            source=source_fingerprint(data, held),
        )
        if any(spec[k] != v for k, v in expected.items()):
            raise ValueError(f"Incompatible checkpoint {path}")
        sha = manifest["sha256"]
    else:
        # Original experiment archives used a joint checksum file.
        sha = read(folder / "metrics.json")["files"]["weights.pt"]
    if digest(path) != sha:
        raise ValueError(f"Weight checksum mismatch {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def daily(y, prediction):
    error = prediction.astype(float) - y.astype(float)
    if y.shape != prediction.shape or y.shape[1] != 24 or not np.isfinite(error).all():
        raise ValueError("Invalid hourly forecast")
    return np.stack([(error**2).mean(1), np.abs(error).mean(1)], axis=1)


def resample(sites, days):
    """Synchronized circular seven-day blocks. Keep unobserved dates as gaps."""
    d = days - days.min()
    n = int(d.max()) + 1
    rng = np.random.default_rng(20261226)
    index = (rng.integers(0, n, (2000, (n + 6) // 7, 1)) + np.arange(7)) % n
    counts = np.stack([np.bincount(a, minlength=n) for a in index.reshape(2000, -1)[:, :n]])[:, d]
    station_ids = np.unique(sites)
    weights = np.zeros(counts.shape)
    point = np.zeros(len(d))
    for site in station_ids:
        m = sites == site
        den = counts[:, m].sum(1)
        if not (den > 0).all():
            raise ValueError("Resampled block completely missed a site")
        weights[:, m] = counts[:, m] / den[:, None] / len(station_ids)
        point[m] = 1.0 / m.sum() / len(station_ids)
    np.testing.assert_allclose(weights.sum(1), 1.0)
    return weights, point


def summarize(losses, sites, days, names, seeds):
    """Input is [seed,station-day,metric], daily errors before aggregation."""
    report = {"sites": {}, "macro": {}}
    groups = [(name, sites == i) for i, name in enumerate(names, 1)]
    by_seed = defaultdict(list)
    for name, mask in groups + [("macro", np.ones(len(days), bool))]:
        w, point = resample(sites[mask], days[mask])
        records = {}
        for model, loss in losses.items():
            if name != "macro":
                stats = loss[:, mask].mean(1)
                stats[:, 0] = np.sqrt(stats[:, 0])
                by_seed[model].append(stats)
            else:
                stats = np.mean(by_seed[model], axis=0)
            if stats.shape != (len(seeds), 2):
                raise ValueError("Incomplete seed set")
            diff = (losses["UGR-PV"][:, mask] - loss[:, mask]).mean(0)
            interval = np.percentile(w @ diff, [2.5, 97.5], axis=0).T
            records[model] = dict(
                after=stats.mean(0).tolist(),
                sd=stats.std(0, ddof=1).tolist(),
                ci=interval.tolist(),
                delta=(point @ diff).tolist(),
                n=len(seeds),
                site_days=int(mask.sum()),
                by_seed=dict(zip(map(str, seeds), stats.tolist())),
            )
        if name == "macro":
            report["macro"] = records
            diff = (losses["Forced"] - losses["Random"]).mean(0)
            report["forced_minus_random"] = dict(
                ci=np.percentile(w @ diff, [2.5, 97.5], axis=0).T.tolist(),
                delta=(point @ diff).tolist(),
            )
        else:
            report["sites"][name] = records
    return report


def replay(weights, cfg, label, power, weather, design):
    prefix = label + "_"
    norm = weights["norm"]
    m, sd = norm["mu"], norm["sd"]
    raw = torch.from_numpy(power)
    xn = (raw - m) / sd
    wx = torch.from_numpy(((weather - norm["wm"].numpy()) / norm["ws"].numpy()).clip(-6, 6))
    tree = xgb.Booster(params={"nthread": 1})
    tree.load_model(bytearray(weights[prefix + "XGBoost"]))
    if tree.num_boosted_rounds() != TREES["n_estimators"]:
        raise ValueError("Unexpected XGBoost tree count")
    result = dict(XGBoost=tree.predict(xgb.DMatrix(design, nthread=1)).reshape(-1, 24))
    with torch.no_grad():
        for key in EXT[1:]:
            model = net(key, cfg, weather.shape[2])
            model.load_state_dict(weights[prefix + key]["weights"], strict=True)
            model.eval()
            z = torch.cat(
                [
                    model(raw[j : j + 64])
                    if key == "SmallPatch"
                    else model(xn[j : j + 64], wx[j : j + 64])
                    for j in range(0, len(power), 64)
                ]
            )
            result[key] = (z if key == "SmallPatch" else z * sd + m).numpy()
    return result


def issue_data(folder, data, test):
    with np.load(folder / "inputs.npz", allow_pickle=False) as a:
        use = a["part"] == 5
        keep = ("index", "site", "day", "weather", "power", "reference", "standard_cues")
        fields = {key: a[key][use] for key in keep}
    np.testing.assert_array_equal(fields["index"], test)
    np.testing.assert_array_equal(fields["site"], data.s[test])
    np.testing.assert_array_equal(
        fields["day"], data.d[test].to_numpy(dtype="datetime64[D]").astype(int)
    )
    np.testing.assert_array_equal(fields["weather"], data.w[test])
    np.testing.assert_array_equal(fields["power"], data.x[test])
    return fields, use


def internal_forecasts(base, group, seed, fields, use, y):
    """Use the local replay when present, pairing actions and rankings from the same run."""
    method = "k8" if group == "sensitivity" else "loso"
    path = base / group / str(seed)
    local = base / "local_replay" / group / str(seed)
    has_replay = (local / "decisions.npz").exists()
    decisions = (local if has_replay else path) / "decisions.npz"
    with np.load(decisions, allow_pickle=False) as dec:
        test = dec["part"] == 5
        for k in ("site", "day", "index"):
            np.testing.assert_array_equal(dec[k][test], fields[k])
        chosen = dec[method + "_forecast"][test]
        actions = dec[method + "_action"][test].astype(int)
    with np.load(path / "predictions.npz", allow_pickle=False) as pred:
        np.testing.assert_array_equal(pred["y"][use], y)
        paired = pred["paired"][use]
        if not has_replay:
            top = pred[method + "_top"][test]
    if has_replay:
        with np.load(local / "scores.npz", allow_pickle=False) as scores:
            top = scores[method + "_top"][test]
    # K=8 uses the first eight specialists plus the final fixed slot, even
    # if the underlying sensitivity archive includes K=16 candidates.
    if (
        paired.shape[1] < 10
        or np.any((actions < 1) | (actions > 9))
        or np.any((top < 1) | (top > 8))
    ):
        raise ValueError("Invalid k=8 candidate set")
    actions[actions == 9] = paired.shape[1] - 1
    rows = np.arange(len(y))
    np.testing.assert_array_equal(paired[rows, actions], chosen)
    semantic = fields["standard_cues"][:, :8, 2].argmax(1) + 1
    shared = {
        "UGR-PV": chosen,
        "Persistence": fields["power"][:, -24:],
        "Plain": paired[:, 0],
        "Fixed": paired[:, -1],
        "Forced": paired[rows, top],
        "Profile": fields["reference"][:, :, 0],
        "Semantic": paired[rows, semantic],
    }
    return shared, paired[:, 1:9]


def process_region(args, region, outputs, coefs):
    base = args.ugr_root / region
    data = load_region(region, args.data_dir)
    names, seeds = data.names, SEEDS[region]
    tables = {b: {} for b in CONFIG}
    for mode in ("seen", "held"):
        grouped = {b: defaultdict(list) for b in CONFIG}
        day_arrays, site_arrays = [], []
        for held in [0] if mode == "seen" else range(1, len(names) + 1):
            fold = fold_name(held)
            group = fold if held else "sensitivity"
            _, _, idx = fold_indices(data, held)
            fields, use = issue_data(base / group, data, idx)
            x, w, s, d = [fields[t] for t in ("power", "weather", "site", "day")]
            y = data.y[idx]
            day_arrays.append(d)
            site_arrays.append(s)
            design = tree_features(data, idx)
            model = fit_proxy(data, region, held)
            proxy = model["coefficient"] * irradiance_temperature(w, region)
            coefs.append(dict(region=region, fold=fold, **model))
            fold_losses = {b: defaultdict(list) for b in CONFIG}
            raw_dir = args.output / "raw" / region / fold
            raw_dir.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                shared, items = internal_forecasts(base, group, seed, fields, use, y)
                shared["GHI_T"] = proxy
                record = dict(index=idx, day=d, site=s, y=y, Random_candidates=items, **shared)
                random_loss = np.mean([daily(y, items[:, j]) for j in range(8)], axis=0)
                folder = args.weights_root / region / fold / str(seed)
                weights = load_weights(folder, data, region, held, seed)
                for label, cfg in CONFIG.items():
                    forecasts = replay(weights, cfg, LABELS[label], x, w, design)
                    record.update({label + "_" + k: v for k, v in forecasts.items()})
                    forecasts.update(shared)
                    for method, forecast in forecasts.items():
                        fold_losses[label][method].append(daily(y, forecast))
                    fold_losses[label]["Random"].append(random_loss)
                    if region == "AU" and not held:
                        for case in ("2014-03-12", "2014-05-08"):
                            ix = (d == np.datetime64(case).astype(int)) & (s == 2)
                            examples = outputs[label]["examples"].setdefault(case, [])
                            examples.append(
                                [
                                    arr[ix][0].astype(float).tolist()
                                    for arr in (
                                        y,
                                        shared["UGR-PV"],
                                        shared["Plain"],
                                        shared["Fixed"],
                                        forecasts["TimeXer_PV"],
                                        shared["Persistence"],
                                    )
                                ]
                            )
                np.savez_compressed(raw_dir / f"{seed}.npz", **record)
            for label in CONFIG:
                for method, matrices in fold_losses[label].items():
                    grouped[label][method].append(np.stack(matrices))
            print(region, fold, "site-days", len(s), "beta", model["coefficient"], flush=True)
        for label in CONFIG:
            losses = {m: np.concatenate(v, axis=1) for m, v in grouped[label].items()}
            tables[label][mode] = summarize(
                losses, np.concatenate(site_arrays), np.concatenate(day_arrays), names, seeds
            )
    for label in CONFIG:
        outputs[label]["regions"][region] = tables[label]


def save_rows(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--weights-root", type=Path, default=ROOT / "baseline_weights")
    parser.add_argument("--ugr-root", type=Path, default=ROOT / "extra_results")
    parser.add_argument("--output", type=Path, default=ROOT / "baseline_results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    outputs = {k: dict(regions={}, examples={}, config=cfg) for k, cfg in CONFIG.items()}
    coefs = []
    for r in args.regions:
        process_region(args, r, outputs, coefs)
    save_rows(args.output / "irradiance_temperature_fits.csv", coefs)
    rows = []
    for label, out in outputs.items():
        out["ci_method"] = (
            "UGR-PV minus comparator (except forced_minus_random), paired daily MSE then MAE, "
            "unscaled, 95% percentile intervals, no multiplicity adjustment. "
            "Average over seeds before 2000 joint circular 7-calendar-day resamples "
            "with equal site weights."
        )
        for r, sets in out["regions"].items():
            for mode, groups in sets.items():
                for site, models in [("macro", groups["macro"]), *groups["sites"].items()]:
                    for key, rec in models.items():
                        if label == "S" and key not in EXT:
                            continue
                        ci_mse, ci_mae = rec["ci"]
                        rows.append(
                            dict(
                                region=r,
                                split=mode,
                                station=site,
                                configuration=label if key in EXT else "shared",
                                method=key,
                                site_days=rec["site_days"],
                                n_runs=1
                                if key in ("Persistence", "GHI_T", "Profile")
                                else rec["n"],
                                rmse=rec["after"][0],
                                mae=rec["after"][1],
                                sd_rmse=rec["sd"][0],
                                sd_mae=rec["sd"][1],
                                delta_daily_mse=rec["delta"][0],
                                delta_daily_mae=rec["delta"][1],
                                low95_delta_mse=ci_mse[0],
                                high95_delta_mse=ci_mse[1],
                                low95_delta_mae=ci_mae[0],
                                high95_delta_mae=ci_mae[1],
                            )
                        )
        (args.output / (label + ".json")).write_text(
            json.dumps(out, allow_nan=False, indent=2), "utf8"
        )
    save_rows(args.output / "baseline_errors_and_intervals.csv", rows)


if __name__ == "__main__":
    main()
