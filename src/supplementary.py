"""Recompute Tables S6 and S7 with synchronized paired calendar resampling."""

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from run_ab import SEEDS, ROOT

ARMS = ("No knowledge", "Fixed fusion", "Forced adoption", "UGR-PV")
SITES = {"AU": ["Z1", "Z2", "Z3"], "CN": ["station01", "station04"], "RO": ["a", "b"]}
GROUPS = {"New": ["new"], "Earlier": ["old"], "All eight": ["new", "old"]}
NBOOT = 2000


def timing(root, region):
    folder = root / "extra_results" / region / "sensitivity"
    with np.load(folder / "inputs.npz") as x:
        mask = x["part"] == 5
        sites, days = x["site"][mask], x["day"][mask]
    errors = []
    flags = []
    for seed in SEEDS[region]:
        run = folder / str(seed)
        with np.load(run / "predictions.npz") as pred, np.load(run / "decisions.npz") as dec:
            d = dec["part"] == 5
            np.testing.assert_array_equal(dec["day"][d], days)
            np.testing.assert_array_equal(dec["site"][d], sites)
            p = pred["paired"][mask][:, [0, 1, 2, 3, 4, 5, 6, 7, 8, -1]]
            i = np.arange(len(days))
            top = pred["k8_top"][d]
            action = dec["k8_action"][d]
            np.testing.assert_array_equal(action, np.where(action == 9, 9, top))
            np.testing.assert_array_equal(dec["k8_forecast"][d], p[i, action])
            errors.append(
                np.stack([p[:, 0], p[:, 9], p[i, top], p[i, action]])
                - pred["y"][mask].astype(float)
            )
            flags.append(action != 9)
    return sites, days, np.stack(errors), np.stack(flags)


def transfer(cache, groups, archive):
    keys = [g + "_" + archive for g in groups]
    sites = np.concatenate([cache[k + "_site"] for k in keys])
    dates = np.concatenate([cache[k + "_day"] for k in keys])
    errors = np.stack(
        [np.concatenate([cache[k + "_" + str(seed)] for k in keys], axis=1) for seed in SEEDS["CN"]]
    )
    flags = np.concatenate([cache[k + "_action"] != 9 for k in keys], axis=1)
    return sites, dates, errors, flags


def frequencies(n):
    starts = np.random.default_rng(20261226).integers(0, n, (NBOOT, (n + 6) // 7))
    days = ((starts[:, :, None] + np.arange(7)) % n).reshape(NBOOT, -1)[:, :n]
    return np.vstack([np.ones(n)] + [np.bincount(v, minlength=n) for v in days])


def summarize(data, region=None):
    sites, days, err, used = data
    np.testing.assert_array_equal(err[:, 3], np.where(used[:, :, None], err[:, 2], err[:, 1]))
    if not np.isfinite(err).all() or len(set(zip(sites, days))) != len(days):
        raise ValueError("Check paired evaluation windows")
    loss = np.stack([(err**2).mean(-1), np.abs(err).mean(-1)], -1)
    if region:
        start, end = days.min(), days.max()
    else:
        start, end = np.array(["2019-04-03", "2019-06-12"], dtype="datetime64[D]").astype(int)
    counts = frequencies(int(end - start + 1))
    points = []
    samples = []
    good = np.ones(len(counts), bool)
    for station in np.unique(sites):
        ix = sites == station
        n = int(ix.sum())
        # Draw the same calendar blocks across sites, omitting missing dates per site.
        w = counts[:, days[ix] - start]
        good &= w.sum(1) > 0
        w = w / w.sum(1, keepdims=True).clip(min=1)
        subset = loss[:, :, ix]
        avg = (w @ subset.reshape(-1, n, 2)).reshape(len(used), 4, len(w), 2)
        # Recompute the fixed-count random-day expectation per site and seed in each draw.
        rate = (w @ used[:, ix].astype(float).T).T
        random = avg[:, 1] + rate[:, :, None] * (avg[:, 2] - avg[:, 1])
        samples.append(np.concatenate([avg, random[:, None]], axis=1).mean(0))
        rmse = np.sqrt(subset[..., 0].mean(-1)).mean(0)
        name = SITES[region][station - 1] if region else f"station{station:02d}"
        points.append((name, n, rmse, samples[-1][:, 0], used[:, ix].mean() * 100))
    points.append(("All", len(days), *(np.mean(x, axis=0) for x in list(zip(*points))[2:])))
    return points, np.mean(samples, axis=0)[:, good]


def interval(table, reg, group, lib, n, comparison, delta):
    q = np.percentile(delta[1:], [2.5, 97.5], axis=0)
    return [
        table,
        reg,
        group,
        lib,
        n,
        comparison,
        len(delta) - 1,
        *np.vstack([delta[0], q]).T.ravel(),
    ]


def write(out, filename, columns, rows):
    with (out / filename).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns.split(","))
        w.writerows(rows)


def report(root, out, cache=None):
    out.mkdir(exist_ok=True, parents=True)
    rows6, rows7, intervals = [], [], []
    for reg in SITES:
        pts, draw = summarize(timing(root, reg), reg)
        for site, n, _, loss, pct in pts:
            gain = 100 * (1 - loss[3] / loss[4])
            rows6.append(
                [
                    reg,
                    site,
                    n,
                    len(SEEDS[reg]),
                    pct,
                    loss[3, 0],
                    loss[4, 0],
                    gain[0],
                    loss[3, 1],
                    loss[4, 1],
                    gain[1],
                ]
            )
        intervals.append(
            interval(
                "S6",
                reg,
                "Original",
                "",
                pts[-1][1],
                "UGR-PV minus random timing",
                draw[3] - draw[4],
            )
        )
    write(
        out,
        "S6_adoption_dates.csv",
        "dataset,site,site_days,seeds,site_macro_adoption_pct,ugr_daily_mse,random_daily_mse,mse_reduction_pct,ugr_mae,random_mae,mae_reduction_pct",
        rows6,
    )
    if cache is not None:
        from hebei import POWER_MW

        for group, keys in GROUPS.items():
            for archive in ("source", "local"):
                data = transfer(cache, keys, archive)
                pts, draw = summarize(data)
                if archive == "source":
                    src, source = data, draw
                else:
                    for a, b in zip(src[:2], data[:2]):
                        np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(src[2][:, 0], data[2][:, 0])
                for site, n, rmse, loss, _ in pts:
                    if site != "All" and group == "All eight":
                        continue
                    st = int(site[-2:]) if site != "All" else None
                    capacity = POWER_MW[st] if st is not None else ""
                    length = (
                        294
                        if archive == "source"
                        else (cache["archive_days"][st] if st is not None else "")
                    )
                    for j, method in enumerate(ARMS):
                        rows7.append(
                            [
                                group,
                                archive,
                                site,
                                n,
                                capacity,
                                length,
                                len(SEEDS["CN"]),
                                method,
                                rmse[j],
                                loss[j, 1],
                                loss[j, 0],
                            ]
                        )
                for j, method in enumerate(ARMS[:3]):
                    intervals.append(
                        interval(
                            "S7",
                            "CN",
                            group,
                            archive,
                            pts[-1][1],
                            "UGR-PV minus " + method.lower(),
                            draw[3] - draw[j],
                        )
                    )
            for j in (1, 2, 3):
                intervals.append(
                    interval(
                        "S7",
                        "CN",
                        group,
                        "both",
                        pts[-1][1],
                        ARMS[j] + " (local minus source)",
                        draw[j] - source[j],
                    )
                )
        write(
            out,
            "S7_Hebei_stations.csv",
            "group,archive,site,site_days,capacity_MW,matching_archive_days,seeds,method,rmse,mae,daily_mse",
            rows7,
        )
    write(
        out,
        "S6_S7_paired_intervals.csv" if cache is not None else "S6_paired_intervals.csv",
        "table,dataset,group,archive,site_days,comparison,replicates,daily_mse_difference,daily_mse_low95,daily_mse_high95,daily_mae_difference,daily_mae_low95,daily_mae_high95",
        intervals,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "analysis")
    cli.add_argument(
        "--hebei", type=Path, help="Paired errors from hebei.py. Omit to run S6 alone."
    )
    args = cli.parse_args()
    if args.hebei:
        with np.load(args.hebei, allow_pickle=False) as cache:
            report(ROOT, args.out, cache)
    else:
        report(ROOT, args.out)
