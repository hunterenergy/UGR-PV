"""Recompute UGR-PV and within-model controls for Tables 2–5, S2 and S3.

Run after training and the CPU replay. Raw prediction slots are [0, 1..K, F].
A random decision is evaluated by averaging the eight item losses on each
day, before taking the square root for a site's RMSE.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from extra_metrics import calibrate, decide, region_summary, summarize

LABELS = {"plain": "No knowledge", "fixed": "Fixed fusion", "semantic": "Relevance",
          "random": "Random", "forced": "Forced", "selected": "UGR-PV", "raw": "Profile only",
          "persistence": "Persistence", "no_moe": "Dense layers", "no_ia3": "Without IA3",
          "no_state": "State masked", "k8": "UGR-PV"}
ABLATIONS = ("no_moe", "no_ia3", "no_state")


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def arrays(p, keys=None):
    with np.load(p, allow_pickle=False) as u:
        return {k: u[k] for k in (u.files if keys is None else keys)}



def circular_weights(day, site):
    """Synchronized calendar sampling across sites, including dates without observations."""
    d = day.astype(np.int64)-int(day.min())
    n = int(d.max())+1
    starts = np.random.default_rng(20261226).integers(0, n, (2000, (n+6)//7, 1))
    sampled = ((starts+np.arange(7)) % n).reshape(2000, -1)[:, :n]
    count = np.stack([np.bincount(row, minlength=n) for row in sampled])[:, d]
    w = np.zeros(count.shape, dtype=float)
    for sid in np.unique(site):
        ix = site == sid
        den = count[:, ix].sum(1, keepdims=True)
        if np.any(den == 0):
            raise ValueError("One or more bootstrap samples omit a site")
        w[:, ix] = count[:, ix]/den
    return w/len(np.unique(site))


def paired_intervals(region, all_losses, sites):
    """First minus second. Average paired daily losses over seeds before resampling."""
    out = []
    for split in ("seen", "loso"):
        groups = ["sensitivity"] if split == "seen" else [f"held_{i+1}" for i in range(len(sites))]
        days, ids = [np.concatenate([all_losses[g][k] for g in groups]) for k in ["day", "site"]]
        w = circular_weights(days, ids)
        losses = {m: np.concatenate([all_losses[g][m] for g in groups])
                  for m in ("selected", "plain", "fixed", "random", "forced")}
        pairs = [("selected", k) for k in ("plain", "fixed", "random", "forced")]
        if split == "seen":
            for k in ABLATIONS:
                name = "sensitivity" if k == "no_state" else k
                for expected, field in [(days, "day"), (ids, "site"), (all_losses["sensitivity"]["y"], "y")]:
                    np.testing.assert_array_equal(expected, all_losses[name][field])
                losses[k] = all_losses[name][k]
                pairs.append(("selected", k))
            pairs.append(("forced", "random"))
        for first, second in pairs:
            delta = losses[first]-losses[second]
            bounds = np.percentile(w @ delta, [2.5, 97.5], axis=0)
            out.append(dict(region=region, split=split, first=LABELS[first], second=LABELS[second],
                            mse_low=bounds[0, 0], mse_high=bounds[1, 0],
                            mae_low=bounds[0, 1], mae_high=bounds[1, 1]))
    return out

def evaluate(base, group, seeds, votes, all_losses):
    """Recompute the calibration percentile and all pairwise controls from cached forecasts."""
    raw = base/group
    replay = base/"local_replay"/group
    x = arrays(raw/"inputs.npz", ["site", "day", "part", "index", "standard_ids",
                                          "standard_cues", "reference", "power"])
    for name in ("standard_ids", "standard_cues"):
        x[name] = x[name][:, :8]
    c, d, cd = x["part"] == 4, x["part"] == 5, x["part"] >= 4
    test = d[cd]
    runs = {}
    for seed in seeds:
        preds = arrays(raw/seed/"predictions.npz", ("paired", "y"))
        # Eight nested slots plus the common fixed profile in the last slot.
        p = preds["paired"][:, [0, 1, 2, 3, 4, 5, 6, 7, 8, -1]]
        local = replay/seed
        dec = arrays(local/"decisions.npz")
        for key in ("site", "day", "part", "index"):
            np.testing.assert_array_equal(x[key][cd], dec[key])
        runs[seed] = (p, preds["y"], arrays(local/"scores.npz"), dec)
    if group == "sensitivity":
        cases = ["k8", "no_state"]
    elif group.startswith("held_"):
        cases = ["loso"]
    else:
        cases = [group]
    result, stack = {}, {}
    for case in cases:
        fit = {s: (p[c], y[c], scores[case+"_top"][~test], scores[case+"_scores"][~test])
               for s, (p, y, scores, _) in runs.items()}
        plan = calibrate(x["site"][c], fit, 8)
        trials = {}
        for seed, (p, y, scores, dec) in runs.items():
            top, values = scores[case+"_top"], scores[case+"_scores"]
            tau = np.asarray(plan["tau"][seed])
            choices, report = decide(x, p, y, top, values, tau, 8, {})
            for key, actual in choices.items():
                np.testing.assert_array_equal(dec[case+"_"+key], actual)
            trials[seed] = report
            error = p[d].astype(float) - y[d, None].astype(float)
            losses = np.stack([(error**2).mean(2), np.abs(error).mean(2)], axis=2)
            ii = np.arange(d.sum())
            if case in ABLATIONS:
                chosen = {case: losses[ii, choices["action"][test]]}
            else:
                chosen = {"selected": losses[ii, choices["action"][test]], "plain": losses[:, 0],
                          "fixed": losses[:, -1], "random": losses[:, 1:-1].mean(1),
                          "forced": losses[ii, top[test]]}
            for key, values_by_day in chosen.items():
                stack.setdefault(key, []).append(values_by_day)
            if case == "k8":
                positive = (values[test] >= tau).sum(axis=1)
                np.testing.assert_array_equal(positive < 2, choices["action"][test] == 9)
                loss = losses[:, :, 0]
                difference = loss[np.arange(d.sum()), top[test]] - loss[:, -1]
                votes.extend(zip(positive, difference))
        result[case] = dict(quantile=plan["quantile"], **summarize(trials))
    all_losses[group] = {k: np.mean(v, axis=0) for k, v in stack.items()}
    all_losses[group].update(day=x["day"][d], site=x["site"][d], y=y[d])
    return result


def record(region, split, site, key, stats, q="", ref=None):
    row = dict(region=region, split=split, site=site, model=LABELS[key], seeds=stats["n"],
               percentile=q, rmse=stats["mean"][0], mae=stats["mean"][1],
               rmse_sd=stats["sd"][0], mae_sd=stats["sd"][1])
    for rate, label in [("adopt", "adoption"), ("harmful", "harm_0"), ("harmful_fixed", "harm_F")]:
        for moment in ("mean", "sd"):
            v = stats.get(rate, {}).get(moment)
            row[f"{label}_{moment}_pct"] = 100*v if v is not None else ""
    for j, metric in enumerate(["rmse", "mae"]):
        row[f"reduction_vs_plain_{metric}_pct"] = (
            100*(1-stats["mean"][j]/ref["mean"][j]) if ref else "")
    return row


def rows(base, region):
    spec = read(base/"spec.json")
    sites, seeds = spec["stations"], list(map(str, spec["seeds"]))
    votes, all_losses = [], {}
    names = ["sensitivity", "no_moe", "no_ia3"]+[f"held_{sid}" for sid in range(1, len(sites)+1)]
    groups = {name: evaluate(base, name, seeds, votes, all_losses) for name in names}
    # region_summary also expects the K=4 and K=16 cases, which are tabulated separately.
    allk = read(base/"local_replay/sensitivity/results.json")
    groups["sensitivity"].update({k: allk[k] for k in ["k4", "k16"]})
    summary = region_summary(sites, groups)
    seen = groups["sensitivity"]["k8"]
    controls = seen["summary"]
    errors = []
    for split, methods in [("seen", controls), ("loso", summary["loso"]),
                           ("ablation", summary["ablation"])]:
        for key, values in methods.items():
            if split == "ablation":
                q = values["q"]
            elif split == "seen" and key == "selected":
                q = seen["quantile"]
            else:
                q = ""
            errors.append(record(region, split, "all", key, values, q, methods.get("plain")))
            for i, site in enumerate(sites, 1):
                if split == "loso":
                    part = summary["target_sites"][site]
                    val, ref = part[key], part["plain"]
                    if key == "selected":
                        q = groups[f"held_{i}"]["loso"]["quantile"]
                else:
                    val = values["sites"][str(i)]
                    ref = controls["plain"]["sites"][str(i)] if split == "seen" else None
                errors.append(record(region, split, site, key, val, q, ref))
    decisions = []
    positive, diff = np.asarray(votes).T
    for group, mask in [("Fallback", positive < 2), ("Adopt", positive >= 2)]:
        decisions.append(dict(region=region, group=group, decisions=int(mask.sum()),
                              mean_mse_difference_x1e5=1e5*diff[mask].mean(),
                              win_pct=100*(diff[mask] < 0).mean()))
    changes = []
    for split, methods in [("seen", controls), ("loso", summary["loso"])]:
        e = {k: np.array(s["mean"]) for k, s in methods.items()}
        for first, second in [("fixed", "plain"), ("selected", "fixed"), ("selected", "plain"),
                              ("forced", "random"), ("selected", "forced")]:
            v = 100*(1-e[first]/e[second])
            changes.append(dict(region=region, split=split, first=LABELS[first], second=LABELS[second],
                                rmse_reduction_pct=v[0], mae_reduction_pct=v[1],
                                proportion_of_total_rmse_reduction_pct=(
                                    100*(e["plain"][0]-e["fixed"][0])/(e["plain"][0]-e["selected"][0])
                                    if first == "fixed" else "")))
    return errors, decisions, changes, paired_intervals(region, all_losses, sites)


def write(path, data):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, default=Path("tables"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    regions = [rows(args.root/"extra_results"/r, r) for r in ("AU", "CN", "RO")]
    for filename, sections in zip(("internal_errors", "fallback_decisions", "internal_changes", "internal_intervals"), zip(*regions)):
        combined = [row for section in sections for row in section]
        write(args.out/(filename+".csv"), combined)
        print(filename, len(combined))


if __name__ == "__main__":
    main()
