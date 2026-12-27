"""Reproduce Figs. 2, 3, 4, S1 and S2 from src/replay_baselines.py and src/sensitivity.py.

The plotting code uses matplotlib, numpy and the Python standard library.
The two example days are at Australian site Z2. The fixed-only strategy has
no item harm rate. Blank cells remain undefined throughout the plots.
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

regions = ["AU", "CN", "RO"]
region_label = ["Australia", "China", "Romania"]
dates = ["2014-03-12", "2014-05-08"]


def read_rows(path, keys):
    index = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            if key in index:
                raise ValueError(f"Duplicate row {key}")
            index[key] = row
    return index


def read_curves(baselines):
    raw = json.loads(baselines.read_text(encoding="utf-8-sig"))["examples"]
    curves = {}
    for day in dates:
        # Observation, UGR-PV, no knowledge, fixed fusion, TimeXer-PV and persistence.
        x = np.asarray(raw[day], dtype=float)
        if x.shape != (5, 6, 24) or not np.isfinite(x).all():
            raise ValueError(f"Incorrect Z2 example data for {day}")
        np.testing.assert_array_equal(x[:, 0], np.broadcast_to(x[0, 0], (5, 24)))
        curves[day] = x.mean(0)
    return curves


def read_summaries(analysis):
    decisions = read_rows(analysis / "figure3_votes.csv", ["region", "votes"])
    sensitivity = read_rows(analysis / "sensitivity.csv", ["region", "series", "label"])
    data = {}
    for r in regions:
        v = [decisions[(r, name)] for name in ["fallback", "adoption", "0", "1", "2", "3", "4", "5"]]
        votes = np.asarray(
            [
                [int(row["n"]), float(row["top_minus_F_MSE_1e5"] or "nan"), float(row["top_wins_pct"] or "nan")]
                for row in v
            ]
        )
        np.testing.assert_array_equal(votes[:2, 0], [votes[2:4, 0].sum(), votes[4:, 0].sum()])
        fields = ["rmse", "mae", "adoption_pct", "harm_vs_0_pct"]

        def point(series, label):
            row = sensitivity[(r, series, label)]
            return [[float(row[key + "_" + s] or "nan") for key in fields] for s in ("mean", "sd")]

        k = np.array([point("K", x) for x in ("4", "8", "16")])
        thresholds = ["forced", "P10", "P20", "P30", "fixed"]
        q = np.array([point("threshold", x) for x in thresholds])
        if not np.isnan(q[-1, :, -1]).all():
            raise ValueError("Item harm is undefined for fixed fusion")
        chosen = "P" + sensitivity[(r, "K", "8")]["calibration_percentile"]
        pos = thresholds.index(chosen)
        np.testing.assert_allclose(k[1], q[pos])
        data[r] = dict(vote=votes, candidates=k, thresholds=q, choice=pos)
    return data


ink = "#1E303E"
axis = "#687982"
grid = "#DEE5E8"
blue = "#376C93"
warm = "#B3663A"
mint = "#31766D"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.64,
        "axes.edgecolor": axis,
        "axes.labelsize": 8.45,
        "axes.labelcolor": ink,
        "axes.labelpad": 4,
        "text.color": ink,
        "xtick.color": axis,
        "ytick.color": axis,
        "xtick.labelcolor": ink,
        "ytick.labelcolor": ink,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.handletextpad": 0.55,
        "legend.borderaxespad": 0,
        "legend.borderpad": 0,
        "grid.color": grid,
        "grid.linewidth": 0.48,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 145,
        "pdf.fonttype": 42,
        "savefig.pad_inches": 0,
        "savefig.bbox": None,
        "savefig.facecolor": "white",
        "path.simplify": False,
    }
)
W = 466.59


def new(h):
    return plt.figure(figsize=(W / 72, h / 72))


def text(fig, x, y, s, bold=False, size=8.8, color=ink, ha="left"):
    fig.text(
        x / W,
        1 - y / (fig.get_figheight() * 72),
        s,
        ha=ha,
        va="center",
        fontsize=size,
        weight="bold" if bold else "normal",
        color=color,
    )


def ax(fig, x, y, w, h):
    z = fig.get_figheight() * 72
    a = fig.add_axes((x / W, 1 - (y + h) / z, w / W, h / z))
    a.grid(axis="y")
    return a


def done(fig, name):
    fig.canvas.draw()
    fig.savefig(out / (name + ".pdf"), format="pdf", metadata={"Creator": "Matplotlib", "Title": name})
    plt.close(fig)


def expand_y(a, values):
    """Keep the paper's limits unless new forecasts or error bars extend beyond them."""
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return
    lo, hi = a.get_ylim()
    low, high = valid.min(), valid.max()
    if low <= lo or high >= hi:
        pad = 0.05 * (max(high, hi) - min(low, lo))
        a.set_ylim(min(lo, low - pad), max(hi, high + pad))
        a.yaxis.set_major_locator(MaxNLocator(nbins=5))


def makecase():
    fig = new(302)
    styles = [
        ("Observed", ink, "-", 1.28, "o", 5),
        ("UGR-PV", blue, "-", 1.28, "s", 6),
        ("Without knowledge", warm, (0, (4.6, 2.3)), 1.03, None, 3),
        ("Fixed fusion", mint, (0, (5, 1.8, 1, 1.8)), 1.04, "^", 6.5),
        ("TimeXer-PV", "#89729C", (0, (2.2, 1.6)), 1.06, None, 2),
        ("Persistence", "#838E93", (0, (1, 1.45)), 1.12, None, 1),
    ]
    for ix, (date, slabel) in enumerate(zip(dates, ["12 March 2014", "8 May 2014"])):
        y = 33 + 122 * ix
        a = ax(fig, 38, y, 422, 103)
        text(fig, 3, y - 8.1, "(" + chr(97 + ix) + ")", True, 9.15)
        text(fig, 38, y - 8.1, slabel, True, 8.45)
        a.set_xlim(0.65, 24.35)
        a.set_ylim(-0.045, 0.89)
        a.set_yticks(np.arange(0, 0.81, 0.2))
        expand_y(a, list(curves.values()))
        a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        a.set_ylabel("Normalized power")
        a.set_xticks([1] + list(range(2, 25, 2)))
        a.set_xticks(np.arange(1, 25, 1), minor=True)
        if ix == 0:
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel("Forecast step (h)")
        handles = []
        for no, (lab, color, ls, lw, marker, z) in enumerate(styles):
            syms = dict(
                marker=marker,
                ms=3.2 if no in [1, 3] else 2.8,
                mfc="white" if no != 0 else color,
                mec=color,
                mew=0.78,
            )
            kw = dict(color=color, ls=ls, lw=lw, zorder=z, **syms)
            a.plot(
                np.arange(1, 25),
                curves[date][no],
                markevery=(
                    [1, 3, 5, 7, 21, 23]
                    if no == 1
                    else [0, 2, 4, 6, 20, 22]
                    if no == 3
                    else [j for j in range(24) if j < 8 or j >= 20]
                ),
                **kw,
            )
            handles.append(Line2D([], [], label=lab, **kw))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.987),
        ncol=6,
        handlelength=2.15,
        columnspacing=1.33,
        fontsize=7.65,
    )
    done(fig, "Fig2")


rgsty = [(blue, "o"), (warm, "s"), (mint, "^")]


def makevotes():
    fig = new(191)
    a = ax(fig, 42, 31, 213, 125)
    b = ax(fig, 306, 31, 154, 125)
    a.set(
        xlim=(-0.48, 5.48),
        ylim=(-227, 187),
        xticks=range(6),
        yticks=[-200, -100, 0, 100],
        ylabel="Mean ΔMSE (×10⁵)",
        xlabel="Votes for the top candidate",
    )
    b.set(
        xlim=(-0.48, 1.48),
        ylim=(0, 100),
        xticks=[0, 1],
        yticks=[0, 20, 40, 60, 80, 100],
        ylabel="Top candidate win rate (%)",
    )
    b.set_xticklabels(["Fallback\n(0–1 votes)", "Adoption\n(2–5 votes)"])
    expand_y(a, [data[r]["vote"][2:, 1] for r in regions])
    expand_y(b, [data[r]["vote"][:2, 2] for r in regions])
    a.axhline(0, color=axis, linewidth=0.75)
    a.axvline(1.5, color=axis, linewidth=0.75, ls=(0, (4, 3)))
    b.axhline(50, color=axis, linewidth=0.68, ls=(0, (4, 3)))
    text(fig, 3, 20, "(a)", True, 9.25)
    text(fig, 269, 20, "(b)", True, 9.25)
    handles = []
    for ix, (r, lab, (clr, m)) in enumerate(zip(regions, region_label, rgsty)):
        votes = np.asarray(data[r]["vote"])
        kw = dict(marker=m, markeredgecolor="white", markeredgewidth=0.5, color=clr, ls="none", ms=5.7)
        a.plot(np.arange(6) + 0.165 * (ix - 1), votes[2:, 1], **kw)
        b.plot(np.arange(2) + 0.222 * (ix - 1), votes[:2, 2], **kw)
        for j, v in enumerate(votes[:2, 2]):
            if not np.isfinite(v):
                continue
            above = v < 15 or (j == 1 and v <= 85)
            b.annotate(
                f"{v:.1f}",
                xy=(j + 0.222 * (ix - 1), v),
                xytext=(0, 5.4 if above else -6.3),
                textcoords="offset points",
                ha="center",
                va="bottom" if above else "top",
                fontsize=7.3,
                color=clr,
            )
        handles.append(Line2D([], [], label=lab, **kw))
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.989),
        handlelength=1.1,
        columnspacing=2,
    )
    done(fig, "Fig3")


def make_sens(r, name):
    fig = new(321)
    d = data[r]
    v4, vq = d["candidates"], d["thresholds"]
    series = np.concatenate((v4, vq), axis=0)
    spread = np.nan_to_num(series[:, 1], nan=0.0)
    bounds = np.stack((series[:, 0] - spread, series[:, 0] + spread))
    ylims = {
        "AU": (0.032, 0.088, np.arange(0.04, 0.09, 0.01)),
        "CN": (0.05, 0.12, np.arange(0.05, 0.121, 0.01)),
        "RO": (0.043, 0.117, np.arange(0.05, 0.116, 0.01)),
    }
    styles = [(blue, "o", "-"), (warm, "s", (0, (4, 2.4)))]
    for j in [0, 1]:
        x = 36 if j == 0 else 275
        w = 187 if j == 0 else 180
        lg = []
        desc = ["RMSE", "MAE"] if not j else ["Knowledge adoption", "Harmful adoption"]
        for lab, (col, m, ls) in zip(desc, styles):
            lg.append(Line2D([], [], color=col, marker=m, ls=ls, markersize=4.0, linewidth=1.15, label=lab))
        fig.legend(
            handles=lg,
            loc="upper center",
            bbox_to_anchor=((x + w / 2 - (3 if j else 0)) / W, 0.988),
            ncol=2,
            fontsize=7.7,
            columnspacing=1.7 if j == 0 else 1.5,
            handlelength=1.85,
        )
        for i in [0, 1]:
            frame = vq if i else v4
            h = 103
            y = 30 + i * 151
            a = ax(fig, x, y, w, h)
            text(fig, x - 33, y - 7.2, "(" + chr(97 + i * 2 + j) + ")", True, 9.15)
            a.set_xticks(range(len(frame)))
            if i:
                a.set_xticklabels(["Forced", "P10", "P20", "P30", "Fixed"])
                a.set_xlim(-0.38, 4.38)
                a.set_xlabel("Knowledge-use threshold")
            else:
                a.set_xticklabels(["4", "8", "16"])
                a.set_xlim(-0.34, 2.34)
                a.set_xlabel("Number of retrieved candidates")
            if j:
                a.set_ylabel("Percentage (%)")
                a.set_ylim(-4, 105)
                a.set_yticks(range(0, 101, 20))
            else:
                low, high, ticks = ylims[r]
                a.set_ylabel("RMSE / MAE")
                a.set_ylim(low, high)
                a.set_yticks(ticks)
                a.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            expand_y(a, bounds[:, :, 2 * j : 2 * j + 2])
            for k, (clr, m, ls) in enumerate(styles):
                xx = np.arange(len(frame))
                means = frame[:, 0, 2 * j + k]
                sd = frame[:, 1, 2 * j + k]
                lineidx = slice(1, 4) if i else slice(None)
                a.plot(xx[lineidx], means[lineidx], color=clr, lw=1.15, ls=ls, zorder=2)
                mask = (sd > 0) & np.isfinite(means)
                a.errorbar(
                    xx[mask],
                    means[mask],
                    yerr=sd[mask],
                    fmt="none",
                    ecolor=clr,
                    elinewidth=0.77,
                    capthick=0.77,
                    capsize=3.25,
                    zorder=1,
                )
                for n, (xv, yv) in enumerate(zip(xx, means)):
                    hollow = n == (d["choice"] if i else 1)
                    if np.isfinite(yv):
                        a.plot(
                            [xv],
                            [yv],
                            marker=m,
                            ms=4.95 if hollow else 4.0,
                            ls="none",
                            mec=clr,
                            mew=1.05 if hollow else 0.6,
                            mfc="white" if hollow else clr,
                            zorder=3,
                        )
    done(fig, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, default=Path("baseline_results/R.json"))
    parser.add_argument("--analysis", type=Path, default=Path("analysis"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--summaries-only", action="store_true",
                        help="Draw Figs. 3, 4, S1 and S2 from the two summary CSVs without hourly curves.")
    args = parser.parse_args()
    data = read_summaries(args.analysis)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.summaries_only:
        curves = read_curves(args.baselines)
        makecase()
    makevotes()
    for r, name in zip(regions, ["Fig4", "FigS1", "FigS2"]):
        make_sens(r, name)
