"""Figures of the report, drawn from the CSV files that "main.py study" writes.

    python main.py figures [--results data/results] [--out figures]

Every figure shows all algorithms on the same axes.
"""

import csv
import math
import os

from matplotlib.figure import Figure

from plots import GRID, TEXT, style_of
from stats import mean, std_dev

ALGS = ("Greedy", "GA", "MA")


def read_csv(path):
    """List of dictionaries, one per line of a CSV file."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _axes(ax, xlabel, ylabel, title=None):
    """Common look of all axes: labels, light grid, no top and right border."""
    ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def load_runs(results):
    """All runs of the main and the scalability experiment with their times."""
    rows = []
    for name in ("main", "scaling"):
        runs = read_csv(os.path.join(results, name + "_runs.csv"))
        times = read_csv(os.path.join(results, name + "_times.csv"))
        for run, t in zip(runs, times):
            assert (run["teams"], run["algorithm"], run["seed"]) == (
                t["teams"], t["algorithm"], t["seed"])
            run["time_s"] = float(t["time_s"])
            rows.append(run)
    return rows


def group(rows, teams, alg, max_seed=None):
    """Runs of one algorithm on one size (optionally only the first seeds)."""
    return [r for r in rows if int(r["teams"]) == teams and r["algorithm"] == alg
            and (max_seed is None or int(r["seed"]) <= max_seed)]


def convergence(results, path):
    """Mean best f against evaluations for 8, 12 and 16 teams."""
    curves = read_csv(os.path.join(results, "main_curves.csv"))
    fig = Figure(figsize=(9.0, 3.0), dpi=100)
    for k, teams in enumerate((8, 12, 16), 1):
        ax = fig.add_subplot(1, 3, k)
        x_max = 0
        for alg in ("GA", "MA"):
            pts = [c for c in curves if int(c["teams"]) == teams and c["algorithm"] == alg]
            xs = [int(c["evaluations"]) for c in pts]
            ys = [float(c["mean_best_f"]) for c in pts]
            st = style_of(alg)
            ax.plot(xs, ys, color=st["color"], linestyle=st["linestyle"], linewidth=1.8,
                    label=alg)
            x_max = max(x_max, xs[-1])
        greedy = [c for c in curves if int(c["teams"]) == teams and c["algorithm"] == "Greedy"]
        st = style_of("Greedy")
        ax.plot([0, x_max], [float(greedy[-1]["mean_best_f"])] * 2, color=st["color"],
                linestyle=st["linestyle"], linewidth=1.8, label="Greedy")
        ax.set_yscale("log")
        _axes(ax, "Fitness evaluations", "Mean best f" if k == 1 else "", "%d teams" % teams)
        ax.set_xticks([0, 20000, 40000, 60000])
        ax.set_xticklabels(["0", "20k", "40k", "60k"])
        if k == 3:
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def boxplots(results, path):
    """Final f of the 30 runs for 8, 12 and 16 teams (greedy as one marker)."""
    rows = load_runs(results)
    fig = Figure(figsize=(9.0, 3.0), dpi=100)
    for k, teams in enumerate((8, 12, 16), 1):
        ax = fig.add_subplot(1, 3, k)
        for pos, alg in enumerate(ALGS, 1):
            values = [int(r["f"]) for r in group(rows, teams, alg)]
            st = style_of(alg)
            if len(values) == 1:
                ax.plot([pos], values, marker=st["marker"], markersize=8, color=st["color"])
                continue
            box = ax.boxplot([values], positions=[pos], widths=0.55, patch_artist=True)
            for patch in box["boxes"]:
                patch.set(facecolor=st["color"], alpha=0.35, edgecolor=st["color"])
            for part in ("whiskers", "caps", "medians"):
                for line in box[part]:
                    line.set(color=st["color"], linewidth=1.4)
            for flier in box["fliers"]:
                flier.set(marker="o", markersize=3, markeredgecolor=st["color"])
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(ALGS)
        ax.set_xlim(0.4, 3.6)
        ax.set_yscale("log")
        _axes(ax, "", "Final f (log scale)" if k == 1 else "", "%d teams" % teams)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def scaling(results, path):
    """Time, memory and solution quality against the number of teams."""
    rows = load_runs(results)
    memory = read_csv(os.path.join(results, "memory.csv"))
    sizes = sorted({int(r["teams"]) for r in rows})
    fig = Figure(figsize=(9.0, 3.1), dpi=100)
    ax_time = fig.add_subplot(1, 3, 1)
    ax_mem = fig.add_subplot(1, 3, 2)
    ax_f = fig.add_subplot(1, 3, 3)
    for alg in ALGS:
        st = style_of(alg)
        kw = dict(color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                  linewidth=1.8, markersize=5, label=alg)
        seeds = None if alg == "Greedy" else 10
        times = [mean([r["time_s"] for r in group(rows, n, alg, seeds)]) for n in sizes]
        quality = [mean([int(r["f"]) / int(r["teams"]) / (int(r["teams"]) - 1)
                         for r in group(rows, n, alg, seeds)]) for n in sizes]
        mem = {int(m["teams"]): float(m["peak_mb"]) for m in memory
               if m["algorithm"] == alg}
        mem_sizes = [n for n in sizes if n in mem]        # memory: 4 to 20 teams
        ax_time.plot(sizes, times, **kw)
        ax_mem.plot(mem_sizes, [mem[n] for n in mem_sizes], **kw)
        ax_f.plot(sizes, quality, **kw)
    for ax in (ax_time, ax_mem, ax_f):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes])
        ax.minorticks_off()
    _axes(ax_time, "Teams n", "Mean time per run (s)", "Time")
    _axes(ax_mem, "Teams n", "Peak memory (MB)", "Memory")
    _axes(ax_f, "Teams n", "Mean f per game", "Solution quality")
    ax_time.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def fit_power(xs, ys):
    """Least-squares slope and factor of y = c * x^k on log-log axes."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = mean(lx), mean(ly)
    k = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
    return k, math.exp(my - k * mx)


def evaluation_time(results, path):
    """Measured time of one full and one incremental evaluation against n."""
    rows = read_csv(os.path.join(results, "eval_time.csv"))
    ns = [int(r["teams"]) for r in rows]
    full = [float(r["full_eval_us"]) for r in rows]
    part = [float(r["partial_eval_us"]) for r in rows]
    fig = Figure(figsize=(5.4, 3.3), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot(ns, full, color="#257de0", marker="o", linewidth=1.8, markersize=5,
            label="full evaluation (measured)")
    ax.plot(ns, part, color="#f47230", marker="^", linewidth=1.8, markersize=5,
            label="incremental evaluation (measured)")
    # theoretical shapes, scaled to pass through the measurement at n = 16
    ref = ns.index(16)
    theory_full = [full[ref] * (n * n * math.log2(n)) / (256 * 4) for n in ns]
    theory_part = [part[ref] * (n * math.log2(n)) / (16 * 4) for n in ns]
    ax.plot(ns, theory_full, color="#666666", linestyle=":", linewidth=1.3,
            label="c1 * n^2 log n")
    ax.plot(ns, theory_part, color="#666666", linestyle="--", linewidth=1.3,
            label="c2 * n log n")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    _axes(ax, "Teams n", "Time of one evaluation (microseconds)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def make_all(results, out):
    """Write every figure of the report into the folder ``out``."""
    os.makedirs(out, exist_ok=True)
    convergence(results, os.path.join(out, "convergence.png"))
    boxplots(results, os.path.join(out, "boxplots.png"))
    scaling(results, os.path.join(out, "scaling.png"))
    evaluation_time(results, os.path.join(out, "evaluation_time.png"))
