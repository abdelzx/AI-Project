"""Figures drawn with matplotlib.

Every function returns a matplotlib Figure.  The GUI puts the figure on a
canvas, the command line and the experiments save it as a PNG file.
"""

from matplotlib.figure import Figure

# one fixed colour, marker and line style per algorithm in every figure
STYLE = {
    "Greedy": {"color": "#00b894", "marker": "s", "linestyle": "--"},
    "GA": {"color": "#257de0", "marker": "o", "linestyle": "-"},
    "MA": {"color": "#f47230", "marker": "^", "linestyle": "-"},
}
TEXT = "#191919"
GRID = "#d9d9d9"


def _style_axes(ax, xlabel, ylabel, title=None):
    """Common look: light grid, no top/right border, labelled axes."""
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT)


def style_of(name):
    """Line style of an algorithm (grey for unknown names)."""
    return STYLE.get(name, {"color": "#666666", "marker": "x", "linestyle": ":"})


def _figure(fig, width, height):
    """A new figure, or the given one cleared (the GUI redraws into its canvas)."""
    if fig is None:
        return Figure(figsize=(width, height), dpi=100)
    fig.clear()
    return fig


def convergence_figure(curves, title=None, width=6.4, height=3.8, log_y=True, fig=None):
    """Best objective value against the number of evaluations.

    curves: dict name -> (list of evaluations, list of best f).  A curve with
    a single point (the greedy baseline) is drawn as a horizontal line.
    If fig is given, the plot is drawn into that figure.
    """
    fig = _figure(fig, width, height)
    ax = fig.add_subplot(111)
    x_max = max((xs[-1] for xs, _ in curves.values() if len(xs) > 1), default=1)
    for name, (xs, ys) in curves.items():
        st = style_of(name)
        if len(xs) > 1:
            ax.plot(xs, ys, color=st["color"], linestyle=st["linestyle"],
                    linewidth=2, label=name)
        else:
            ax.plot([0, x_max], [ys[0], ys[0]], color=st["color"],
                    linestyle=st["linestyle"], linewidth=2, label=name)
    if log_y:
        ax.set_yscale("log")
    _style_axes(ax, "Fitness evaluations", "Best f (lower is better)", title)
    if len(curves) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def boxplot_figure(samples, title=None, ylabel="Final f (lower is better)",
                   width=5.2, height=3.8, log_y=False, fig=None):
    """Box plot of the final objective values of repeated runs.

    samples: dict name -> list of values.  A single value (greedy) is drawn
    as one marker.  If fig is given, the plot is drawn into that figure.
    """
    fig = _figure(fig, width, height)
    ax = fig.add_subplot(111)
    names = list(samples)
    for pos, name in enumerate(names, 1):
        values = samples[name]
        st = style_of(name)
        if len(values) > 1:
            box = ax.boxplot([values], positions=[pos], widths=0.5,
                             patch_artist=True, showfliers=True)
            for patch in box["boxes"]:
                patch.set(facecolor=st["color"], alpha=0.35, edgecolor=st["color"])
            for part in ("whiskers", "caps", "medians"):
                for line in box[part]:
                    line.set(color=st["color"], linewidth=1.5)
            for flier in box["fliers"]:
                flier.set(marker="o", markersize=4, markeredgecolor=st["color"])
        else:
            ax.plot([pos], values, marker=st["marker"], markersize=9, color=st["color"])
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names)
    ax.set_xlim(0.4, len(names) + 0.6)
    if log_y:
        ax.set_yscale("log")
    _style_axes(ax, "", ylabel, title)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def message_figure(text, fig=None, width=5.0, height=3.2):
    """An empty plot area with a short text in the middle (used before a run)."""
    fig = _figure(fig, width, height)
    ax = fig.add_subplot(111)
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes,
            color="#666666")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_color(GRID)
    return fig


def lines_figure(series, xlabel, ylabel, title=None, width=5.6, height=3.8,
                 log_x=False, log_y=False, errors=None, xticks=None):
    """Several algorithms on the same axes, for example time against teams.

    series: dict name -> (xs, ys);  errors: optional dict name -> list of
    standard deviations drawn as error bars.
    """
    fig = Figure(figsize=(width, height), dpi=100)
    ax = fig.add_subplot(111)
    for name, (xs, ys) in series.items():
        st = style_of(name)
        if errors and name in errors:
            ax.errorbar(xs, ys, yerr=errors[name], color=st["color"],
                        marker=st["marker"], linestyle=st["linestyle"],
                        linewidth=2, markersize=7, capsize=3, label=name)
        else:
            ax.plot(xs, ys, color=st["color"], marker=st["marker"],
                    linestyle=st["linestyle"], linewidth=2, markersize=7, label=name)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if xticks:
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(t) for t in xticks])
        ax.minorticks_off() if log_x else None
    _style_axes(ax, xlabel, ylabel, title)
    if len(series) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def save_figure(fig, path, dpi=300):
    """Save a figure as a PNG file (300 DPI by default, as the report needs)."""
    fig.savefig(path, dpi=dpi)
