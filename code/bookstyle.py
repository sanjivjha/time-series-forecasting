"""House figure style for the book's figures.

Usage:
    from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, LIGHT
    apply()
    fig, ax = new_fig()
    ... plot ...
    finish(fig, ax, title='Takeaway sentence as the title', subtitle='Dataset, what is shown',
           path='images/ch03_fig_01.png')
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BLUE, GREY, ORANGE, GREEN, LIGHT, INK, MUTED = (
    "#2f6fdf", "#6b6b6b", "#e8643a", "#22a979", "#c9c9bd", "#1b1b1b", "#7a7a7a")
PALETTE = [BLUE, ORANGE, GREEN, GREY, "#8e6bd1", "#c9a227"]


def apply():
    fams = {f.name for f in font_manager.fontManager.ttflist}
    font = "Inter" if "Inter" in fams else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": font, "font.size": 11, "axes.titlesize": 14, "axes.labelsize": 12,
        "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3",
        "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": "#5a5a5a",
        "ytick.color": "#5a5a5a", "axes.labelcolor": INK, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE), "lines.linewidth": 2.4,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.facecolor": "white",
    })


def new_fig(nrows=1, ncols=1, w=6.9, h=4.6, **kw):
    return plt.subplots(nrows, ncols, figsize=(w, h), **kw)


def finish(fig, ax, title, subtitle, path):
    """Bold takeaway title and grey subtitle, left-aligned above the plot; saves PNG and closes."""
    fig.text(0.075, 0.975, title, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.075, 0.915, subtitle, ha="left", va="top", fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(path)
    plt.close(fig)
