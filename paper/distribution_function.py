"""Toy kinetic solver steps: a continuous (NBE) h against a binned method-of-lines h. Each step
builds h_target at a few y, with MC scatter on the update, and the next h lands on it; steps of 0.2
in log x; analytic. Writes distribution_function.pdf (NBE and binned at two steps) and
distribution_function.gif (all steps, side by side) and distribution_function_nbe.gif (NBE only).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from style import save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))

# toy evolution over log x: a fraction D_MAX * s(log x) of a thermal population moves into a
# Gaussian line at Y_LINE
LOGX_RANGE = (-1.0, 1.0)
S_SLOPE = 1.6
D_MAX = 0.5
Y_LINE = 6.0
W_LINE = 1.3
N_EQ = 1.5 * 1.2020569031595942  # int dy y^2 / (e^y + 1)

DLOGX = 0.2
PAGE_STEPS = (3, 7)
N_PTS = 24
MC_SIGMA = 0.05  # relative, on the update
SEED = 3

XLIM = (0.0, 12.0)
YLIM = (0.0, 0.62)
N_Y = 1201
EDGES = np.linspace(*XLIM, N_PTS + 1)
CENTRES = 0.5 * (EDGES[1:] + EDGES[:-1])
H_COLOR = "black"
UPDATE_COLOR = "crimson"
LW = 1.9
NEXT = dict(color=H_COLOR, lw=1.4, ls=(0, (4, 2.5)), zorder=3.5)  # h_{n+1}, the learned target
UPDATE = dict(color=UPDATE_COLOR, lw=2.4, solid_capstyle="butt", zorder=4)
NAMES = dict(neural="NBE", binned="Method of Lines")
NAME_POS = (0.96, 0.95)
LOGX_POS = (0.04, 0.95)
XLABEL = r"$y$"
YLABEL = r"$h = y^2 f(y)$"
YLABEL_X = -0.18
YLABEL_Y = 0.5

# equilibrium.py's page 1 geometry
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)

GIF_FIGSIZE = (11.2, 3.92)
GIF_MARGINS = dict(left=0.1, right=0.985, top=0.919, bottom=0.194, wspace=0.22)
GIF_DPI = 150
GIF_FPS = 1  # one frame per step
GIF_END_EXTRA = 1  # extra frames on the last step
use_house_style(FONTSIZE)


def s(logx):
    return 0.5 * (1.0 + np.tanh(S_SLOPE * logx))


def h_eq(y):
    return y**2 / (np.exp(y) + 1.0)


def dh(y):
    """Number-conserving shift from h_eq into the line."""
    line = N_EQ / (np.sqrt(2.0 * np.pi) * W_LINE) * np.exp(-0.5 * ((y - Y_LINE) / W_LINE) ** 2)
    return D_MAX * (line - h_eq(y))


def h_toy(y, logx):
    return h_eq(y) + s(logx) * dh(y)


def sample_y(u, logx):
    """Inverse-CDF map of uniforms u onto the density h(., logx) on XLIM."""
    y = np.linspace(*XLIM, N_Y)
    cdf = np.cumsum(h_toy(y, logx))
    return np.interp(u * cdf[-1], cdf, y)


def trajectory(kind):
    """Per step from each log x on the grid: h_n as drawn, the points and their noisy targets.

    The NBE fit lands on the exact h_{n+1}; the grid nodes take the noisy targets as they are.
    """
    rng = np.random.default_rng(SEED)
    x = np.linspace(*XLIM, N_Y) if kind == "neural" else CENTRES
    curve = h_toy(x, LOGX_RANGE[0])
    steps = []
    n_steps = round((LOGX_RANGE[1] - LOGX_RANGE[0]) / DLOGX) + 1
    for logx in LOGX_RANGE[0] + DLOGX * np.arange(n_steps):
        logx_next = logx + DLOGX
        u, noise = rng.uniform(size=N_PTS), rng.standard_normal(N_PTS)
        if kind == "neural":
            y = sample_y(u, logx)
            h = h_toy(y, logx)
            target = h + (h_toy(y, logx_next) - h) * (1.0 + MC_SIGMA * noise)
            curve_next = h_toy(x, logx_next)
        else:
            y, h = x, curve
            target = h + (h_toy(y, logx_next) - h_toy(y, logx)) * (1.0 + MC_SIGMA * noise)
            curve_next = target
        steps.append(dict(logx=logx, curve=curve, y=y, h=h, target=target, curve_next=curve_next))
        curve = curve_next
    return steps


class Panel:
    """One axes holding h, the update lines towards h_target and the next h (dashed); redrawn per
    step."""

    def __init__(self, ax, kind, ylabel=True):
        self.kind = kind
        self.x = np.linspace(*XLIM, N_Y) if kind == "neural" else EDGES
        drawstyle = "steps-post" if kind == "binned" else "default"
        (self.h,) = ax.plot([], [], color=H_COLOR, lw=LW, drawstyle=drawstyle, zorder=3)
        (self.next,) = ax.plot([], [], drawstyle=drawstyle, **NEXT)
        (self.update,) = ax.plot([], [], **UPDATE)
        self.logx_text = ax.text(*LOGX_POS, "", transform=ax.transAxes, ha="left", va="top")
        ax.text(*NAME_POS, NAMES[kind], transform=ax.transAxes, ha="right", va="top")
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xlabel(XLABEL)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if ylabel:
            ax.set_ylabel(YLABEL)
            ax.yaxis.set_label_coords(YLABEL_X, YLABEL_Y)

    def drawn(self, curve):
        return curve if self.kind == "neural" else np.append(curve, curve[-1])

    def show(self, step):
        curve, y, h, t = step["curve"], step["y"], step["h"], step["target"]
        self.h.set_data(self.x, self.drawn(curve))
        self.next.set_data(self.x, self.drawn(step["curve_next"]))
        gap = np.full_like(y, np.nan)
        self.update.set_data(np.stack([y, y, gap], 1).ravel(), np.stack([h, t, gap], 1).ravel())
        self.logx_text.set_text(rf"$\log x = {step['logx']:+.2f}$")


def write_pdf(path):
    with PdfPages(path, metadata={"CreationDate": None}) as pdf:
        for kind in ("neural", "binned"):
            steps = trajectory(kind)
            for n in PAGE_STEPS:
                fig, ax = plt.subplots(figsize=FIGSIZE)
                Panel(ax, kind).show(steps[n])
                save(fig, pdf, MARGINS)


def write_gif(path, kinds):
    """Side by side for two kinds, else the pdf page geometry."""
    two = len(kinds) == 2
    fig, axes = plt.subplots(
        1, len(kinds), figsize=GIF_FIGSIZE if two else FIGSIZE, sharey=True, squeeze=False
    )
    fig.subplots_adjust(**(GIF_MARGINS if two else MARGINS))
    panels = [
        Panel(ax, kind, ylabel=i == 0)
        for i, (ax, kind) in enumerate(zip(axes[0], kinds, strict=True))
    ]
    runs = [trajectory(p.kind) for p in panels]
    writer = PillowWriter(fps=GIF_FPS)
    with writer.saving(fig, path, GIF_DPI):
        for n in range(len(runs[0])):
            for panel, steps in zip(panels, runs, strict=True):
                panel.show(steps[n])
            writer.grab_frame()
        for _ in range(GIF_END_EXTRA):
            writer.grab_frame()
    plt.close(fig)


def main():
    write_pdf(os.path.join(HERE, "distribution_function.pdf"))
    write_gif(os.path.join(HERE, "distribution_function.gif"), ("binned", "neural"))
    write_gif(os.path.join(HERE, "distribution_function_nbe.gif"), ("neural",))


if __name__ == "__main__":
    main()
