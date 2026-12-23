"""House style and page geometry shared by the paper's figure scripts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FONTSIZE = 15

# thermalisation_collision.py and thermalisation_evolution.py are set side by side: one page size
STACK_PAGE = (5.5, 4.55)
STACK_MARGINS = dict(left=0.185, right=0.98, top=0.96, bottom=0.15)
STACK_HEIGHTS = (2.6, 1, 1)

# neff_evolution.py's two pages and neff_thermalscalar.py are set in one row, so they share the axes
# height and the vertical gutters; only the axes width differs.
AXES_H = 2.94
PAD_V = (0.19, 0.68)

LEGEND = dict(
    frameon=False,
    handlelength=1.6,
    handletextpad=0.4,
    labelspacing=0.25,
    borderpad=0.2,
    borderaxespad=0.6,
)
GRID_LINE = dict(color="k", alpha=0.2, lw=0.8)


def use_house_style(fontsize=FONTSIZE, legend_fontsize=None):
    """Charter through LaTeX, with no font fallback: a missing install must fail loudly."""
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": "Charter",
            "text.usetex": True,
            "text.latex.preamble": (
                r"\usepackage[bitstream-charter]{mathdesign} \usepackage{amsmath}"
            ),
            "font.size": fontsize,
            "axes.titlesize": fontsize,
            "axes.labelsize": fontsize,
            "xtick.labelsize": fontsize,
            "ytick.labelsize": fontsize,
            "legend.fontsize": legend_fontsize if legend_fontsize is not None else fontsize,
            "figure.titlesize": fontsize,
            "savefig.dpi": 300,
            "lines.markeredgewidth": 0.8,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
        }
    )


def grid(ax, axis="both"):
    """Thin lines at the major ticks, behind everything drawn."""
    ax.set_axisbelow(True)
    ax.grid(axis=axis, which="major", **GRID_LINE)


def page(axes_w, gutter):
    """Page size and the axes margins placing a fixed axes box inside it, both in inches."""
    size = (gutter[0] + axes_w + gutter[1], PAD_V[0] + AXES_H + PAD_V[1])
    return size, dict(
        left=gutter[0] / size[0],
        right=1.0 - gutter[1] / size[0],
        top=1.0 - PAD_V[0] / size[1],
        bottom=PAD_V[1] / size[1],
    )


def save(fig, path, margins):
    """Fixed margins, never bbox_inches='tight': pages set together must share an axes rectangle."""
    fig.subplots_adjust(**margins)
    fig.savefig(path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
