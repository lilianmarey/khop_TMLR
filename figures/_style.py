"""Shared plotting style for the paper figures.

Colour choices are constrained, not aesthetic:

* the categorical palette is Okabe-Ito, designed for colour-vision deficiency;
* the four series of Figure 2 and the three model families of Figure 4 were
  checked pairwise for OKLab separation under normal vision, deuteranopia and
  protanopia (normal dE >= 15, CVD dE >= 8 -- see ``check_palette``);
* identity is never carried by colour alone: every model also has a marker.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from khopfair.config import FIGURES_DIR  # noqa: E402

# --- Okabe-Ito -----------------------------------------------------------
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
VERMILLION = "#D55E00"
SKY = "#56B4E9"
YELLOW = "#F0E442"
BLACK = "#000000"

INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d9d9d9"

#: Figure 2: structural bias against each standard model's predictive gap.
BIAS_COLORS = {"NB": BLUE, "GCN": ORANGE, "N2V": GREEN, "SAGE": PURPLE}

#: Figure 4: colour encodes the *family*, marker encodes the model.
FAMILY_COLORS = {
    "base": BLUE,
    "fair": GREEN,
    "ours": ORANGE,
    "optimum": VERMILLION,
    "moral": GREEN,
}

MARKERS = {
    "N2V": "o",
    "GCN": "s",
    "SAGE": "p",
    "FairWalk": "^",
    "CrossWalk": "<",
    "DeBayes": "v",
    "UGE": ">",
    "EDITS": "D",
    "FairMILE": "X",
    "Graphair": "H",
    "MORAL": "d",
    "post-processing": "o",
    "optimum": "*",
}

DATASET_LABELS = {
    "polblogs": "Polblogs",
    "facebook": "Facebook",
    "pokec": "Pokec",
    "citeseer": "Citeseer",
    "synthetic": "Synthetic",
    "deezer": "Deezer",
}

# ACM two-column: 3.33in for one column, 7.0in across both.
COLUMN_WIDTH = 3.33
TEXT_WIDTH = 7.0


def use_paper_style() -> None:
    """ACM-like figure style: serif body text, recessive axes, thin marks."""
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            # The paper is set in a Libertine-like serif; DejaVu Serif ships
            # with matplotlib and matches the body text far better than the
            # default sans.
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.6,
            "lines.linewidth": 1.3,
            "lines.markersize": 3.8,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.columnspacing": 1.2,
            "legend.handletextpad": 0.5,
        }
    )


PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def panel_caption(ax, index: int, text: str, below: bool = True) -> None:
    """Subfigure-style caption, ``(a) Polblogs``.

    The paper sets these as LaTeX subfigure captions under each panel; with
    ``below=False`` the caption goes above instead, as in its Figures 4 and 5.
    """
    label = f"({PANEL_LETTERS[index]}) {text}"
    if below:
        # Offset in points, not in axes fraction, so the caption sits at the
        # same distance below short and tall panels alike.
        ax.annotate(
            label,
            xy=(0.5, 0.0),
            xycoords="axes fraction",
            xytext=(0, -27),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
        )
    else:
        ax.set_title(label, fontsize=8)


def output_path(name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR / name


def save(fig, name: str) -> None:
    for extension in ("pdf", "png"):
        fig.savefig(output_path(f"{name}.{extension}"))
    plt.close(fig)
    print(f"wrote {output_path(name + '.pdf')}")


# --------------------------------------------------------------------------
# palette validation -- computed, not eyeballed
# --------------------------------------------------------------------------
def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_oklab(linear: np.ndarray) -> np.ndarray:
    M1 = np.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    M2 = np.array(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    )
    return M2 @ np.cbrt(M1 @ linear)


_DEUTERANOPIA = np.array([[0.625, 0.375, 0.0], [0.7, 0.3, 0.0], [0.0, 0.3, 0.7]])
_PROTANOPIA = np.array([[0.567, 0.433, 0.0], [0.558, 0.442, 0.0], [0.0, 0.242, 0.758]])


def check_palette(colors: dict[str, str]) -> list[str]:
    """Pairwise OKLab separation; returns the list of failing pairs."""

    def lab(hex_color: str, transform=None) -> np.ndarray:
        rgb = np.array([int(hex_color[i: i + 2], 16) / 255 for i in (1, 3, 5)])
        linear = _srgb_to_linear(rgb)
        if transform is not None:
            linear = np.clip(transform @ linear, 0, 1)
        return _to_oklab(linear)

    failures = []
    for (n1, c1), (n2, c2) in itertools.combinations(colors.items(), 2):
        normal = np.linalg.norm(lab(c1) - lab(c2)) * 100
        deuter = np.linalg.norm(lab(c1, _DEUTERANOPIA) - lab(c2, _DEUTERANOPIA)) * 100
        protan = np.linalg.norm(lab(c1, _PROTANOPIA) - lab(c2, _PROTANOPIA)) * 100
        if normal < 15 or deuter < 8 or protan < 8:
            failures.append(
                f"{n1}/{n2}: normal={normal:.1f} deuteranopia={deuter:.1f} "
                f"protanopia={protan:.1f}"
            )
    return failures


if __name__ == "__main__":
    for name, palette in (("Figure 2", BIAS_COLORS), ("Figure 4", FAMILY_COLORS)):
        problems = check_palette(palette)
        print(f"{name}: {'OK' if not problems else problems}")
