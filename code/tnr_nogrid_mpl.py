#!/usr/bin/env python3
"""Portable Matplotlib style helper enforcing Times New Roman fonts and clean white axes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.axis import Axis

_PATCHED = False


def apply():
    global _PATCHED
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "font.sans-serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.grid": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "axes.unicode_minus": True,
    })
    if not _PATCHED:
        _orig_ax_grid = Axes.grid
        _orig_axis_grid = Axis.grid

        def _no_ax_grid(self, visible=None, which="major", axis="both", **kwargs):
            return _orig_ax_grid(self, visible=False, which="both", axis="both")

        def _no_axis_grid(self, visible=None, which="major", axis="both", **kwargs):
            return _orig_axis_grid(self, visible=False, which="both")

        Axes.grid = _no_ax_grid
        Axis.grid = _no_axis_grid

        _orig_rc_update = matplotlib.rcParams.update

        def _guarded_update(d=(), **kwargs):
            merged = dict(d) if isinstance(d, dict) else dict(d)
            merged.update(kwargs)
            merged["axes.grid"] = False
            merged["font.family"] = "serif"
            merged["font.serif"] = ["Times New Roman", "Times", "STIXGeneral"]
            merged["font.sans-serif"] = ["Times New Roman"]
            merged["mathtext.fontset"] = "stix"
            merged["pdf.fonttype"] = 42
            merged["ps.fonttype"] = 42
            return _orig_rc_update(merged)

        matplotlib.rcParams.update = _guarded_update
        _PATCHED = True
