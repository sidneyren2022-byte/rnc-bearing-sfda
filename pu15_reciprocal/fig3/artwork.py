"""Numerical graphics only. All coordinates use the exported time traces or spectra."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg", force=True)
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .pu import FS, N
from .signals import FREQ

ink = "#192F41"
blue = "#155785"
green = "#006952"
brown = "#A14418"
violet = "#60438F"
gray = "#526575"
pale = "#F8E8CA"
khz = FREQ / 1e3
time = np.arange(N) * 1e3 / FS


def style():
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.edgecolor": gray,
            "axes.linewidth": 0.65,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.axisbelow": True,
            "lines.solid_capstyle": "round",
            "path.simplify": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "PU15-fig3",
            "axes.unicode_minus": True,
            "savefig.facecolor": "white",
            "legend.frameon": False,
            "legend.fontsize": 8,
            "axes.titlepad": 6,
            "hatch.linewidth": 0.4,
        }
    )


def guides(ax, meta):
    for band in meta["bands"]:
        lo, hi = [band[k] / 1e3 for k in ("left_edge_hz", "right_edge_hz")]
        ax.axvspan(lo, hi, color=pale, lw=0, zorder=0)
        for x in (lo, hi):
            ax.axvline(x, color="#94692D", lw=0.6, ls=(0, (3, 2)), zorder=1)


def axes(a, letter, name, ylabel, timed=False):
    a.text(
        0,
        1.065,
        letter,
        fontsize=10.2,
        fontweight="bold",
        ha="left",
        va="bottom",
        transform=a.transAxes,
    )
    a.text(
        0.079,
        1.065,
        name,
        fontsize=8.85,
        fontweight="bold",
        ha="left",
        va="bottom",
        transform=a.transAxes,
    )
    a.set_xlabel(
        "Time within window (ms)" if timed else "Frequency (kHz)", labelpad=2.5
    )
    a.set_ylabel(ylabel, labelpad=3)
    a.set_xlim(0, 32)
    a.set_xticks(range(0, 33, 8))
    a.grid(axis="y", color="#D8E0E4", lw=0.5)


def spectra_ax(a, d, k, reference=True, mark=True):
    if mark:
        guides(a, d["meta"])
    if reference:
        a.plot(
            khz, d["spectra"]["A00"], color="#A4AFB9", lw=0.45, zorder=1.4, label="A00"
        )
    col = {"A00": ink, "A10": blue, "A01": green, "A11": brown}[k]
    a.plot(khz, d["spectra"][k], lw=0.48, color=col, zorder=2, label=k)
    a.set_ylim(-0.003, 0.255)
    a.set_yticks(np.arange(0, 0.251, 0.05))
    if k in ("A00", "A10", "A01", "A11") and np.max(d["spectra"][k]) > 0.252:
        raise ValueError("Spectrum exceeds plotting range")


def save(fig, dest, name, full=True):
    # Preserve the intended print width and six axes. No automatic cropping of labels.
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    if box.x0 < -0.005 or box.y0 < -0.005 or box.x1 > w + 0.005 or box.y1 > h + 0.005:
        raise ValueError("Figure outside canvas")
    fig.savefig(
        dest / (name + ".pdf"),
        metadata={"Creator": "PU15 numerical plotting tool", "CreationDate": None},
    )
    if full:
        fig.savefig(dest / (name + ".svg"), metadata={"Date": None})
        fig.savefig(dest / (name + ".png"), dpi=600)
        fig.savefig(dest / (name + "_preview.png"), dpi=180)
    plt.close(fig)


def render(d, dest):
    style()
    meta = d["meta"]
    fig, axs = plt.subplots(3, 2, figsize=(174 / 25.4, 196 / 25.4))
    fig.subplots_adjust(
        left=0.111, right=0.977, bottom=0.128, top=0.947, wspace=0.345, hspace=0.655
    )
    a, b, c, e, f, g = axs.ravel()
    axes(a, "a", "Recorded window  ·  K001", "Vibration (a.u.)", True)
    a.plot(time, d["waves"]["raw"], lw=0.46, color=ink)
    a.set_ylim(-3, 5)
    a.set_yticks([-2, 0, 2, 4])
    axes(b, "b", "Unmodified spectrum", "Amplitude (a.u.)")
    guides(b, meta)
    b.plot(khz, d["spectra"]["raw"], lw=0.5, color=ink)
    b.set_ylim(0, 0.1)
    b.set_yticks([0, 0.025, 0.05, 0.075, 0.1])
    for j, band in enumerate(meta["bands"], 1):
        center = (band["left_edge_hz"] + band["right_edge_hz"]) / 2000
        b.text(
            center,
            0.089,
            f"{j}",
            color="#714A12",
            ha="center",
            weight="bold",
            fontsize=8.4,
        )
    for ax, letter, name, k in [
        (c, "c", "Mask only  ·  A10", "A10"),
        (e, "d", "Noise only  ·  A01", "A01"),
        (f, "e", "Mask and noise  ·  A11", "A11"),
    ]:
        axes(ax, letter, name, "Amplitude (std. units)")
        spectra_ax(ax, d, k, mark=(k != "A01"))
    axes(g, "f", "Class means  ·  P0", "Mean amplitude")
    for i, (name, col, ls) in enumerate(
        [
            ("Healthy", blue, "-"),
            ("Outer ring", brown, (0, (4, 1.8))),
            ("Inner ring", green, (0, (1.4, 1.1))),
        ]
    ):
        g.plot(khz, d["by_class"][i], label=name, lw=0.99, color=col, linestyle=ls)
    g.set_ylim(0, 0.215)
    g.set_yticks([0, 0.05, 0.10, 0.15, 0.2])
    g.legend(
        loc="upper right",
        borderaxespad=0,
        handlelength=2.25,
        labelspacing=0.3,
        handletextpad=0.55,
    )
    handles = [
        Line2D([0], [0], lw=1.7, color="#A4AFB9", label="Base view A00 (c–e)"),
        Patch(
            facecolor=pale,
            edgecolor="#94692D",
            linewidth=0.7,
            linestyle="--",
            label="Selected bands (b, c, e)",
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.011),
        handlelength=2.25,
        columnspacing=2.1,
        handletextpad=0.7,
    )
    save(fig, dest, "Fig3_PU15")
    fig, axs = plt.subplots(2, 2, figsize=(174 / 25.4, 120 / 25.4))
    fig.subplots_adjust(
        left=0.111, right=0.977, bottom=0.114, top=0.917, wspace=0.345, hspace=0.65
    )
    for a, l, k, name in zip(
        axs.ravel(),
        "abcd",
        ("A00", "A10", "A01", "A11"),
        ("Shift and gain", "Add masking", "Add noise", "Add both"),
    ):
        axes(a, l, f"{k}  ·  {name}", "Amplitude (std. units)")
        spectra_ax(a, d, k, reference=False)
    save(fig, dest, "Check_FourViews", False)
