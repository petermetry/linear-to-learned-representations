"""Matplotlib figures: decision regions, training curves, supplementary long runs."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ml-homework-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .analysis import CIRCLE_REFERENCE_RADIUS

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8, "legend.fontsize": 7})
BLUE, RED = "#18559b", "#af2d2d"          # same convention as assets/dataset-preview.pdf
REGION_CMAP = ListedColormap(["#d3e1f2", "#f2d6d6"])   # light blue = class 0, light red = class 1
PDF_METADATA = {"Creator": "ML homework (NumPy implementation)", "CreationDate": None,
                "ModDate": None}
GRID_N = 400
PANEL_ORDER = ("logistic", "svm", "network", "logistic_mapped")
PANEL_TITLES = {"logistic": "Logistic regression", "svm": "Linear SVM",
                "network": "ReLU network", "logistic_mapped": r"Logistic on $\phi(x)$"}
DATASET_TITLES = {"linear": "linear", "xor": "xor", "circles": "circles"}


def axis_limits(X_train: np.ndarray, pad: float = 0.08):
    lo, hi = X_train.min(axis=0), X_train.max(axis=0)
    span = hi - lo
    return (lo[0] - pad * span[0], hi[0] + pad * span[0]), (lo[1] - pad * span[1], hi[1] + pad * span[1])


def make_grid(xlim, ylim, n=GRID_N):
    gx, gy = np.linspace(*xlim, n), np.linspace(*ylim, n)
    xx, yy = np.meshgrid(gx, gy)
    return xx, yy, np.column_stack((xx.ravel(), yy.ravel()))


def draw_reference(ax, name, xlim, ylim):
    style = dict(color="0.35", lw=0.8, ls=(0, (3, 2)), zorder=3)
    if name == "linear":
        xs = np.array(xlim)
        ax.plot(xs, (0.15 - xs) / 0.6, **style)
    elif name == "xor":
        ax.axhline(0, **style)
        ax.axvline(0, **style)
    elif name == "circles":
        t = np.linspace(0, 2 * np.pi, 400)
        r = CIRCLE_REFERENCE_RADIUS
        ax.plot(r * np.cos(t), r * np.sin(t), **style)


def decision_figure(panels: dict, train_raw: dict, out_base: Path):
    """panels[dataset][panel] = dict(xx, yy, label, level_values, level, title)."""
    fig, axes = plt.subplots(3, 4, figsize=(7.0, 5.45), constrained_layout=True)
    for row, name in enumerate(("linear", "xor", "circles")):
        X, y = train_raw[name]
        for col, key in enumerate(PANEL_ORDER):
            ax = axes[row, col]
            if key not in panels[name]:
                ax.axis("off")                  # no feature map is prescribed for linear
                continue
            p = panels[name][key]
            ax.contourf(p["xx"], p["yy"], p["label"], levels=[-0.5, 0.5, 1.5], cmap=REGION_CMAP,
                        zorder=0)
            for lab, color in ((0, BLUE), (1, RED)):
                rows = y == lab
                ax.scatter(X[rows, 0], X[rows, 1], s=0.6, color=color, alpha=0.35,
                           linewidths=0, rasterized=True, zorder=1)
            if p["constant"] is None:
                ax.contour(p["xx"], p["yy"], p["level_values"], levels=[p["level"]],
                           colors="k", linewidths=1.1, zorder=4)
            else:
                ax.text(0.5, 0.04, f"constant: class {p['constant']} in view", ha="center",
                        va="bottom", transform=ax.transAxes, fontsize=6.5,
                        bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.5), zorder=5)
            draw_reference(ax, name, p["xlim"], p["ylim"])
            ax.set(xlim=p["xlim"], ylim=p["ylim"])
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(length=2, labelsize=6.5)
            ax.set_title(f"{PANEL_TITLES[key]}\n{p['subtitle']}", pad=2, fontsize=7)
            if col == 0:
                ax.set_ylabel(f"{DATASET_TITLES[name]}\n" + r"$x_2$", labelpad=1, fontsize=8)
            if row == 2:
                ax.set_xlabel(r"$x_1$", labelpad=1)
    handles = [Patch(fc=REGION_CMAP.colors[0], ec="none", label=r"predicted $\hat y=0$"),
               Patch(fc=REGION_CMAP.colors[1], ec="none", label=r"predicted $\hat y=1$"),
               Line2D([], [], marker="o", ls="", color=BLUE, ms=3, label="train, y=0"),
               Line2D([], [], marker="o", ls="", color=RED, ms=3, label="train, y=1"),
               Line2D([], [], color="k", lw=1.1, label="learned boundary"),
               Line2D([], [], color="0.35", lw=0.8, ls=(0, (3, 2)), label="generating rule")]
    axes[0, 3].legend(handles=handles, loc="center", frameon=False, fontsize=6.5)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=220, metadata=PDF_METADATA if ext == "pdf" else None)
    plt.close(fig)


def curves_figure(logistic_run, network_runs, dataset, reference_error, out_base: Path):
    fields = (("train_objective", "training objective\n(regularized; minimized)"),
              ("val_ce", "validation cross-entropy\n(unregularized)"),
              ("train_error", "training\nclassification error"),
              ("val_error", "validation\nclassification error"))
    seed_colors = ("#c2410c", "#0f766e", "#7c3aed")
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.05), layout="constrained")
    for ax, (field, label) in zip(axes, fields):
        h = logistic_run["history"]
        ax.plot(h["step"], h[field], color="k", lw=1.1,
                label=f"logistic $\\lambda$={logistic_run['lambda']:g}")
        for run, c in zip(network_runs, seed_colors):
            hh = run["history"]
            ax.plot(hh["step"], hh[field], color=c, lw=0.9, alpha=0.9,
                    label=f"network h={run['h']} $\\lambda$={run['lambda']:g} seed {run['seed']}")
        if "error" in field:
            ax.axhline(reference_error, color="0.4", lw=0.7, ls=":", label="Bayes-rule error")
            ax.set_ylim(0.0, 0.56)
        ax.set_title(label, pad=2)
        ax.set_xlabel("full-gradient updates", labelpad=1)
        ax.tick_params(length=2, labelsize=6.5)
        ax.set_xlim(0, 1000)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=6.0,
               handlelength=1.6, columnspacing=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=220, metadata=PDF_METADATA if ext == "pdf" else None)
    plt.close(fig)


def long_runs_figure(long_runs: list, out_base: Path):
    seed_colors = ("#c2410c", "#0f766e", "#7c3aed")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), constrained_layout=True)
    for ax, name in zip(axes, ("xor", "circles")):
        for run in [r for r in long_runs if r["dataset"] == name]:
            h = run["history"]
            keep = h["step"] > 0                    # log-scaled axis
            ax.plot(h["step"][keep], h["train_error"][keep], color=seed_colors[run["seed"]], lw=1.0,
                    label=f"seed {run['seed']}: final train error {h['train_error'][-1]:.3f}, "
                          f"|grad| {h['grad_norm'][-1]:.1e}")
        ax.axvline(1000, color="0.5", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_ylim(0.0, 0.56)
        ax.set_title(f"{name}: h=2, $\\lambda$=0 (dotted line: 1,000 updates)", pad=2)
        ax.set_xlabel("full-gradient updates (log scale)", labelpad=1)
        ax.set_ylabel("training error")
        ax.legend(frameon=False, fontsize=5.8, loc="lower left")
        ax.tick_params(length=2, labelsize=6.5)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=220, metadata=PDF_METADATA if ext == "pdf" else None)
    plt.close(fig)
