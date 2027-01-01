"""Trajectory comparison plot (plot_trajectories of Basalt-VIO-Kosha,
kosha_vio/visualization.py, unchanged)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Colors (validated categorical pair): estimate = blue, ground truth = orange.
EST_HEX, GT_HEX = "#257de0", "#f47230"


def plot_trajectories(
    path: str,
    est: np.ndarray,
    gt: np.ndarray,
    title: str = "",
) -> None:
    """One figure with (a) x-z, (b) y-z, (c) x-y and (d) 3D views of the
    aligned estimate and the ground truth (both (N,3), same frame)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    fig = plt.figure(figsize=(13, 11), dpi=150, facecolor="white")

    panels = [
        ("(a) x-z", 0, 2, "x [m]", "z [m]"),
        ("(b) y-z", 1, 2, "y [m]", "z [m]"),
        ("(c) x-y", 0, 1, "x [m]", "y [m]"),
    ]
    for k, (name, a, b, xl, yl) in enumerate(panels):
        ax = fig.add_subplot(2, 2, k + 1)
        ax.plot(gt[:, a], gt[:, b], color=GT_HEX, lw=2, ls="--", label="ground truth")
        ax.plot(est[:, a], est[:, b], color=EST_HEX, lw=2, label="estimate (aligned)")
        ax.scatter(est[:1, a], est[:1, b], s=60, color=EST_HEX, edgecolor="white",
                   linewidth=2, zorder=3)
        ax.annotate("start", (est[0, a], est[0, b]), textcoords="offset points",
                    xytext=(8, 8), color=muted, fontsize=9)
        ax.set_title(name, loc="left", color=text, fontsize=12)
        ax.set_xlabel(xl, color=muted)
        ax.set_ylabel(yl, color=muted)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, color=grid, lw=0.8)
        ax.tick_params(colors=muted)
        for s in ax.spines.values():
            s.set_color(grid)

    ax = fig.add_subplot(2, 2, 4, projection="3d")
    ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], color=GT_HEX, lw=2, ls="--")
    ax.plot(est[:, 0], est[:, 1], est[:, 2], color=EST_HEX, lw=2)
    ax.set_title("(d) 3D", loc="left", color=text, fontsize=12)
    ax.set_xlabel("x [m]", color=muted)
    ax.set_ylabel("y [m]", color=muted)
    ax.set_zlabel("z [m]", color=muted)
    ax.tick_params(colors=muted)
    both = np.vstack([est, gt])
    span = np.maximum(both.max(axis=0) - both.min(axis=0), 1e-3)
    span = np.maximum(span, 0.15 * span.max())  # keep flat axes readable
    ax.set_box_aspect(tuple(span))

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2,
               labelcolor=text, fontsize=11)
    if title:
        fig.suptitle(title, x=0.02, ha="left", color=text, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_xyz_time(path: str, est_t_ns: np.ndarray, est: np.ndarray, ref_t_ns=None, ref=None,
                  title: str = "", ref_label: str = "ground truth") -> None:
    """x, y and z against time, one panel each: the (aligned) estimate and, when given, the reference on top.
    Time is in seconds from the first pose shown."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    t0 = int(est_t_ns[0]) if ref_t_ns is None or len(ref_t_ns) == 0 else min(int(est_t_ns[0]), int(ref_t_ns[0]))
    te = (np.asarray(est_t_ns, dtype=np.int64) - t0) / 1e9
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), dpi=150, sharex=True, facecolor="white")
    for k, (ax, name) in enumerate(zip(axes, "xyz")):
        if ref is not None and len(ref) > 0:
            tr = (np.asarray(ref_t_ns, dtype=np.int64) - t0) / 1e9
            ax.plot(tr, ref[:, k], color=GT_HEX, lw=2, label=ref_label)
        ax.plot(te, est[:, k], color=EST_HEX, lw=1.2, label="estimate (aligned)" if ref is not None else "estimate")
        ax.set_ylabel(f"{name} [m]", color=muted)
        ax.grid(True, color=grid, lw=0.8)
        ax.tick_params(colors=muted)
        for s in ax.spines.values():
            s.set_color(grid)
    axes[-1].set_xlabel("time [s]", color=muted)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, labelcolor=text, fontsize=11)
    if title:
        fig.suptitle(title, x=0.02, ha="left", color=text, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
