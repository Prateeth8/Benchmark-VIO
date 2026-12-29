"""Outputs for inspection: sparse map (.ply) and the trajectory comparison
plot (from Basalt-VIO-Kosha, kosha_vio/visualization.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

# Colors (validated categorical pair): estimate = blue, ground truth = orange.
EST_HEX, GT_HEX = "#257de0", "#f47230"


def filter_map_points(
    points: np.ndarray, trajectory: np.ndarray, margin_m: float = 30.0
) -> np.ndarray:
    """Mask of finite points inside the trajectory's bounding box grown by
    `margin_m`. Removes badly conditioned (far away) landmarks."""
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    ok = np.isfinite(points).all(axis=1)
    if len(trajectory) > 0:
        lo = trajectory.min(axis=0) - margin_m
        hi = trajectory.max(axis=0) + margin_m
        ok &= ((points >= lo) & (points <= hi)).all(axis=1)
    return ok


def save_ply(path: str, points: np.ndarray, colors: Optional[np.ndarray] = None) -> None:
    """Binary little-endian PLY point cloud. colors: (N,3) uint8 RGB."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    if colors is None:
        colors = np.full((n, 3), 200, dtype=np.uint8)
    vertex = np.empty(
        n,
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
               ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    for i, k in enumerate(("x", "y", "z")):
        vertex[k] = points[:, i] if n else []
    for i, k in enumerate(("red", "green", "blue")):
        vertex[k] = colors[:, i] if n else []
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertex.tobytes())


def height_colors(points: np.ndarray) -> np.ndarray:
    """Single-hue (blue) light-to-dark ramp over height, for depth cues."""
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    z = points[:, 2]
    lo, hi = np.percentile(z, [2, 98])
    a = np.clip((z - lo) / max(hi - lo, 1e-9), 0.0, 1.0)[:, None]
    light = np.array([[157, 200, 247]], dtype=np.float64)  # #9dc8f7
    dark = np.array([[14, 61, 126]], dtype=np.float64)  # #0e3d7e
    return (light + a * (dark - light)).astype(np.uint8)


# ----------------------------------------------------------------- plot ------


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


# ---------------------------------------------------------------- video ------

