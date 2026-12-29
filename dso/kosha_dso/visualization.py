"""Outputs for inspection: sparse map (.ply), trajectory comparison plot and a
tracking / reconstruction video."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Colors (validated categorical pair): estimate = blue, ground truth = orange.
EST_HEX, GT_HEX = "#257de0", "#f47230"
EST_BGR, GT_BGR = (224, 125, 37), (48, 114, 244)


# ------------------------------------------------------------------ PLY ------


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


class _OrthoView:
    """Fixed orthographic 3D view (z up) fitted to a set of points."""

    def __init__(self, fit_points: np.ndarray, width: int, height: int,
                 azimuth_deg: float = -60.0, elevation_deg: float = 30.0,
                 margin: int = 40):
        az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
        self.right = np.array([-math.sin(az), math.cos(az), 0.0])
        self.up = np.array(
            [-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)]
        )
        self.width, self.height = width, height

        u, v = fit_points @ self.right, fit_points @ self.up
        self.u0, self.v0 = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
        span_u = max(u.max() - u.min(), 1e-3)
        span_v = max(v.max() - v.min(), 1e-3)
        self.scale = min((width - 2 * margin) / span_u, (height - 2 * margin) / span_v)
        self.extent = max(span_u, span_v)

    def project(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        x = self.width / 2 + self.scale * (pts @ self.right - self.u0)
        y = self.height / 2 - self.scale * (pts @ self.up - self.v0)
        return np.stack([x, y], axis=1)


class VideoRecorder:
    """Collects per-frame track snapshots during the run and renders the video
    afterwards, when the final map and trajectory extents are known.

    Left: cam0 with the tracked keypoints and their recent image trails.
    Right: 3D view of the growing sparse map, the estimated trajectory, the
    current camera and (if available) the ground-truth path.
    """

    def __init__(self, num_frames: int, duration_s: float = 60.0,
                 max_fps: float = 30.0, trail_length: int = 8):
        self.duration_s = duration_s
        self.max_fps = max_fps
        self.trail_length = trail_length
        self.step = max(1, math.ceil(num_frames / (duration_s * max_fps)))
        self._trails: Dict[int, List[np.ndarray]] = {}
        self._snapshots: List[Tuple[int, int, List[np.ndarray], int, int]] = []

    def observe(self, frame_index: int, t_ns: int, obs) -> None:
        """Call for every frame with the front end's FrameObservations."""
        trails: Dict[int, List[np.ndarray]] = {}
        for tid, pt in zip(obs.ids[0].tolist(), obs.points[0]):
            trails[tid] = (self._trails.get(tid, []) + [pt])[-self.trail_length:]
        self._trails = trails

        if frame_index % self.step == 0:
            snap = [np.asarray(t, dtype=np.float32) for t in trails.values()]
            self._snapshots.append(
                (frame_index, t_ns, snap, obs.num_tracked, obs.num_stereo)
            )

    def render(
        self,
        path: str,
        dataset,
        est_t_ns: np.ndarray,
        est_pos: np.ndarray,
        est_T_w_c: Optional[np.ndarray],
        map_points: np.ndarray,
        map_first_seen: np.ndarray,
        gt_t_ns: Optional[np.ndarray] = None,
        gt_pos: Optional[np.ndarray] = None,
        io_workers: int = 16,
    ) -> int:
        """est_T_w_c: (N,4,4) cam0 poses matching est_t_ns (for the frustum).
        gt_pos must already be expressed in the estimate's world frame.
        Returns the number of frames written."""
        if not self._snapshots or len(est_t_ns) == 0:
            return 0

        first = dataset.load_images(self._snapshots[0][0])[0]
        h, w = first.shape[:2]
        panel_w = max(w, int(round(h * 4 / 3)))
        # video encoders want even frame dimensions
        pad_x, pad_y = (w + panel_w) % 2, h % 2
        size = (w + panel_w + pad_x, h + pad_y)

        fit = [est_pos]
        if len(map_points) > 0:
            fit.append(map_points)
        if gt_pos is not None and len(gt_pos) > 0:
            fit.append(gt_pos)
        view = _OrthoView(np.vstack(fit), panel_w, h)

        order = np.argsort(map_first_seen, kind="stable")
        map_uv = view.project(map_points[order]) if len(map_points) else np.zeros((0, 2))
        map_seen = map_first_seen[order]
        est_uv = view.project(est_pos)
        gt_uv = view.project(gt_pos) if gt_pos is not None and len(gt_pos) else None

        fps = min(self.max_fps, max(1.0, len(self._snapshots) / self.duration_s))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"could not open video writer for {path}")

        font = cv2.FONT_HERSHEY_SIMPLEX
        written = 0
        loader = dataset.iter_images(
            [snap[0] for snap in self._snapshots], workers=io_workers
        )
        for (frame_index, t_ns, trails, n_tracked, n_stereo), (_, imgs) in zip(
            self._snapshots, loader
        ):
            img = imgs[0]
            if img.dtype != np.uint8:
                img = cv2.convertScaleAbs(img, alpha=255.0 / 65535.0)
            if img.ndim == 2 or img.shape[2] == 1:
                left = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            else:
                left = np.ascontiguousarray(img[:, :, :3])

            for tr in trails:
                if len(tr) > 1:
                    cv2.polylines(left, [np.round(tr).astype(np.int32)], False,
                                  EST_BGR, 1, cv2.LINE_AA)
                c = (int(round(tr[-1][0])), int(round(tr[-1][1])))
                # new tracks (no history yet) in orange, continued ones in blue
                cv2.circle(left, c, 3, EST_BGR if len(tr) > 1 else GT_BGR, -1, cv2.LINE_AA)
            label = f"frame {frame_index}  tracked {n_tracked}  stereo {n_stereo}"
            cv2.putText(left, label, (8, 20), font, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(left, label, (8, 20), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            right = np.full((h, panel_w, 3), 255, dtype=np.uint8)

            n_pts = int(np.searchsorted(map_seen, t_ns, side="right"))
            if n_pts > 0:
                uv = np.round(map_uv[:n_pts]).astype(np.int64)
                ok = (uv[:, 0] >= 0) & (uv[:, 0] < panel_w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                right[uv[ok, 1], uv[ok, 0]] = (120, 120, 120)

            if gt_uv is not None:
                n_gt = int(np.searchsorted(gt_t_ns, t_ns, side="right"))
                if n_gt > 1:
                    cv2.polylines(right, [np.round(gt_uv[:n_gt]).astype(np.int32)],
                                  False, GT_BGR, 2, cv2.LINE_AA)

            n_est = int(np.searchsorted(est_t_ns, t_ns, side="right"))
            if n_est > 1:
                cv2.polylines(right, [np.round(est_uv[:n_est]).astype(np.int32)],
                              False, EST_BGR, 2, cv2.LINE_AA)

            if n_est > 0 and est_T_w_c is not None:
                T = est_T_w_c[n_est - 1]
                s = 0.04 * view.extent
                corners = np.array(
                    [[0, 0, 0], [-s, -0.75 * s, 1.5 * s], [s, -0.75 * s, 1.5 * s],
                     [s, 0.75 * s, 1.5 * s], [-s, 0.75 * s, 1.5 * s]]
                )
                cw = corners @ T[:3, :3].T + T[:3, 3]
                c = np.round(view.project(cw)).astype(np.int32)
                for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
                    cv2.line(right, tuple(map(int, c[a])), tuple(map(int, c[b])),
                             (25, 25, 25), 1, cv2.LINE_AA)

            cv2.putText(right, f"map points {n_pts}", (8, 20), font, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
            cv2.line(right, (8, 38), (32, 38), EST_BGR, 2, cv2.LINE_AA)
            cv2.putText(right, "estimate", (38, 42), font, 0.45, (25, 25, 25), 1, cv2.LINE_AA)
            if gt_uv is not None:
                cv2.line(right, (8, 56), (32, 56), GT_BGR, 2, cv2.LINE_AA)
                cv2.putText(right, "ground truth", (38, 60), font, 0.45, (25, 25, 25), 1, cv2.LINE_AA)

            frame = np.hstack([left, right])
            if pad_x or pad_y:
                frame = cv2.copyMakeBorder(
                    frame, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                )
            writer.write(frame)
            written += 1

        writer.release()
        return written
