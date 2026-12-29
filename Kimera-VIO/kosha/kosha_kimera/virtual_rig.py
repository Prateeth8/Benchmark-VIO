"""The rectified stereo pair Kimera-VIO is given.

Kimera's stereo front end and back end work on a rectified pair: both cameras
look the same way, the right one displaced along the image x axis, and a
stereo measurement is (uL, uR, v). The two Aria cameras of LaMAria point 75
degrees apart and share a strip of about 24 degrees, so rectifying their
images (as Kimera does for EuRoC) would keep almost nothing.

No image is rectified here. The front end works on the original images, and
only its keypoints are moved: a pixel of a pinhole camera is a ray, and a
rotation of the camera maps it to a pixel of a rotated pinhole camera without
knowing the depth. Kimera is told about two such virtual cameras
(LeftCameraParams.yaml / RightCameraParams.yaml):

  * same optical centres as cam0 and cam1,
  * a common orientation: x along the baseline from cam0 to cam1, z the mean
    viewing direction of the two cameras made perpendicular to x,
  * the same intrinsics, principal point in the image centre, no distortion.

That pair is rectified already (OpenCV's stereoRectify returns the identity
for it), so Kimera's stereo geometry holds exactly, and every cam0 keypoint is
a valid monocular measurement whether or not cam1 sees it.

Limits: a pinhole image cannot hold rays at 90 degrees from its axis, and
towards that limit one pixel of cam0 becomes many pixels of the virtual
camera (by 1 / cos^2 of the angle), while Kimera weights all pixels alike.
Keypoints further than ``max_angle_deg`` from the virtual axis are therefore
not used. For Aria this removes the outer part of cam0 (the side away from
cam1).

``mode="mono"`` keeps cam0 as it is (only the principal point is centred) and
gives no stereo matches: Kimera then runs as a monocular-inertial system on
the whole cam0 image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .calibration import Rig


@dataclass
class VirtualRig:
    mode: str  # "stereo" or "mono"
    focal: float  # [px], both cameras
    size: Tuple[int, int]  # (width, height), both cameras
    center: Tuple[float, float]  # principal point, both cameras
    T_imu_left: np.ndarray  # 4x4
    T_imu_right: np.ndarray  # 4x4
    R_virtual_cam: Tuple[np.ndarray, np.ndarray]  # per real camera: rays cam -> virtual
    K_real: Tuple[np.ndarray, np.ndarray]  # per real camera: [fx, fy, cx, cy]
    max_angle_deg: float
    baseline: float  # [m]

    @property
    def K(self) -> np.ndarray:
        """[fx, fy, cx, cy] of both virtual cameras."""
        return np.array([self.focal, self.focal, self.center[0], self.center[1]])

    def rays(self, cam: int, px: np.ndarray) -> np.ndarray:
        """Pixels (N,2) of real camera `cam` -> unit rays (N,3) in the frame
        of the virtual cameras."""
        fx, fy, cx, cy = self.K_real[cam]
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        r = np.stack([(px[:, 0] - cx) / fx, (px[:, 1] - cy) / fy, np.ones(len(px))], axis=1)
        r = r @ self.R_virtual_cam[cam].T
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def to_virtual(self, cam: int, px: np.ndarray):
        """Pixels (N,2) of real camera `cam` -> pixels (N,2) of its virtual
        camera and a mask (N,) of the points within ``max_angle_deg``."""
        r = self.rays(cam, px)
        valid = r[:, 2] >= np.cos(np.radians(self.max_angle_deg))
        z = np.where(valid, r[:, 2], 1.0)
        out = np.stack([self.focal * r[:, 0] / z + self.center[0],
                        self.focal * r[:, 1] / z + self.center[1]], axis=1)
        return out, valid

    def usable(self, cam: int, px: np.ndarray) -> np.ndarray:
        return self.to_virtual(cam, px)[1]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _extent(rig: Rig, cam: int, R_virtual_cam: np.ndarray, max_angle_deg: float):
    """Largest |x/z| and |y/z| in the virtual camera over the pixels of the
    real image that lie within the angle limit."""
    w, h = rig.size[cam]
    fx, fy, cx, cy = rig.K[cam]
    u, v = np.meshgrid(np.linspace(0, w - 1, 200), np.linspace(0, h - 1, 200))
    r = np.stack([(u.ravel() - cx) / fx, (v.ravel() - cy) / fy, np.ones(u.size)], axis=1)
    r = r @ R_virtual_cam.T
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    ok = r[:, 2] >= np.cos(np.radians(max_angle_deg))
    if not ok.any():
        raise ValueError(f"cam{cam}: no pixel lies within {max_angle_deg} deg of the virtual axis")
    return (float(np.abs(r[ok, 0] / r[ok, 2]).max()), float(np.abs(r[ok, 1] / r[ok, 2]).max()),
            float(ok.mean()))


def build_virtual_rig(rig: Rig, mode: str = "stereo", max_angle_deg: float = 62.0) -> VirtualRig:
    if mode not in ("stereo", "mono"):
        raise ValueError(f"unknown rig mode {mode!r}")
    if not 5.0 < max_angle_deg < 85.0:
        raise ValueError("max_angle_deg must be between 5 and 85")
    T0, T1 = rig.T_imu_cam[0], rig.T_imu_cam[1]
    T_0_1 = rig.T_cam0_cam1
    baseline = float(np.linalg.norm(T_0_1[:3, 3]))
    focal = rig.focal(0)

    if mode == "stereo":
        if baseline < 1e-4:
            raise ValueError("the two cameras have no baseline")
        # Axes of the virtual cameras, written in cam0 coordinates.
        x = _unit(T_0_1[:3, 3])  # cam0 -> cam1
        forward = np.array([0.0, 0.0, 1.0]) + T_0_1[:3, 2]  # sum of the optical axes
        z = forward - x * float(forward @ x)
        if np.linalg.norm(z) < 1e-6:
            raise ValueError("the cameras look along the baseline; no rectified pair exists")
        z = _unit(z)
        y = np.cross(z, x)
        R_cam0_virtual = np.stack([x, y, z], axis=1)
        R_virtual_cam0 = R_cam0_virtual.T
        R_virtual_cam1 = R_virtual_cam0 @ T_0_1[:3, :3]
        right_position = T1[:3, 3]
    else:
        R_virtual_cam0 = np.eye(3)
        R_virtual_cam1 = T_0_1[:3, :3]  # unused: no stereo matches are written
        baseline = 0.1  # Kimera needs a second camera; it gets no measurements
        right_position = T0[:3, 3] + T0[:3, :3] @ np.array([baseline, 0.0, 0.0])

    T_imu_left = np.eye(4)
    T_imu_left[:3, :3] = T0[:3, :3] @ R_virtual_cam0.T
    T_imu_left[:3, 3] = T0[:3, 3]
    T_imu_right = T_imu_left.copy()
    T_imu_right[:3, 3] = right_position

    # Image size: large enough for every usable cam0 pixel. No ray within the
    # angle limit lies outside of tan(limit); the extent found on a grid of
    # cam0 pixels (plus a margin for the grid spacing) is used when smaller.
    ex, ey, _ = _extent(rig, 0, R_virtual_cam0, max_angle_deg)
    limit = float(np.tan(np.radians(max_angle_deg)))
    half_w = int(np.ceil(focal * min(limit, 1.1 * ex))) + 2
    half_h = int(np.ceil(focal * min(limit, 1.1 * ey))) + 2
    return VirtualRig(
        mode=mode,
        focal=float(focal),
        size=(2 * half_w + 1, 2 * half_h + 1),
        center=(float(half_w), float(half_h)),
        T_imu_left=T_imu_left,
        T_imu_right=T_imu_right,
        R_virtual_cam=(R_virtual_cam0, R_virtual_cam1),
        K_real=(np.asarray(rig.K[0], dtype=np.float64), np.asarray(rig.K[1], dtype=np.float64)),
        max_angle_deg=float(max_angle_deg),
        baseline=baseline,
    )


def describe(rig: Rig, vr: VirtualRig) -> str:
    T_0_1 = rig.T_cam0_cam1
    between = np.degrees(np.arccos(np.clip((np.trace(T_0_1[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
    tilt = [np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))) for R in vr.R_virtual_cam]
    cams = (0, 1) if vr.mode == "stereo" else (0,)
    used = [_extent(rig, c, vr.R_virtual_cam[c], vr.max_angle_deg)[2] for c in cams]
    text = (f"virtual rig ({vr.mode}): {vr.size[0]} x {vr.size[1]} px, focal {vr.focal:.1f} px, "
            f"baseline {vr.baseline:.4f} m; cam0 and cam1 are {between:.1f} deg apart, the "
            f"virtual axis is {tilt[0]:.1f} deg from cam0")
    if vr.mode == "stereo":
        text += f" and {tilt[1]:.1f} deg from cam1"
    text += (f"; within {vr.max_angle_deg:.0f} deg of it: {100 * used[0]:.0f} % of the cam0 image")
    if vr.mode == "stereo":
        text += f", {100 * used[1]:.0f} % of cam1"
    return text


def stereo_measurements(vr: VirtualRig, px0: np.ndarray, px1: np.ndarray,
                        max_row_px: float = 1.5, min_depth: float = 0.3,
                        max_depth: float = 30.0):
    """Check stereo matches (cam0 pixels px0, cam1 pixels px1, both (N,2)) in
    the virtual pair. Returns virtual right pixels (N,2), a mask (N,) of the
    matches Kimera can use (both rays within the angle limit, same image row
    within `max_row_px`, depth between the limits), and the depths (N,)."""
    n = len(px0)
    if n == 0 or vr.mode != "stereo":
        return np.zeros((n, 2)), np.zeros(n, dtype=bool), np.zeros(n)
    left, ok0 = vr.to_virtual(0, px0)
    right, ok1 = vr.to_virtual(1, px1)
    disparity = left[:, 0] - right[:, 0]
    ok = ok0 & ok1 & (np.abs(left[:, 1] - right[:, 1]) <= max_row_px) & (disparity > 1e-6)
    depth = np.zeros(n)
    depth[ok] = vr.focal * vr.baseline / disparity[ok]
    ok &= (depth >= min_depth) & (depth <= max_depth)
    return right, ok, depth
