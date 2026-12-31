"""Camera rig for the Python front end, read from the Kalibr file OpenVINS itself
uses (config/<dataset>/kalibr_imucam_chain.yaml), so the front end and the
estimator cannot disagree about the calibration.

Models:
  PINHOLE_RADTAN       fx fy cx cy k1 k2 p1 p2   (Kalibr pinhole + radtan; EuRoC)
  FISHEYE_EQUIDISTANT  fx fy cx cy k1 k2 k3 k4   (Kalibr pinhole + equidistant, Kannala-Brandt; TUM-VI)

`CameraRig` has the interface the front end uses: ``num_cams``, ``T_i_c``,
``intrinsics``, ``resolution``, ``project`` and ``unproject``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

MODELS = ("PINHOLE_RADTAN", "FISHEYE_EQUIDISTANT")


@dataclass
class Camera:
    model: str
    width: int
    height: int
    params: Tuple[float, ...]  # fx fy cx cy + four distortion coefficients

    def project(self, points: np.ndarray):
        """Points (N,3) in the camera frame -> pixels (N,2), valid (N,)."""
        fx, fy, cx, cy, d0, d1, d2, d3 = self.params
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if self.model == "PINHOLE_RADTAN":
            valid = p[:, 2] > 1e-9
            z = np.where(valid, p[:, 2], 1.0)
            x, y = p[:, 0] / z, p[:, 1] / z
            r2 = x * x + y * y
            radial = 1.0 + d0 * r2 + d1 * r2 * r2
            xd = x * radial + 2.0 * d2 * x * y + d3 * (r2 + 2.0 * x * x)
            yd = y * radial + d2 * (r2 + 2.0 * y * y) + 2.0 * d3 * x * y
        else:
            r = np.hypot(p[:, 0], p[:, 1])
            theta = np.arctan2(r, p[:, 2])
            t2 = theta * theta
            theta_d = theta * (1.0 + t2 * (d0 + t2 * (d1 + t2 * (d2 + t2 * d3))))
            scale = np.where(r > 1e-12, theta_d / np.maximum(r, 1e-12), 1.0)
            xd, yd = scale * p[:, 0], scale * p[:, 1]
            valid = (np.linalg.norm(p, axis=1) > 1e-9) & (theta < np.pi - 1e-3)
        px = np.stack([fx * xd + cx, fy * yd + cy], axis=1)
        return px, valid & np.isfinite(px).all(axis=1)

    def unproject(self, px: np.ndarray):
        """Pixels (N,2) -> unit rays (N,3) in the camera frame, valid (N,)."""
        fx, fy, cx, cy, d0, d1, d2, d3 = self.params
        q = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        xd, yd = (q[:, 0] - cx) / fx, (q[:, 1] - cy) / fy
        if self.model == "PINHOLE_RADTAN":
            x, y = xd.copy(), yd.copy()
            if d0 != 0.0 or d1 != 0.0 or d2 != 0.0 or d3 != 0.0:
                for _ in range(20):  # fixed-point inversion of the distortion
                    r2 = x * x + y * y
                    radial = 1.0 + d0 * r2 + d1 * r2 * r2
                    dx = 2.0 * d2 * x * y + d3 * (r2 + 2.0 * x * x)
                    dy = d2 * (r2 + 2.0 * y * y) + 2.0 * d3 * x * y
                    x, y = (xd - dx) / radial, (yd - dy) / radial
            rays = np.stack([x, y, np.ones(len(q))], axis=1)
        else:
            theta_d = np.hypot(xd, yd)
            theta = theta_d.copy()
            for _ in range(10):  # Newton steps on the polynomial
                t2 = theta * theta
                f = theta * (1.0 + t2 * (d0 + t2 * (d1 + t2 * (d2 + t2 * d3)))) - theta_d
                df = 1.0 + t2 * (3.0 * d0 + t2 * (5.0 * d1 + t2 * (7.0 * d2 + t2 * 9.0 * d3)))
                theta = theta - f / np.where(np.abs(df) > 1e-9, df, 1.0)
            s = np.where(theta_d > 1e-12, np.sin(theta) / np.maximum(theta_d, 1e-12), 1.0)
            rays = np.stack([s * xd, s * yd, np.cos(theta)], axis=1)
        norm = np.linalg.norm(rays, axis=1, keepdims=True)
        valid = np.isfinite(rays).all(axis=1) & (norm[:, 0] > 1e-9)
        rays = rays / np.where(norm > 1e-9, norm, 1.0)
        return rays, valid


@dataclass
class CameraRig:
    cameras: List[Camera]
    T_imu_cam: List[np.ndarray]  # per camera: 4x4, p_imu = R p_cam + t
    source: str = ""

    @property
    def num_cams(self) -> int:
        return len(self.cameras)

    def T_i_c(self, cam: int) -> np.ndarray:
        return self.T_imu_cam[cam].copy()

    def intrinsics(self, cam: int) -> np.ndarray:
        return np.asarray(self.cameras[cam].params[:4], dtype=np.float64)

    def resolution(self, cam: int) -> np.ndarray:
        return np.asarray([self.cameras[cam].width, self.cameras[cam].height], dtype=np.int64)

    def project(self, cam: int, points: np.ndarray):
        return self.cameras[cam].project(points)

    def unproject(self, cam: int, px: np.ndarray):
        return self.cameras[cam].unproject(px)

    def monocular(self) -> "CameraRig":
        return CameraRig(self.cameras[:1], self.T_imu_cam[:1], self.source)

    def baseline(self) -> float:
        if self.num_cams < 2:
            return 0.0
        return float(np.linalg.norm(self.T_imu_cam[0][:3, 3] - self.T_imu_cam[1][:3, 3]))

    def axes_angle_deg(self) -> float:
        if self.num_cams < 2:
            return 0.0
        c = float(self.T_imu_cam[0][:3, 2] @ self.T_imu_cam[1][:3, 2])
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _numbers(text: str) -> List[float]:
    return [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", text)]


def rig_from_kalibr(path: str, num_cams: int = 2) -> CameraRig:
    """The first `num_cams` cameras of a Kalibr camchain-imucam file (the subset of YAML OpenVINS's files use)."""
    text = "\n".join(line.split("#", 1)[0] for line in open(path).read().splitlines())
    blocks = re.split(r"^(cam\d+):[ \t]*$", text, flags=re.M)  # [before, name, body, name, body, ...]
    found = {blocks[i]: blocks[i + 1] for i in range(1, len(blocks) - 1, 2)}
    cameras, poses = [], []
    for cam in range(num_cams):
        body = found.get(f"cam{cam}")
        if body is None:
            raise ValueError(f"{path} has no cam{cam}")

        def entry(key):
            m = re.search(rf"^\s*{key}:\s*\[(.*?)\]", body, re.M | re.S)
            if m is None:
                raise ValueError(f"{path}: cam{cam} has no {key}")
            return _numbers(m.group(1))

        m = re.search(r"^\s*distortion_model:\s*(\w+)", body, re.M)
        model = {"radtan": "PINHOLE_RADTAN", "equidistant": "FISHEYE_EQUIDISTANT"}.get(m.group(1) if m else "")
        if model is None:
            raise ValueError(f"{path}: cam{cam}: distortion model {m.group(1) if m else None!r} is not supported")
        # EuRoC's file has T_imu_cam (camera in IMU), TUM-VI's T_cam_imu (its inverse)
        m = re.search(r"^\s*(T_imu_cam|T_cam_imu):\s*\n((?:\s*-\s*\[.*?\]\s*\n?){4})", body, re.M)
        if m is None:
            raise ValueError(f"{path}: cam{cam} has no T_imu_cam / T_cam_imu (4 rows)")
        T = np.asarray(_numbers(m.group(2)), dtype=np.float64).reshape(4, 4)
        if m.group(1) == "T_cam_imu":
            T = np.linalg.inv(T)
        intrinsics, distortion, resolution = entry("intrinsics"), entry("distortion_coeffs"), entry("resolution")
        if len(intrinsics) != 4 or len(distortion) != 4 or len(resolution) != 2:
            raise ValueError(f"{path}: cam{cam}: unexpected intrinsics / distortion_coeffs / resolution")
        cameras.append(Camera(model, int(resolution[0]), int(resolution[1]), tuple(intrinsics + distortion)))
        poses.append(T)
    return CameraRig(cameras, poses, str(path))
