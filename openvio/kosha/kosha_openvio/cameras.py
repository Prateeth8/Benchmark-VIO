"""Camera rig of an OpenVIO configuration, for the Python front ends.

Every run has one OpenVIO YAML file (camera, camera1, rig, ...): written from
the LaMAria calibration (calibration.py), or one of OpenVIO's own files for
EuRoC and TUM-VI (config/euroc_stereo.yaml, config/tum_vi_stereo.yaml). The
front ends read the rig from that same file, so the Python side and the
estimator cannot disagree about the calibration.

Models (formulas of OpenVIO's doc/camera_models.md):
  PINHOLE_RADTAN       fx fy cx cy k1 k2 p1 p2   (zero distortion: pinhole)
  FISHEYE_EQUIDISTANT  fx fy cx cy k1 k2 k3 k4   (Kannala-Brandt)

`CameraRig` has the interface the front ends use: ``num_cams``, ``T_i_c``,
``intrinsics``, ``resolution``, ``project`` and ``unproject``.
"""

from __future__ import annotations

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


def read_openvio_yaml(path: str) -> dict:
    """An OpenVIO configuration as a dictionary. The files start with OpenCV's
    ``%YAML:1.0`` line, which is not a YAML directive; it is skipped."""
    import yaml

    with open(path) as f:
        text = "".join(line for line in f if not line.startswith("%"))
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or "camera" not in data or "rig" not in data:
        raise ValueError(f"{path}: not an OpenVIO configuration (no camera / rig section)")
    return data


def rig_from_openvio_yaml(path: str) -> CameraRig:
    data = read_openvio_yaml(path)
    cameras, poses = [], []
    for section, key in (("camera", "imu_from_camera"), ("camera1", "imu_from_camera1")):
        cam = data.get(section)
        if not cam:
            continue
        model = str(cam["model"])
        if model not in MODELS:
            raise ValueError(f"{path}: camera model {model} is not supported by the front ends ({MODELS})")
        params = tuple(float(v) for v in cam["params"])
        if len(params) != 8:
            raise ValueError(f"{path}: {section}.params needs 8 values, got {len(params)}")
        T = np.asarray(data["rig"][key], dtype=np.float64)
        if T.shape != (4, 4) or abs(np.linalg.det(T[:3, :3]) - 1.0) > 1e-3:
            raise ValueError(f"{path}: rig.{key} is not a rigid transform")
        cameras.append(Camera(model, int(cam["width"]), int(cam["height"]), params))
        poses.append(T)
    return CameraRig(cameras, poses, path)


def write_monocular_config(src: str, dst: str) -> None:
    """Copy an OpenVIO configuration without its second camera (the section
    camera1 and rig.imu_from_camera1), text-wise, so the comments stay."""
    out, skip = [], ""  # "section": inside camera1, "matrix": inside imu_from_camera1
    with open(src) as f:
        for line in f:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip(" "))
            is_key = bool(stripped) and not stripped.startswith(("-", "#"))
            if line.startswith("camera1:"):
                skip = "section"
                continue
            if stripped.startswith("imu_from_camera1:"):
                skip = "matrix"
                continue
            if skip == "section" and is_key and indent == 0:
                skip = ""  # the next top-level section
            elif skip == "matrix" and is_key and indent <= 2:
                skip = ""  # the next key of rig, or the next section
            if skip:
                continue
            out.append(line)
    with open(dst, "w") as f:
        f.writelines(out)
