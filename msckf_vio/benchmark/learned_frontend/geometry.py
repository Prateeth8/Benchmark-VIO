"""Camera geometry of the front end: pinhole cameras and the calibrated stereo
rig. Only numpy and OpenCV are used here (no torch)."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 0
    height: int = 0

    @classmethod
    def from_basalt_calibration(cls, calibration: dict, cam: int = 0):
        value = calibration['value0']
        entry = value['intrinsics'][cam]
        if entry['camera_type'] != 'pinhole':
            raise ValueError('The front end expects undistorted pinhole images')
        k = entry['intrinsics']
        width, height = (int(v) for v in value['resolution'][cam])
        return cls(float(k['fx']), float(k['fy']), float(k['cx']), float(k['cy']), width, height)

    @property
    def focal(self) -> float:
        return 0.5 * (self.fx + self.fy)

    def normalize(self, px: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> calibrated coordinates (N,2) on the z = 1 plane."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        return np.stack([(px[:, 0] - self.cx) / self.fx, (px[:, 1] - self.cy) / self.fy], axis=1)

    def bearings(self, px: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> unit vectors (N,3) in the camera frame."""
        n = self.normalize(px)
        b = np.concatenate([n, np.ones((len(n), 1))], axis=1)
        return b / np.linalg.norm(b, axis=1, keepdims=True)


def transform_from_basalt(entry: dict) -> np.ndarray:
    """{px,py,pz,qx,qy,qz,qw} -> 4x4 matrix."""
    x, y, z, w = (float(entry[k]) for k in ('qx', 'qy', 'qz', 'qw'))
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = [float(entry[k]) for k in ('px', 'py', 'pz')]
    return T


def imu_from_camera(calibration: dict, cam: int) -> np.ndarray:
    """T_imu_cam (4x4): pose of camera `cam` in the IMU frame."""
    return transform_from_basalt(calibration['value0']['T_imu_cam'][cam])


def _hat(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class StereoRig:
    """cam0 and cam1 with their known relative pose.

    T_c0_c1 is the pose of cam1 in the cam0 frame: p_c0 = R p_c1 + t."""

    def __init__(self, cam0: PinholeCamera, cam1: PinholeCamera, T_c0_c1: np.ndarray):
        self.cam0, self.cam1 = cam0, cam1
        self.T_c0_c1 = np.asarray(T_c0_c1, dtype=np.float64)
        self.R = self.T_c0_c1[:3, :3]
        self.t = self.T_c0_c1[:3, 3]
        self.baseline = float(np.linalg.norm(self.t))
        if self.baseline < 1e-6:
            raise ValueError('The two cameras have no baseline')
        # Essential matrix of the rig: b0^T E b1 = 0.
        self.E = _hat(self.t / self.baseline) @ self.R

    @classmethod
    def from_basalt_calibration(cls, calibration: dict):
        T_i_c0, T_i_c1 = imu_from_camera(calibration, 0), imu_from_camera(calibration, 1)
        return cls(PinholeCamera.from_basalt_calibration(calibration, 0),
                   PinholeCamera.from_basalt_calibration(calibration, 1),
                   np.linalg.inv(T_i_c0) @ T_i_c1)

    def optical_axis_angle_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.R[2, 2], -1.0, 1.0))))

    def epipolar_error(self, px0: np.ndarray, px1: np.ndarray) -> np.ndarray:
        """|b0^T E b1| on unit bearings (the stereo check of Basalt)."""
        b0, b1 = self.cam0.bearings(px0), self.cam1.bearings(px1)
        return np.abs(np.einsum('ni,ij,nj->n', b0, self.E, b1))

    def depths(self, px0: np.ndarray, px1: np.ndarray):
        """Distances (d0, d1) along the two rays of every match, from the
        least-squares solution of d0 b0 = R (d1 b1) + t. A wrong match on the
        epipolar line shows up as a negative distance."""
        b0 = self.cam0.bearings(px0)
        rb1 = self.cam1.bearings(px1) @ self.R.T
        # normal equations of [b0, -R b1] [d0, d1]^T = t
        a = np.einsum('ni,ni->n', b0, rb1)
        p, q = b0 @ self.t, rb1 @ self.t
        det = 1.0 - a * a
        ok = det > 1e-12
        safe = np.where(ok, det, 1.0)
        d0 = np.where(ok, (p - a * q) / safe, -1.0)
        d1 = np.where(ok, (a * p - q) / safe, -1.0)
        return d0, d1

    def inliers(self, px0: np.ndarray, px1: np.ndarray, epipolar_threshold: float,
                min_depth: float) -> np.ndarray:
        """Matches that satisfy the epipolar geometry of the rig and lie in
        front of both cameras, at least `min_depth` [m] away."""
        if len(px0) == 0:
            return np.zeros(0, dtype=bool)
        d0, d1 = self.depths(px0, px1)
        return (self.epipolar_error(px0, px1) < epipolar_threshold) & (d0 > min_depth) & (d1 > min_depth)


def to_gray_u8(image: np.ndarray) -> np.ndarray:
    """uint8 / uint16 image, (H,W) or (H,W,C) -> (H,W) uint8."""
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    elif a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGRA2GRAY if a.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    if a.dtype != np.uint8:
        raise ValueError(f'Unsupported image type {a.dtype}')
    return np.ascontiguousarray(a)
