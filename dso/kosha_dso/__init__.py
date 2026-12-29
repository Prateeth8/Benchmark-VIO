"""DSO-Kosha: DSO (Direct Sparse Odometry) with a learned front end (DISK +
LightGlue + MAGSAC++), the IMU and a GTSAM visual-inertial back end with loop
closures. See README_KOSHA.md.

Nothing is imported here: the modules need torch, GTSAM or the compiled pydso
module, and each should fail on its own with a clear message."""

from .version import VERSION

__all__ = ["VERSION"]
