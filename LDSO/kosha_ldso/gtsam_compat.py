"""The few GTSAM names that differ between 4.2 and 4.3.

4.3 has the fixed-lag smoothers in ``gtsam`` and takes the key timestamps as a
dict; 4.2 has them in ``gtsam_unstable`` with a map type of their own. The
attitude factor was renamed.
"""

import gtsam

if hasattr(gtsam, "BatchFixedLagSmoother"):
    BatchFixedLagSmoother = gtsam.BatchFixedLagSmoother
    IncrementalFixedLagSmoother = gtsam.IncrementalFixedLagSmoother

    def key_timestamps(stamps: dict):
        return stamps
else:
    import gtsam_unstable

    BatchFixedLagSmoother = gtsam_unstable.BatchFixedLagSmoother
    IncrementalFixedLagSmoother = gtsam_unstable.IncrementalFixedLagSmoother

    def key_timestamps(stamps: dict):
        out = gtsam_unstable.FixedLagSmootherKeyTimestampMap()
        for key, value in stamps.items():
            out.insert((key, float(value)))
        return out

AttitudeFactorPose3 = getattr(gtsam, "AttitudeFactorPose3", None) or gtsam.Pose3AttitudeFactor


def imu_params(gravity: float):
    """PreintegrationCombinedParams with z up. GTSAM 4.2 adds a covariance for
    "the bias used for preintegration" that defaults to the identity (1 m/s^2,
    1 rad/s), which would swamp the IMU noise; 4.3 removed it."""
    params = gtsam.PreintegrationCombinedParams.MakeSharedU(gravity)
    if hasattr(params, "setBiasAccOmegaInit"):
        import numpy as np

        params.setBiasAccOmegaInit(np.eye(6) * 1e-10)
    return params
