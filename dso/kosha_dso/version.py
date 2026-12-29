"""Pipeline version. Results are stored per version, so that runs of different
versions are never mixed:

    <output-root>/version1/<tag>/<run-name>/

version1  DSO with the DISK + LightGlue + MAGSAC++ front end of
          Basalt-VIO-Kosha (points on the DISK keypoints, image alignment
          started from the front-end motion), IMU, GTSAM visual-inertial back
          end (sliding window with 3D landmarks from the stereo head, pose
          graph with loop closures)
"""

VERSION = "version1"
