"""Learned front end for the stereo MSCKF: DISK keypoints, LightGlue matching
and MAGSAC++ outlier rejection (all through kornia / OpenCV), ported from the
first front end of Basalt-VIO-Kosha (kosha_vio/frontend.py, versions 1-3).

It replaces src/image_processor.cpp of msckf_vio (FAST corners, KLT tracking,
2-point RANSAC) and produces what that node publishes: for every stereo pair
the features with an id that is stable over time and their positions in cam0
and cam1.
"""
