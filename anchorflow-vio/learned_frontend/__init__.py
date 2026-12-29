"""Learned front end for AnchorFlow VIO: DISK keypoints, LightGlue matching and
MAGSAC++ outlier rejection (all through kornia / OpenCV), ported from the
front end of Basalt-VIO-Kosha (kosha_vio/frontend.py, versions 1-3) and reduced
to the one camera AnchorFlow uses.

It runs ahead of the native estimator and writes one track file per image
(``tracks_io``); the patched Basalt reads them through ``BASALT_TRACKS_DIR`` in
place of its own optical flow. Only ``tracks_io`` is importable without torch.
"""
