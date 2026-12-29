"""Learned visual front end for LARVIO: DISK keypoints, LightGlue matching and
MAGSAC++ outlier rejection (kornia / OpenCV), ported from the first front end
of Basalt-VIO-Kosha (kosha_vio/frontend.py) and reduced to the one camera
LARVIO uses.

It runs ahead of the estimator and writes one track file per sequence
(``tracks_io``). ``larvio_tracks`` (app/larvioTracks.cpp) reads that file in
place of LARVIO's own ImageProcessor.

``tracks_io``, ``lamaria`` and ``evaluation`` are importable without torch.
"""
