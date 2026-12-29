"""DISK + LightGlue + MAGSAC++ front end of Basalt-VIO-Kosha, packaged so that
several VIO back ends can consume its tracks from files.

Modules that need torch / kornia (frontend, preprocess) are imported only
where they are used, so calibration, track files and evaluation work without
them.
"""

__version__ = "1.0"
