"""Track files exchanged with the native estimator.

One file per image, ``<timestamp_ns>.bin``: little-endian records of
``int32 track id, int32 camera, float32 x, float32 y`` (16 bytes). This is the
record the patched Basalt reads through ``BASALT_TRACKS_DIR`` (see
``applyExternalTracks`` in patches/basalt-f29.patch) and writes through
``BASALT_OBS_DUMP``. A track id denotes one landmark across frames.
"""
from pathlib import Path

import numpy as np

RECORD = np.dtype([('id', '<i4'), ('cam', '<i4'), ('x', '<f4'), ('y', '<f4')])
MAX_ID = np.iinfo(np.int32).max


def pack_tracks(ids, points, cam=0):
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(ids) != len(points):
        raise ValueError('ids and points differ in length')
    if len(ids) and (ids.min() < 0 or ids.max() > MAX_ID):
        raise ValueError('Track ids must fit a nonnegative int32')
    if len(np.unique(ids)) != len(ids):
        raise ValueError('A track id may appear once per image')
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite track position')
    records = np.zeros(len(ids), dtype=RECORD)
    records['id'], records['cam'] = ids, cam
    records['x'], records['y'] = points[:, 0], points[:, 1]
    return records


def write_tracks(directory, timestamp_ns, ids, points, cam=0):
    """Write the tracks of one image; returns the number of records."""
    records = pack_tracks(ids, points, cam)
    (Path(directory)/f'{int(timestamp_ns)}.bin').write_bytes(records.tobytes())
    return len(records)


def read_tracks(path):
    """Records of one track file as a structured array (id, cam, x, y)."""
    raw = Path(path).read_bytes()
    if len(raw) % RECORD.itemsize:
        raise ValueError(f'Malformed track file: {path}')
    return np.frombuffer(raw, dtype=RECORD)
