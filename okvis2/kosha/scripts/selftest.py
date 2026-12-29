#!/usr/bin/env python3
"""Checks of the track bookkeeping and of the tracks file that need neither a
GPU nor data (a few seconds). Part of `run_benchmark.sh smoke`.

    python scripts/selftest.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kosha_okvis2.tracks import TrackStore, TrackTable, read_tracks  # noqa: E402


def main() -> None:
    # --- joining tracks -----------------------------------------------------------
    table = TrackTable(num_cams=2)
    a, b, c, d = (int(i) for i in table.new(4))
    for frame in range(0, 5):
        table.observe(a, 0, frame)          # a: cam0, frames 0-4
    for frame in range(3, 8):
        table.observe(b, 0, frame)          # b: cam0, frames 3-7 (overlaps a)
    for frame in range(6, 9):
        table.observe(c, 0, frame)          # c: cam0, frames 6-8
    table.observe(d, 1, 2)                  # d: cam1, frame 2
    assert not table.join(a, b), "two tracks seen in the same image must not be joined"
    assert table.join(a, c), "a broken track must be joined"
    assert table.find(c) == a, "the older id is kept"
    assert table.join(a, d), "a stereo pair must be joined"
    assert not table.join(b, d), "joined track now overlaps b in cam0"
    assert table.seen_in(d, 0, 7) and not table.seen_in(d, 0, 5)
    assert (table.num_joined, table.num_refused) == (2, 2)
    assert table.roots().tolist() == [a, b, a, a]

    # --- final ids and the file ---------------------------------------------------
    rng = np.random.default_rng(0)
    table = TrackTable(num_cams=2)
    store = TrackStore(num_cams=2)
    ids0 = table.new(5)
    ids1 = table.new(3)
    for frame in range(3):
        for i in ids0:
            table.observe(int(i), 0, frame)
        for i in ids1:
            table.observe(int(i), 1, frame)
        store.add(1_000_000_000 + 50_000_000 * frame,
                  [rng.uniform(0, 500, (5, 2)), rng.uniform(0, 500, (3, 2))], [ids0, ids1])
    assert table.join(int(ids0[1]), int(ids1[2]))
    stats = store.finalize(table)
    assert stats["frames"] == 3 and stats["tracks"] == 7 and stats["observations"] == 24, stats
    assert stats["tracks_in_all_cameras"] == 1 and stats["duplicates_removed"] == 0, stats
    assert stats["track_length_median"] == 3, stats

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tracks.bin")
        store.write(path, keypoint_size=8.0)
        t_ns, points, ids, size = read_tracks(path)
        expected = 8 + 24 + 3 * (8 + (4 + 5 * 16) + (4 + 3 * 16))
        assert Path(path).stat().st_size == expected, "file layout differs from ExternalTracks.cpp"
    assert size == 8.0 and list(t_ns) == store.t_ns
    for f in range(3):
        for c in range(2):
            assert np.array_equal(points[f][c], store.points[f][c])
            assert np.array_equal(ids[f][c], store.ids[f][c])
            assert len(np.unique(ids[f][c])) == len(ids[f][c])
    assert ids[0][1][2] == ids[0][0][1], "a stereo pair must share its id"
    print("self test passed: track joining, final ids, tracks file")


if __name__ == "__main__":
    main()
