#!/usr/bin/env python3
"""Run the DISK + LightGlue + MAGSAC++ front end over a prepared input and
write one track file per image for the native estimator.

    make_tracks.py INPUT OUT [--device cuda] [--klt] ...

INPUT is the output of prepare_lamaria_input.py (or prepare_input.py); OUT must
be new and receives
    bin/<timestamp_ns>.bin   tracks of every image (learned_frontend/tracks_io.py)
    frame_stats.csv          per image: detections, matches, tracks, stage times
    manifest.json            settings, software versions, totals
Pass OUT to run_sequence.py --tracks. Needs torch, kornia and OpenCV
(requirements-frontend.txt); a CUDA GPU is used when available.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np

from common import ROOT, digest, write_json

sys.path.insert(0, str(ROOT))


def read_inputs(src):
    manifest = json.loads((src/'manifest.json').read_text())
    if manifest['sensors'] != ['cam0', 'imu0'] or (src/'dataset/mav0/cam1').exists():
        raise ValueError('Expected a strictly monocular sensor view')
    camera = src/'dataset/mav0/cam0'
    rows = [line.split(',') for line in (camera/'data.csv').read_text().splitlines()
            if line.strip() and not line.startswith('#')]
    stamps = [int(r[0]) for r in rows]
    expected = np.loadtxt(src/'image_timestamps_ns.txt', dtype=np.int64, ndmin=1)
    if not np.array_equal(np.asarray(stamps, dtype=np.int64), expected):
        raise ValueError('Camera CSV and image timestamp list differ')
    return manifest, stamps, [camera/'data'/r[1].strip() for r in rows]


def peak_gyro_rates(src, stamps):
    """Largest angular rate [rad/s] between consecutive images (0 for the first)."""
    imu = np.loadtxt(src/'dataset/mav0/imu0/data.csv', delimiter=',', comments='#', ndmin=2)
    t, rate = imu[:, 0], np.linalg.norm(imu[:, 1:4], axis=1)
    edges = np.searchsorted(t, np.asarray(stamps, dtype=np.float64), side='right')
    peaks = np.zeros(len(stamps))
    for i in range(1, len(stamps)):
        if edges[i] > edges[i - 1]:
            peaks[i] = rate[edges[i - 1]:edges[i]].max()
    return peaks


def iter_images(paths, workers, lookahead=48):
    """Images in order while background threads read ahead (network volumes
    answer slowly file by file)."""
    import cv2
    from learned_frontend.disk_lightglue import to_gray_u8

    def load(path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f'Could not read image {path}')
        return to_gray_u8(image)

    if workers <= 1:
        for path in paths:
            yield load(path)
        return
    pool = ThreadPoolExecutor(max_workers=workers)
    pending, todo = deque(), iter(paths)
    try:
        while True:
            while len(pending) < lookahead:
                path = next(todo, None)
                if path is None:
                    break
                pending.append(pool.submit(load, path))
            if not pending:
                return
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def main():
    from learned_frontend.disk_lightglue import FrontendConfig
    defaults = FrontendConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device', help='cuda / cuda:0 / cpu (default: cuda when available)')
    parser.add_argument('--require-cuda', action='store_true', help='stop instead of running on the CPU')
    parser.add_argument('--max-detections', type=int, default=defaults.max_detections, help='DISK keypoints per image')
    parser.add_argument('--grid-size', type=int, default=defaults.grid_size,
                        help='new tracks: one per empty cell of this size [px]')
    parser.add_argument('--magsac-px', type=float, default=defaults.magsac_px_threshold,
                        help='MAGSAC++ inlier threshold [px]')
    parser.add_argument('--lg-filter-threshold', type=float, default=defaults.lg_filter_threshold)
    parser.add_argument('--klt', action='store_true',
                        help='follow tracks LightGlue does not match with optical flow (Kosha version 3)')
    parser.add_argument('--klt-max-age', type=int, default=defaults.klt_max_age)
    parser.add_argument('--no-amp', action='store_true', help='full precision DISK on CUDA')
    parser.add_argument('--gyro-rate-thresh', type=float, default=3.0,
                        help='peak angular rate [rad/s] above which the MAGSAC++ threshold is relaxed')
    parser.add_argument('--io-workers', type=int, default=16, help='threads reading images ahead; 1 = off')
    args = parser.parse_args()

    src, out = args.input.resolve(), args.out.resolve()
    manifest, stamps, paths = read_inputs(src)
    peaks = peak_gyro_rates(src, stamps)

    import cv2
    import kornia
    import torch
    from tqdm import tqdm
    from learned_frontend.disk_lightglue import DiskLightGlueFrontend, PinholeCamera
    from learned_frontend.tracks_io import write_tracks

    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit('CUDA is not available (torch.cuda.is_available() is False)')
    torch.manual_seed(0)
    cfg = FrontendConfig(max_detections=args.max_detections, grid_size=args.grid_size,
                         magsac_px_threshold=args.magsac_px, lg_filter_threshold=args.lg_filter_threshold,
                         klt_fallback=args.klt, klt_max_age=args.klt_max_age, amp=not args.no_amp)
    camera = PinholeCamera.from_basalt_calibration(json.loads((src/'calib.json').read_text()))
    frontend = DiskLightGlueFrontend(camera, cfg, args.device)
    print(f'device: {frontend.device}, images: {len(stamps)}, front end: DISK + LightGlue + MAGSAC++'
          + (' + optical-flow continuation' if cfg.klt_fallback else ''), flush=True)

    out.mkdir(parents=True, exist_ok=False)
    (out/'bin').mkdir()
    stages = list(frontend.timings)
    records, sums, ages, sudden = 0, np.zeros(5), [], 0
    previous = dict(frontend.timings)
    started = time.perf_counter()
    with (out/'frame_stats.csv').open('w', buffering=1) as stats:
        stats.write('frame,t_ns,detected,matched,tracked,klt,new,tracks,track_age,sudden_motion,peak_gyro_rate,'
                    + ','.join(f'{k}_ms' for k in stages) + ',total_ms\n')
        images = iter_images(paths, args.io_workers)
        # in a log file (no terminal) one progress line every few seconds is enough
        progress = tqdm(zip(stamps, images), total=len(stamps), unit='frame',
                        mininterval=0.5 if sys.stderr.isatty() else 10.0)
        for i, (t_ns, image) in enumerate(progress):
            t_frame = time.perf_counter()
            is_sudden = bool(peaks[i] > args.gyro_rate_thresh)
            tracks = frontend.process(image, sudden_motion=is_sudden)
            records += write_tracks(out/'bin', t_ns, tracks.ids, tracks.points)
            sudden += is_sudden
            sums += [tracks.num_detected, tracks.num_matched, tracks.num_tracked, tracks.num_new, len(tracks.ids)]
            if np.isfinite(tracks.track_age):
                ages.append(tracks.track_age)
            ms = {k: 1000.0 * (frontend.timings[k] - previous[k]) for k in stages}
            previous = dict(frontend.timings)
            age = f'{tracks.track_age:.1f}' if np.isfinite(tracks.track_age) else ''
            stats.write(f'{i},{t_ns},{tracks.num_detected},{tracks.num_matched},{tracks.num_tracked},'
                        f'{tracks.num_klt},{tracks.num_new},{len(tracks.ids)},{age},{int(is_sudden)},{peaks[i]:.3f},'
                        + ','.join(f'{ms[k]:.1f}' for k in stages)
                        + f',{1000.0 * (time.perf_counter() - t_frame):.1f}\n')
            progress.set_postfix(tracked=tracks.num_tracked, new=tracks.num_new, tracks=len(tracks.ids), refresh=False)
    elapsed = time.perf_counter() - started
    n = len(stamps)
    summary = dict(
        frames=n, records=records, input_manifest_sha256=digest(src/'manifest.json'),
        sequence=manifest['sequence'], frontend='disk_lightglue', config=asdict(cfg),
        gyro_rate_thresh=args.gyro_rate_thresh, device=str(frontend.device),
        versions=dict(torch=torch.__version__, kornia=kornia.__version__, opencv=cv2.__version__,
                      numpy=np.__version__),
        mean_per_frame=dict(detected=sums[0] / n, lightglue_matches=sums[1] / n, tracked=sums[2] / n,
                            new=sums[3] / n, tracks=sums[4] / n),
        median_track_age_frames=float(np.median(ages)) if ages else None,
        sudden_motion_frames=int(sudden),
        magsac_frames=frontend.magsac_frames, magsac_skipped_frames=frontend.magsac_skipped,
        wall_s=elapsed, frames_per_s=n / max(elapsed, 1e-9),
        mean_stage_ms={k: 1000.0 * v / n for k, v in frontend.timings.items()},
        script_sha256=digest(Path(__file__)))
    write_json(out/'manifest.json', summary)
    m = summary['mean_per_frame']
    print(f"{n} images in {elapsed:.1f} s ({summary['frames_per_s']:.1f} fps); per image: "
          f"{m['detected']:.0f} detections, {m['lightglue_matches']:.0f} LightGlue matches, "
          f"{m['tracked']:.0f} tracks continued after MAGSAC++, {m['new']:.0f} new, {m['tracks']:.0f} tracks; "
          f"median track age {summary['median_track_age_frames']} frames")
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
