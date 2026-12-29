#!/usr/bin/env python3
"""Check that a benchmark run folder (run_benchmark.sh) is complete and that
its numbers are those of a working pipeline, not only of one that ran.

    check_run.py <output-root>/<front end>/<tag>/<run-name>

Exit status 1 names every problem found. Accuracy is not judged here.
"""
import argparse
import json
from pathlib import Path
import sys


def check(run_dir):
    problems, notes = [], []
    required = ['input/manifest.json', 'input/calib.json', 'run/trajectory.txt', 'run/estimate.txt',
                'run/coverage.json', 'run/sensor_audit.json', 'run/result.json', 'run/native.log',
                'eval/metrics.csv', 'eval/eval.json', 'eval/trajectory_plot.png']
    prepared = json.loads((run_dir/'input/manifest.json').read_text()) if (run_dir/'input/manifest.json').is_file() else {}
    learned = prepared.get('frontend') == 'disk_lightglue'
    if learned:
        required += ['tracks/manifest.json', 'tracks/frame_stats.csv']
    for name in required:
        path = run_dir/name
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f'{name} is missing or empty')
    if problems:
        return problems, notes

    images = prepared['images']
    if learned:
        tracks = json.loads((run_dir/'tracks/manifest.json').read_text())
        mean = tracks['mean_per_frame']
        notes.append(f"front end on {tracks['device']}: {tracks['frames_per_s']:.1f} images/s, per image "
                     f"{mean['detected']:.0f} detections, {mean['tracked']:.0f} tracks continued, "
                     f"{mean['tracks']:.0f} tracks, median track age {tracks['median_track_age_frames']} frames")
        if not tracks['device'].startswith('cuda'):
            notes.append('WARNING: the front end ran on the CPU (torch saw no CUDA device)')
        if mean['detected'] < 100:
            problems.append('DISK finds fewer than 100 keypoints per image')
        if mean['tracked'] < 30:
            problems.append('fewer than 30 tracks per image survive LightGlue and MAGSAC++')
        if tracks['magsac_frames'] < 0.5 * (tracks['frames'] - 1):
            problems.append('MAGSAC++ estimated a model on fewer than half of the images')
        audit = json.loads((run_dir/'run/sensor_audit.json').read_text())
        if audit.get('external_track_records') != audit['observations']:
            problems.append('the estimator did not see the observations the front end wrote')
    coverage = json.loads((run_dir/'run/coverage.json').read_text())
    notes.append(f"estimator: {coverage['estimates']} poses for {coverage['images']} images "
                 f"({coverage['images_before_first_estimate']} before the first estimate, "
                 f"{coverage['gap_filled_after_init']} filled later)")
    if coverage['images'] != images:
        problems.append('the estimator saw a different number of images than were prepared')
    if coverage['estimates'] < 0.5 * images:
        problems.append('the estimator produced poses for fewer than half of the images')
    result = json.loads((run_dir/'eval/eval.json').read_text())
    notes.append(f"ground truth ({result['gt_sensor']} poses): {result['evaluated_gt_poses']} poses compared, "
                 f"ATE rmse {result['ate_rmse_m']:.3f} m ({result['alignment']}), sim3 scale {result['sim3_scale']:.3f}")
    if result['evaluated_gt_poses'] < 10:
        problems.append('fewer than 10 ground-truth poses overlap the estimate')
    return problems, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    problems, notes = check(args.run_dir.resolve())
    for note in notes:
        print(note)
    for problem in problems:
        print('ERROR: ' + problem)
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
