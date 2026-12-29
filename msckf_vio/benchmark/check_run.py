#!/usr/bin/env python3
"""Check that a benchmark run folder (scripts/run_benchmark.sh) is complete and
that its numbers are those of a working pipeline, not only of one that ran.

    check_run.py <output-root>/<front end>/<tag>/<run-name>

Exit status 1 names every problem found. Accuracy is not judged here.
"""
import argparse
import json
from pathlib import Path
import sys


def check(run_dir):
    problems, notes = [], []
    required = ['run/calib.json', 'run/trajectory.txt', 'run/states.csv', 'run/frame_stats.csv',
                'run/run_info.json', 'eval/metrics.csv', 'eval/eval.json', 'eval/trajectory_plot.png']
    for name in required:
        path = run_dir/name
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f'{name} is missing or empty')
    if problems:
        return problems, notes

    info = json.loads((run_dir/'run/run_info.json').read_text())
    mean, counters, images = info['mean_per_frame'], info['counters'], info['images']
    notes.append(f"front end on {info['device']}: {info['frames_per_s']:.1f} stereo pairs/s, per pair "
                 f"{mean['detected']:.0f} detections, {mean['tracked']:.0f} tracks continued, "
                 f"{mean['tracks']:.0f} tracks, {mean['stereo']:.0f} with a cam1 match, "
                 f"median track age {info['median_track_age_frames']} frames")
    if not info['device'].startswith('cuda'):
        notes.append('WARNING: the front end ran on the CPU (torch saw no CUDA device)')
    if info['status'] != 'ok':
        problems.append(f"the run stopped: {info['failure']}")
    if info['frames_run'] != images:
        problems.append('not every stereo pair was run')
    if mean['detected'] < 100:
        problems.append('DISK finds fewer than 100 keypoints per image')
    if mean['tracked'] < 30:
        problems.append('fewer than 30 tracks per pair survive LightGlue and MAGSAC++')
    if mean['stereo'] < 5:
        problems.append('fewer than 5 tracks per pair have a cam1 match (stereo geometry or calibration?)')
    if info['magsac_frames'] < 0.5 * (info['frames_run'] - 1):
        problems.append('MAGSAC++ estimated a model on fewer than half of the pairs')

    notes.append(f"filter: {info['estimates']} poses for {images} pairs "
                 f"({info['frames_before_initialization']} before initialization), "
                 f"{counters['features_used']} feature tracks used, {counters['features_gated']} rejected by gating, "
                 f"{counters['online_resets']} online resets, {counters['large_updates']} large updates")
    if info['estimates'] < 0.5 * images:
        problems.append('the filter produced poses for fewer than half of the pairs')
    if counters['features_used'] == 0:
        problems.append('no feature track passed the gating test: the filter ran on the IMU alone')
    elif counters['features_used'] < 0.1 * (counters['features_used'] + counters['features_gated']):
        problems.append('fewer than 10 % of the triangulated feature tracks pass the gating test')
    if counters['online_resets'] > 0:
        notes.append(f"WARNING: the filter reset itself {counters['online_resets']} time(s) "
                     '(position uncertainty above the threshold)')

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
