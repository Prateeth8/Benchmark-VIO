#!/usr/bin/env python3
"""Table of the runs named RUN_NAME under an output root of run_benchmark.sh:
one row per front end and sequence, from eval/eval.json and run/run_info.json.

    summarize_runs.py <output-root> full_20261229_120000 [--csv FILE]
"""
import argparse
import csv
import json
from pathlib import Path

COLUMNS = [  # (header, key, format)
    ('sequence', 'sequence', '{}'), ('front end', 'frontend', '{}'), ('images', 'images', '{}'),
    ('poses', 'estimated_poses', '{}'), ('ATE rmse [m]', 'ate_rmse_m', '{:.3f}'),
    ('ATE median [m]', 'ate_median_m', '{:.3f}'), ('ATE % of path', 'ate_rmse_percent_of_path', '{:.2f}'),
    ('sim3 scale', 'sim3_scale', '{:.4f}'), ('ATE rmse sim3 [m]', 'ate_rmse_sim3_m', '{:.3f}'),
    ('rot rmse [deg]', 'ape_rotation_rmse_deg', '{:.2f}'), ('RTE rmse [m]', 'rte_rmse_m', '{:.4f}'),
    ('RRE rmse [deg]', 'rre_rmse_deg', '{:.3f}'), ('GT path [m]', 'gt_path_length_m', '{:.1f}'),
    ('GT poses used', 'evaluated_gt_poses', '{}'), ('tracks/image', 'tracks_per_image', '{:.0f}'),
    ('stereo/image', 'stereo_per_image', '{:.0f}'), ('track age', 'median_track_age_frames', '{:.0f}'),
    ('fps', 'frames_per_s', '{:.1f}'), ('resets', 'online_resets', '{}'),
]


def collect(root, run_name):
    rows = []
    for run_dir in sorted(root.glob(f'*/*/{run_name}')):
        row = dict(frontend=run_dir.parent.parent.name, sequence=run_dir.parent.name, status='no evaluation')
        for name in ('eval/eval.json', 'run/run_info.json'):
            path = run_dir/name
            if not path.is_file():
                continue
            data = json.loads(path.read_text())
            if name == 'eval/eval.json':
                row.update({k: v for k, v in data.items() if v is not None and k not in ('frontend', 'sequence')})
                row['status'] = 'ok'
            else:
                row.update(tracks_per_image=data['mean_per_frame']['tracks'],
                           stereo_per_image=data['mean_per_frame']['stereo'],
                           median_track_age_frames=data['median_track_age_frames'],
                           frames_per_s=data['frames_per_s'], online_resets=data['counters']['online_resets'],
                           features=data['features'])
                row.setdefault('images', data['images'])
                if data['status'] != 'ok':
                    row['status'] = 'run failed'
        rows.append(row)
    return rows


def cell(row, key, fmt):
    value = row.get(key)
    return '' if value is None else fmt.format(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('run_name')
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    rows = collect(args.root.resolve(), args.run_name)
    if not rows:
        raise SystemExit(f'No run named {args.run_name} under {args.root}')
    table = [[h for h, _, _ in COLUMNS] + ['features', 'status']]
    table += [[cell(r, k, f) for _, k, f in COLUMNS] + [r.get('features', ''), r['status']] for r in rows]
    if args.csv:
        with args.csv.open('w', newline='') as stream:
            csv.writer(stream).writerows(table)
    # the columns that matter at a glance; the CSV holds all of them
    show = [0, 1, 2, 3, 4, 6, 7, 8, 9, 14, 15, 18, len(table[0]) - 1]
    widths = [max(len(line[i]) for line in table) for i in show]
    print()
    for n, line in enumerate(table):
        print('  '.join(line[i].ljust(w) for i, w in zip(show, widths)))
        if n == 0:
            print('  '.join('-' * w for w in widths))
    if args.csv:
        print(f'\nall columns: {args.csv}')


if __name__ == '__main__':
    main()
