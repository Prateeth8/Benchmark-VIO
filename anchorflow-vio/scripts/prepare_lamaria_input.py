#!/usr/bin/env python3
"""Prepare a cam0/imu0-only view of a LaMAria training sequence stored in the
layout Basalt-VIO-Kosha uses, with its calibration handling:

    <sequence>/cam0/data.csv  cam0/data/*.png     timestamp [ns], filename
    <sequence>/imu0/data.csv                      timestamp [ns], gyro xyz, accel xyz
    <sequence>/calibration.json                   LaMAria pinhole calibration
    <sequence>/gt/pose_gt.txt                     not read here

The original LaMAria layout (asl_folder/, pinhole_calibrations/) is found too.
The output directory has the layout scripts/prepare_input.py writes, so
scripts/run_sequence.py runs on it unchanged. No ground truth is loaded.

Calibration (as kosha_vio/lamaria.py): cam0 intrinsics and T_imu_cam0 from the
pinhole calibration; the IMU noise model of the policy. IMU samples are passed
on as recorded unless one correction is selected:
  --factory-imu FILE      Project Aria factory rectification fixture
                          (configs/factory_imu/*.json, rectified = inv(M) (raw - bias))
  --imu-intrinsics FILE   imu_intrinsics.json of Kosha's check_calibration.py
                          (gyro = M gyro - gyro_bias, accel = accel - accel_bias)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import ROOT, digest, read_policy, write_json
from prepare_input import audit_imu_span


def find_sensors(sequence):
    """Directory holding cam0/ and imu0/: the sequence itself (Kosha layout) or
    one or two levels below it (asl_folder/<name>/)."""
    hits = [sequence] if (sequence/'cam0').is_dir() else (
        sorted(p.parent for p in sequence.glob('*/cam0'))
        or sorted(p.parent for p in sequence.glob('*/*/cam0')))
    hits = [h for h in hits if (h/'cam0/data.csv').is_file() and (h/'imu0/data.csv').is_file()]
    if len(hits) != 1:
        raise ValueError(f'Expected exactly one folder with cam0/data.csv and imu0/data.csv '
                         f'under {sequence}, found {len(hits)}')
    return hits[0]


def find_calibration(sequence, explicit=None):
    if explicit:
        return explicit
    if (sequence/'calibration.json').is_file():
        return sequence/'calibration.json'
    hits = sorted(sequence.glob('pinhole_calibrations/*.json'))
    if len(hits) != 1:
        raise ValueError(f'No calibration.json and {len(hits)} pinhole calibrations in {sequence}; '
                         'pass --calib')
    return hits[0]


def read_image_csv(camera):
    """Rows of ``timestamp [ns], filename``; header lines (with or without '#')
    are skipped and a missing filename means <timestamp>.png."""
    rows = {}
    with (camera/'data.csv').open(newline='') as stream:
        for row in csv.reader(stream):
            if not row or not row[0].strip().isdigit():
                continue
            stamp = row[0].strip()
            name = row[1].strip() if len(row) > 1 and row[1].strip() else stamp + '.png'
            rows[int(stamp)] = Path(name).name
    return sorted(rows.items())


def read_imu_csv(path):
    """Timestamps [ns] (N,) int64 and gyro xyz, accel xyz (N,6), sorted, with
    repeated timestamps dropped. Timestamps are parsed as integers."""
    stamps, values = [], []
    with path.open(newline='') as stream:
        for row in csv.reader(stream):
            if len(row) < 7 or not row[0].strip().isdigit():
                continue
            stamps.append(int(row[0]))
            values.append([float(v) for v in row[1:7]])
    if not stamps:
        raise ValueError(f'No IMU samples in {path}')
    t, v = np.asarray(stamps, dtype=np.int64), np.asarray(values, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError('Nonfinite IMU sample')
    order = np.argsort(t, kind='stable')
    t, v = t[order], v[order]
    keep = np.concatenate(([True], np.diff(t) > 0))
    return t[keep], v[keep], int((~keep).sum())


def imu_is_body(source, tol=1e-9):
    """The conversion takes T_b_s of the camera as T_imu_cam, which holds when
    imu0.T_b_s is the identity or absent."""
    entry = source.get('imu0', {}).get('T_b_s')
    if not entry:
        return True
    q = np.asarray(entry['qvec'], dtype=float)
    q = q / np.linalg.norm(q)
    return bool(np.abs(q[:3]).max() < tol and np.abs(np.asarray(entry['tvec'], dtype=float)).max() < tol)


def calibration(pinhole, template, policy):
    source = json.loads(pinhole.read_text())
    reference = json.loads(template.read_text())['value0']
    cam = source['cam0']
    if str(cam.get('model', 'PINHOLE')).upper() != 'PINHOLE':
        raise ValueError('Use the LaMAria pinhole calibration with the undistorted ASL images')
    if not imu_is_body(source):
        raise ValueError('imu0.T_b_s is not the identity: camera extrinsics are not T_imu_cam')
    q, t = [float(v) for v in cam['T_b_s']['qvec']], [float(v) for v in cam['T_b_s']['tvec']]
    noise = policy['imu_noise']
    identity = dict(px=0., py=0., pz=0., qx=0., qy=0., qz=0., qw=1.)
    return {'value0': {
        'T_imu_cam': [dict(zip(('px','py','pz','qx','qy','qz','qw'), t + q))],
        'intrinsics': [{'camera_type': 'pinhole',
                        'intrinsics': dict(zip(('fx','fy','cx','cy'), [float(v) for v in cam['params'][:4]]))}],
        'resolution': [[int(cam['resolution']['width']), int(cam['resolution']['height'])]],
        'vignette': reference['vignette'][:1],
        'calib_accel_bias': [0.] * len(reference['calib_accel_bias']),
        'calib_gyro_bias': [0.] * len(reference['calib_gyro_bias']),
        'imu_update_rate': float(source.get('imu0', {}).get('imu_rate', 1000.0)),
        'accel_noise_std': [float(noise['accel_noise_std'])] * 3,
        'gyro_noise_std': [float(noise['gyro_noise_std'])] * 3,
        'accel_bias_std': [float(noise['accel_bias_std'])] * 3,
        'gyro_bias_std': [float(noise['gyro_bias_std'])] * 3,
        'T_mocap_world': identity, 'T_imu_marker': identity,
        'mocap_time_offset_ns': 0, 'mocap_to_imu_offset_ns': 0, 'cam_time_offset_ns': 0,
    }}


def correct_imu(values, factory=None, intrinsics=None):
    """values: (N,6) gyro xyz, accel xyz. Returns (corrected copy, description)."""
    values = values.copy()
    if factory is not None and intrinsics is not None:
        raise ValueError('Select at most one IMU correction')
    if factory is not None:
        fac = json.loads(factory.read_text())
        for name, cols in (('gyro', slice(0, 3)), ('accel', slice(3, 6))):
            matrix, bias = np.asarray(fac[name]['M'], dtype=float), np.asarray(fac[name]['bias'], dtype=float)
            if matrix.shape != (3, 3) or bias.shape != (3,) or not np.isfinite(matrix).all() or not np.isfinite(bias).all():
                raise ValueError('Invalid factory IMU coefficients')
            values[:, cols] = np.linalg.solve(matrix, (values[:, cols] - bias).T).T
        return values, dict(mode='factory', file=str(factory), sha256=digest(factory),
                            device=fac.get('device'), recovered_from=fac.get('from'))
    if intrinsics is not None:
        d = json.loads(intrinsics.read_text())
        M = np.asarray(d.get('gyro_matrix', np.eye(3)), dtype=float).reshape(3, 3)
        bg = np.asarray(d.get('gyro_bias', [0, 0, 0]), dtype=float).reshape(3)
        ba = np.asarray(d.get('accel_bias', [0, 0, 0]), dtype=float).reshape(3)
        if not (np.isfinite(M).all() and np.isfinite(bg).all() and np.isfinite(ba).all()):
            raise ValueError('Nonfinite IMU intrinsics')
        if np.abs(M - np.eye(3)).max() > 0.1 or np.abs(bg).max() > 0.2 or np.abs(ba).max() > 3.0:
            raise ValueError('Implausible IMU intrinsics')
        values[:, 0:3] = values[:, 0:3] @ M.T - bg
        values[:, 3:6] = values[:, 3:6] - ba
        return values, dict(mode='kosha_imu_intrinsics', file=str(intrinsics), sha256=digest(intrinsics),
                            note='Estimated against ground truth by check_calibration.py')
    return values, dict(mode='none', note='IMU samples as recorded; the estimator estimates the biases')


def prepare(sequence, out, policy_path, template, calib=None, factory=None, intrinsics=None,
            max_frames=0, subtract_imu_timestamp_ns=None):
    policy = read_policy(policy_path)
    if policy.get('imu_correction') != 'optional':
        raise ValueError('This preparer needs a benchmark policy (configs/disk_lightglue.json or '
                         'configs/klt_reference.json); use prepare_input.py with configs/mono.json')
    if max_frames < 0:
        raise ValueError('max-frames must be nonnegative')
    sensors = find_sensors(sequence)
    camera, imu = sensors/'cam0', sensors/'imu0/data.csv'
    pinhole = find_calibration(sequence, calib)

    shift = policy['subtract_imu_timestamp_ns'] if subtract_imu_timestamp_ns is None else subtract_imu_timestamp_ns
    ns, values, duplicates = read_imu_csv(imu)
    ns = ns - int(shift)
    values, correction = correct_imu(values, factory, intrinsics)

    rows = read_image_csv(camera)
    available = len(rows)
    # Images outside the IMU recording cannot be processed by a VIO.
    head = sum(1 for t, _ in rows if t < ns[0])
    tail = sum(1 for t, _ in rows if t > ns[-1])
    rows = rows[head:len(rows) - tail]
    if max_frames:
        rows = rows[:max_frames]
    if not rows:
        raise ValueError('No image inside the IMU recording')
    timestamps = [t for t, _ in rows]
    for _, name in (rows[0], rows[len(rows) // 2], rows[-1]):
        if not (camera/'data'/name).is_file():
            raise ValueError(f'Missing image {camera/"data"/name}')
    if max_frames:
        keep = ns <= timestamps[-1] + 1000000000
        ns, values = ns[keep], values[keep]
    endpoint_audit = audit_imu_span(ns, timestamps)
    endpoint_audit.update(images_before_imu_dropped=head, images_after_imu_dropped=tail,
                          repeated_imu_timestamps_dropped=duplicates)

    cal = calibration(pinhole, template, policy)
    out.mkdir(parents=True, exist_ok=False)
    view = out/'dataset/mav0'
    (view/'cam0').mkdir(parents=True)
    (view/'imu0').mkdir()
    (view/'cam0/data').symlink_to((camera/'data').resolve(), target_is_directory=True)
    (view/'cam0/data.csv').write_text('#timestamp [ns],filename\n' + ''.join(f'{t},{n}\n' for t, n in rows))
    (out/'image_timestamps_ns.txt').write_text(''.join(f'{t}\n' for t in timestamps))
    with (view/'imu0/data.csv').open('w') as stream:
        stream.write('#timestamp [ns],wx,wy,wz,ax,ay,az\n')
        for t, row in zip(ns, values):
            stream.write(f'{t},' + ','.join(f'{v:.10g}' for v in row) + '\n')
    write_json(out/'calib.json', cal)
    sources = [imu, camera/'data.csv', pinhole, policy_path, template, Path(__file__)]
    outputs = ['dataset/mav0/imu0/data.csv', 'dataset/mav0/cam0/data.csv', 'calib.json', 'image_timestamps_ns.txt']
    manifest = dict(sequence=sequence.name, images=len(rows), source_images=available, imu_rows=len(ns),
        max_frames=max_frames, source_intentionally_skipped_images=0, sensors=['cam0', 'imu0'],
        layout='kosha', policy_sha256=digest(policy_path), frontend=policy.get('frontend', 'native_klt'),
        imu_correction=correction, subtract_imu_timestamp_ns=int(shift),
        endpoint_audit=endpoint_audit,
        source_sha256={str(p.resolve()): digest(p) for p in sources},
        output_sha256={p: digest(out/p) for p in outputs})
    write_json(out/'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sequence', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--policy', type=Path, default=ROOT/'configs/disk_lightglue.json')
    parser.add_argument('--template', type=Path, default=ROOT/'native/calibration_template.json')
    parser.add_argument('--calib', type=Path, help='LaMAria pinhole calibration (default: found in the sequence)')
    parser.add_argument('--factory-imu', type=Path, help='factory rectification fixture, e.g. configs/factory_imu/cc5c2f57.json')
    parser.add_argument('--imu-intrinsics', type=Path, help="imu_intrinsics.json of Kosha's check_calibration.py")
    parser.add_argument('--subtract-imu-timestamp-ns', type=int,
                        help='overrides the policy (the frozen AnchorFlow release subtracts 4200000)')
    parser.add_argument('--max-frames', type=int, default=0, help='first N images only')
    args = parser.parse_args()
    resolve = lambda p: p.resolve() if p else None
    manifest = prepare(args.sequence.resolve(), args.out.resolve(), args.policy.resolve(), args.template.resolve(),
                       resolve(args.calib), resolve(args.factory_imu), resolve(args.imu_intrinsics),
                       args.max_frames, args.subtract_imu_timestamp_ns)
    print(json.dumps({k: manifest[k] for k in ('sequence', 'images', 'imu_rows', 'frontend',
                                                'imu_correction', 'subtract_imu_timestamp_ns', 'endpoint_audit')}))


if __name__ == '__main__':
    main()
