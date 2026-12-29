#!/usr/bin/env python3
"""Run the frozen monocular estimator and write world_from_imu poses."""
import argparse
import json
import os
from pathlib import Path
import socket
import signal
import struct
import subprocess
import sys
import time

from common import ROOT, digest, read_policy, write_json
from package_submission import validate_poses
import numpy as np


def verify_files(root, pins):
    for name, expected in pins.items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Release manifests require relative file paths')
        if digest(root/path) != expected:
            raise ValueError(f'File differs from manifest: {root/path}')


def check_tracks(tracks, src, timestamps):
    """External front end: every image needs a track file made from this input."""
    info = json.loads((tracks/'manifest.json').read_text())
    if info['input_manifest_sha256'] != digest(src/'manifest.json'):
        raise ValueError('Tracks were made from a different prepared input')
    if info['frames'] != len(timestamps):
        raise ValueError('Tracks do not cover every image')
    missing = [t for t in timestamps if not (tracks/'bin'/f'{t}.bin').is_file()]
    if missing:
        raise ValueError(f'{len(missing)} images have no track file, first {missing[0]}')
    return info


def run(src, out, runtime, policy_path, tracks=None):
    policy = read_policy(policy_path)
    frontend = policy.get('frontend', 'native_klt')
    if (frontend == 'disk_lightglue') != (tracks is not None):
        raise ValueError('--tracks is required by, and only allowed with, a disk_lightglue policy')
    manifest = json.loads((src/'manifest.json').read_text())
    if manifest['sensors'] != ['cam0','imu0'] or (src/'dataset/mav0/cam1').exists():
        raise ValueError('Expected a strictly monocular sensor view')
    if manifest['policy_sha256'] != digest(policy_path):
        raise ValueError('Input was prepared with a different policy')
    verify_files(src, manifest['output_sha256'])
    runtime_manifest = json.loads((runtime/'manifest.json').read_text())
    verify_files(runtime, runtime_manifest['sha256'])
    calibration = json.loads((src/'calib.json').read_text())['value0']
    if any(len(calibration[k]) != 1 for k in ('intrinsics','T_imu_cam','resolution')):
        raise ValueError('Native calibration must have exactly one camera')
    config = ROOT/policy['native_config']
    timestamps = np.loadtxt(src/'image_timestamps_ns.txt', dtype=np.int64, ndmin=1)
    tracks_info = check_tracks(tracks, src, timestamps.tolist()) if tracks else None
    out.mkdir(parents=True, exist_ok=False)
    env = {k:v for k,v in os.environ.items() if not k.startswith('BASALT_')}
    env.update(policy['environment'])
    env.update(LD_PRELOAD=str(runtime/'libmono_reader.so'), LD_LIBRARY_PATH=str(runtime),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', BASALT_OBS_DUMP=str(out/'obs'))
    if tracks:
        # The tracks replace the output of Basalt's optical flow frame by frame.
        env.update(BASALT_TRACKS_DIR=str(tracks/'bin'), BASALT_TRACKS_MODE='replace')
    command = [str(runtime/'basalt_vio'),'--dataset-path',str(src/'dataset'),
        '--dataset-type','euroc','--cam-calib',str(src/'calib.json'), '--config-path',str(config),
        '--save-trajectory','tum','--show-gui','false','--num-threads',str(policy['threads']),
        '--use-imu','true']
    pins = {str(p):digest(p) for p in (Path(__file__), policy_path, config)}
    info = dict(command=command, host=socket.gethostname(), started=time.time(), sha256=pins,
                input_manifest_sha256=digest(src/'manifest.json'),
                runtime_manifest_sha256=digest(runtime/'manifest.json'),
                environment={k:v for k,v in env.items() if k.startswith('BASALT_')},
                pose_frame='world_from_imu', input=str(src), policy=str(policy_path),
                frontend=frontend, tracks=str(tracks) if tracks else None,
                tracks_manifest_sha256=digest(tracks/'manifest.json') if tracks else None)
    write_json(out/'run_info.json', info)
    started = time.monotonic()
    try:
        with (out/'native.log').open('w') as log:
            process = subprocess.Popen(['/usr/bin/time','-v','-o',str(out/'time.txt')] + command,
                cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=policy['native_timeout_s'])
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
        info['returncode'] = code
        if code:
            raise subprocess.CalledProcessError(code, command)
    except Exception as error:
        info['error'] = str(error)
        raise
    finally:
        info['native_wrapper_wall_s'] = time.monotonic() - started
        write_json(out/'run_info.json', info)
    for name, sha in pins.items():
        if digest(name) != sha:
            raise ValueError('Run source changed while processing')
    native_log = (out/'native.log').read_text()
    if 'MONO_READER: exactly one camera, cam0' not in native_log:
        raise ValueError('One-camera reader override was not active')
    if tracks and f"BASALT_TRACKS_DIR: {tracks/'bin'} mode replace" not in native_log:
        raise ValueError('The native front end did not read the external tracks')
    if not tracks and 'BASALT_TRACKS_DIR: off' not in native_log:
        raise ValueError('External tracks were active in a native_klt run')
    with (out/'coverage.json').open('w') as stream:
        subprocess.run([sys.executable,str(ROOT/'scripts/tum_to_submission.py'),
            str(out/'trajectory.txt'),str(src/'image_timestamps_ns.txt'),str(out/'estimate.txt')],
            stdout=stream, check=True)
    validate_poses((out/'estimate.txt').read_text(), timestamps)
    cameras, observations = set(), 0
    files = sorted((out/'obs').glob('*.bin'))
    for file in files:
        raw = file.read_bytes()
        if len(raw) % 16:
            raise ValueError('Malformed native observation file')
        for _, camera, _, _ in struct.iter_unpack('<iiff', raw):
            cameras.add(camera)
            observations += 1
    if cameras != {0}:
        raise ValueError('Non-mono or empty observations')
    audit = dict(camera_ids=sorted(cameras), observations=observations, frames=len(files),
                 input_cameras=1, no_cam1_view=True, frontend=frontend)
    if tracks:
        # The observation dump is written after the tracks are applied, so it
        # must hold exactly the records the front end wrote.
        audit['external_track_records'] = tracks_info['records']
        if observations != tracks_info['records'] or len(files) != tracks_info['frames']:
            raise ValueError(f"Estimator saw {observations} observations in {len(files)} frames, "
                             f"front end wrote {tracks_info['records']} in {tracks_info['frames']}")
    write_json(out/'sensor_audit.json', audit)
    write_json(out/'result.json', dict(sequence=manifest['sequence'], input=str(src),
        estimate_sha256=digest(out/'estimate.txt'), pose_frame='world_from_imu',
        policy_sha256=digest(policy_path), native_config_sha256=digest(config),
        input_manifest_sha256=digest(src/'manifest.json'),
        runtime_manifest_sha256=digest(runtime/'manifest.json'),
        frontend=frontend, format_complete=True, accuracy_evaluated=False))
    print(f'Wrote {out / "estimate.txt"}; sensor/coverage checks passed, accuracy not evaluated.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--runtime', type=Path, default=ROOT/'build/native/runtime')
    parser.add_argument('--policy', type=Path, default=ROOT/'configs/mono.json')
    parser.add_argument('--tracks', type=Path,
                        help='output of scripts/make_tracks.py (disk_lightglue policies)')
    args = parser.parse_args()
    run(args.input.resolve(), args.out.resolve(), args.runtime.resolve(), args.policy.resolve(),
        args.tracks.resolve() if args.tracks else None)
