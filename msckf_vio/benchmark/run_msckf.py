#!/usr/bin/env python3
"""Stereo MSCKF (msckf_vio) with the DISK + LightGlue + MAGSAC++ front end on
one stereo + IMU sequence in ASL layout.

    run_msckf.py <data-root>/R_01_easy OUT [--max-frames 1000] [--config configs/lamaria.json]

The sequence holds cam0/, cam1/, imu0/ and calibration.json, the layout
Basalt-VIO-Kosha reads (the original LaMAria layout with one level more is found
too). The calibration is converted exactly as there (lamaria.py).

OUT must be new and receives
    trajectory.txt    timestamp [ns] tx ty tz qx qy qz qw, pose of the IMU in the
                      gravity-aligned world of the filter, one line per frame
                      the filter processed
    states.csv        velocity, biases and standard deviations per frame
    frame_stats.csv   front-end and filter numbers per frame, stage times
    calib.json        the calibration used (Basalt layout)
    run_info.json     settings, software versions, totals
Compare with the ground truth with evaluate_gt.py.

Needs torch, kornia, OpenCV (requirements.txt) and the pymsckf module
(scripts/setup_runpod.sh builds it). A CUDA GPU is used when available.
"""
import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MSCKF_NOISE_KEYS = ('noise_gyro', 'noise_acc', 'noise_gyro_bias', 'noise_acc_bias')


def parse_value(text):
    """'0.5' -> 0.5, 'true' -> True, '12' -> 12."""
    low = text.strip().lower()
    if low in ('true', 'false'):
        return low == 'true'
    try:
        return int(low)
    except ValueError:
        return float(low)


def apply_overrides(target, pairs, known, what):
    for pair in pairs:
        key, sep, value = pair.partition('=')
        key = key.strip()
        if not sep or key not in known:
            raise SystemExit(f"--{what} expects KEY=VALUE with KEY one of: {', '.join(sorted(known))}")
        target[key] = parse_value(value)


def find_calibration(sequence, explicit=None):
    if explicit:
        return explicit
    if (sequence/'calibration.json').is_file():
        return sequence/'calibration.json'
    hits = sorted(sequence.glob('pinhole_calibrations/*.json'))
    if len(hits) != 1:
        raise SystemExit(f'No calibration.json and {len(hits)} pinhole calibrations in {sequence}; pass --calib')
    return hits[0]


def load_imu_intrinsics(path):
    """imu_intrinsics.json of Basalt-VIO-Kosha's check_calibration.py ->
    (gyro matrix 3x3, gyro bias, accel bias): gyro = M gyro - bg, accel = accel - ba."""
    d = json.loads(Path(path).read_text())
    M = np.asarray(d.get('gyro_matrix', np.eye(3)), dtype=float).reshape(3, 3)
    bg = np.asarray(d.get('gyro_bias', [0, 0, 0]), dtype=float).reshape(3)
    ba = np.asarray(d.get('accel_bias', [0, 0, 0]), dtype=float).reshape(3)
    if not (np.isfinite(M).all() and np.isfinite(bg).all() and np.isfinite(ba).all()):
        raise SystemExit(f'{path}: nonfinite IMU intrinsics')
    if np.abs(M - np.eye(3)).max() > 0.1 or np.abs(bg).max() > 0.2 or np.abs(ba).max() > 3.0:
        raise SystemExit(f'{path}: implausible IMU intrinsics')
    return M, bg, ba


def filter_options(config, calibration):
    """Options of pymsckf.Msckf: the 'msckf' block of the config; with
    imu_noise 'calibration' the four IMU noise values come from calib.json."""
    options = dict(config['msckf'])
    mode = config.get('imu_noise', 'msckf')
    if mode == 'calibration':
        v = calibration['value0']
        options.update(noise_gyro=float(v['gyro_noise_std'][0]), noise_acc=float(v['accel_noise_std'][0]),
                       noise_gyro_bias=float(v['gyro_bias_std'][0]), noise_acc_bias=float(v['accel_bias_std'][0]))
    elif mode != 'msckf':
        raise SystemExit(f"imu_noise must be 'msckf' or 'calibration', not {mode!r}")
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sequence', type=Path, help='folder with cam0, cam1, imu0, calibration.json')
    parser.add_argument('out', type=Path, help='new output folder')
    parser.add_argument('--config', type=Path, default=HERE/'configs/lamaria.json')
    parser.add_argument('--calib', type=Path, help='LaMAria pinhole calibration or a Basalt calibration '
                                                   '(default: found in the sequence)')
    parser.add_argument('--max-frames', type=int, default=0, help='first N stereo pairs only; 0 = all')
    parser.add_argument('--device', help='cuda / cuda:0 / cpu (default: cuda when available)')
    parser.add_argument('--require-cuda', action='store_true', help='stop instead of running the front end on the CPU')
    parser.add_argument('--set', dest='msckf_set', action='append', default=[], metavar='KEY=VALUE',
                        help='override a filter option of the config, e.g. --set noise_feature=0.02')
    parser.add_argument('--frontend-set', action='append', default=[], metavar='KEY=VALUE',
                        help='override a front-end option, e.g. --frontend-set max_detections=2048')
    parser.add_argument('--imu-noise', choices=['msckf', 'calibration'],
                        help="'msckf': the values of the config; 'calibration': those of calib.json")
    parser.add_argument('--calib-imu-noise', choices=['tuned', 'datasheet'], default='tuned',
                        help='IMU noise written to calib.json (as --imu-noise of Basalt-VIO-Kosha)')
    parser.add_argument('--features', choices=['all', 'stereo'],
                        help="'stereo': only tracks with a cam1 match reach the filter, as in msckf_vio; "
                             "'all': tracks seen by cam0 only are used too")
    parser.add_argument('--klt', action='store_true',
                        help='follow tracks LightGlue does not match with optical flow (Kosha version 3)')
    parser.add_argument('--imu-intrinsics', type=Path,
                        help="imu_intrinsics.json of Basalt-VIO-Kosha's check_calibration.py")
    parser.add_argument('--io-workers', type=int, default=16, help='threads reading images ahead; 1 = off')
    args = parser.parse_args()

    sequence, out = args.sequence.resolve(), args.out.resolve()
    if out.exists():
        raise SystemExit(f'{out} exists already')
    config = json.loads(args.config.read_text())
    if args.imu_noise:
        config['imu_noise'] = args.imu_noise
    if args.features:
        config['features'] = args.features
    if config.get('features', 'all') not in ('all', 'stereo'):
        raise SystemExit("features must be 'all' or 'stereo'")
    apply_overrides(config['msckf'], args.msckf_set, set(config['msckf']) | {'max_jacobian_rows'}, 'set')

    # Imports that need the environment come after the argument check.
    import cv2
    import kornia
    import torch
    from scipy.spatial.transform import Rotation
    from tqdm import tqdm

    from dataset import EurocDataset
    from lamaria import convert_calibration, is_basalt_calibration
    from learned_frontend.disk_lightglue import DiskLightGlueFrontend, FrontendConfig
    from learned_frontend.geometry import StereoRig, imu_from_camera, to_gray_u8
    try:
        import pymsckf
    except ImportError as error:
        raise SystemExit(f'The pymsckf module is missing ({error}); build it with  bash scripts/setup_runpod.sh native')

    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit('CUDA is not available (torch.cuda.is_available() is False)')

    frontend_values = dict(config.get('frontend', {}))
    if args.klt:
        frontend_values['klt_fallback'] = True
    apply_overrides(frontend_values, args.frontend_set, {f.name for f in fields(FrontendConfig)}, 'frontend-set')
    unknown = set(frontend_values) - {f.name for f in fields(FrontendConfig)}
    if unknown:
        raise SystemExit(f'Unknown front-end options in {args.config}: {sorted(unknown)}')
    frontend_cfg = FrontendConfig(**frontend_values)

    # --- data ----------------------------------------------------------------
    dataset = EurocDataset(str(sequence))
    if not dataset.stereo:
        raise SystemExit(f'{dataset.root} has no cam1: the MSCKF here is a stereo filter')
    imu_t_ns, gyro, accel = dataset.imu_t_ns, dataset.gyro, dataset.accel
    imu_correction = 'none'
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        gyro, accel = gyro @ M.T - bg, accel - ba
        imu_correction = str(args.imu_intrinsics.resolve())
    # A stereo pair after the last IMU sample cannot be reached by the filter.
    usable = np.nonzero(dataset.image_t_ns <= imu_t_ns[-1])[0]
    dropped_after_imu = len(dataset) - len(usable)
    if args.max_frames > 0:
        usable = usable[:args.max_frames]
    if len(usable) < 2:
        raise SystemExit('Fewer than two stereo pairs inside the IMU recording')

    # --- calibration ---------------------------------------------------------
    out.mkdir(parents=True)
    calib_source = find_calibration(sequence, args.calib.resolve() if args.calib else None)
    if is_basalt_calibration(str(calib_source)):
        (out/'calib.json').write_text(Path(calib_source).read_text())
    else:
        convert_calibration(str(calib_source), str(out/'calib.json'), imu_noise=args.calib_imu_noise)
    calibration = json.loads((out/'calib.json').read_text())
    rig = StereoRig.from_basalt_calibration(calibration)
    T_i_c0, T_i_c1 = imu_from_camera(calibration, 0), imu_from_camera(calibration, 1)

    options = filter_options(config, calibration)
    vio = pymsckf.Msckf(T_i_c0, T_i_c1, options)

    torch.manual_seed(0)
    frontend = DiskLightGlueFrontend(rig, frontend_cfg, args.device)
    focal = rig.cam0.focal
    print(f'sequence: {dataset.root} ({len(usable)} of {len(dataset)} stereo pairs, '
          f'{len(imu_t_ns)} IMU samples)')
    print(f'calibration: {calib_source}')
    print(f'cameras: {rig.cam0.width}x{rig.cam0.height} f={rig.cam0.focal:.1f} px, '
          f'{rig.cam1.width}x{rig.cam1.height} f={rig.cam1.focal:.1f} px, baseline {rig.baseline:.3f} m, '
          f'optical axes {rig.optical_axis_angle_deg():.1f} deg apart')
    print(f"filter: IMU noise '{config.get('imu_noise', 'msckf')}' (gyro {options['noise_gyro']:g}, "
          f"acc {options['noise_acc']:g}, gyro bias {options['noise_gyro_bias']:g}, "
          f"acc bias {options['noise_acc_bias']:g}), feature noise {options['noise_feature']:g} "
          f"(= {options['noise_feature'] * focal:.1f} px), features: {config.get('features', 'all')}")
    print(f'front end: DISK + LightGlue + MAGSAC++ on {frontend.device}'
          + (' + optical-flow continuation' if frontend_cfg.klt_fallback else ''), flush=True)

    # --- run -----------------------------------------------------------------
    t0_ns = int(dataset.image_t_ns[usable[0]])  # times given to the filter are relative to this
    imu_t = (imu_t_ns - t0_ns) * 1e-9
    stereo_only = config.get('features', 'all') == 'stereo'
    gyro_rate_thresh = float(config.get('gyro_rate_thresh', 3.0))
    stages = list(frontend.timings)
    previous = dict(frontend.timings)
    sums = dict(detected=0, lightglue_matches=0, tracked=0, new=0, tracks=0, stereo=0, fed=0, fed_stereo=0)
    ages, poses, sudden_frames, skipped, next_imu = [], 0, 0, 0, 0
    failure = None
    started = time.perf_counter()
    filter_s = 0.0
    with (out/'trajectory.txt').open('w', buffering=1) as trajectory, \
            (out/'states.csv').open('w', buffering=1) as states, \
            (out/'frame_stats.csv').open('w', buffering=1) as stats:
        trajectory.write('# timestamp [ns] tx ty tz qx qy qz qw (world_from_imu)\n')
        states.write('t_ns,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,pos_std_x,pos_std_y,pos_std_z,'
                     'ori_std_x,ori_std_y,ori_std_z\n')
        stats.write('frame,t_ns,processed,detected,detected1,matched,tracked,klt,new,tracks,stereo,fed,'
                    'track_age,sudden_motion,peak_gyro_rate,cam_states,map_features,'
                    + ','.join(f'{k}_ms' for k in stages) + ',filter_ms,total_ms\n')
        progress = tqdm(dataset.iter_images(usable.tolist(), args.io_workers), total=len(usable), unit='frame')
        for n, (index, images) in enumerate(progress):
            t_frame = time.perf_counter()
            t_ns = int(dataset.image_t_ns[index])
            end = int(np.searchsorted(imu_t_ns, t_ns, side='right'))
            peak = float(np.linalg.norm(gyro[next_imu:end], axis=1).max()) if end > next_imu and n > 0 else 0.0
            if end > next_imu:
                vio.feed_imu(imu_t[next_imu:end], gyro[next_imu:end], accel[next_imu:end])
                next_imu = end
            is_sudden = peak > gyro_rate_thresh

            tracks = frontend.process(to_gray_u8(images[0]), to_gray_u8(images[1]), sudden_motion=is_sudden)
            keep = tracks.has_stereo if stereo_only else np.ones(len(tracks.ids), dtype=bool)
            # normalized coordinates; NaN (no cam1 match) stays NaN
            observations = np.concatenate([rig.cam0.normalize(tracks.points[keep]),
                                           rig.cam1.normalize(tracks.points1[keep])], axis=1)
            t1 = time.perf_counter()
            processed = vio.feed_features((t_ns - t0_ns) * 1e-9, tracks.ids[keep], observations)
            filter_s += time.perf_counter() - t1
            filter_ms = 1000.0 * (time.perf_counter() - t1)

            state = vio.state()
            if processed:
                R, p = np.asarray(state['R_world_imu']), np.asarray(state['position'])
                if not (np.isfinite(R).all() and np.isfinite(p).all()):
                    failure = f'the filter state is not finite at frame {n} (t = {t_ns} ns)'
                    break
                q = Rotation.from_matrix(R).as_quat()  # x y z w
                trajectory.write(f'{t_ns} ' + ' '.join(f'{v:.9f}' for v in (*p, *q)) + '\n')
                states.write(f'{t_ns},' + ','.join(
                    f'{v:.9g}' for key in ('velocity', 'gyro_bias', 'acc_bias', 'position_std', 'orientation_std')
                    for v in np.asarray(state[key])) + '\n')
                poses += 1
            else:
                skipped += 1

            sudden_frames += is_sudden
            for key, value in (('detected', tracks.num_detected), ('lightglue_matches', tracks.num_matched),
                               ('tracked', tracks.num_tracked), ('new', tracks.num_new),
                               ('tracks', len(tracks.ids)), ('stereo', tracks.num_stereo),
                               ('fed', int(keep.sum())), ('fed_stereo', int(tracks.has_stereo[keep].sum()))):
                sums[key] += value
            if np.isfinite(tracks.track_age):
                ages.append(tracks.track_age)
            ms = {k: 1000.0 * (frontend.timings[k] - previous[k]) for k in stages}
            previous = dict(frontend.timings)
            age = f'{tracks.track_age:.1f}' if np.isfinite(tracks.track_age) else ''
            stats.write(f'{n},{t_ns},{int(processed)},{tracks.num_detected},{tracks.num_detected1},'
                        f'{tracks.num_matched},{tracks.num_tracked},{tracks.num_klt},{tracks.num_new},'
                        f'{len(tracks.ids)},{tracks.num_stereo},{int(keep.sum())},{age},{int(is_sudden)},{peak:.3f},'
                        f"{state['num_cam_states']},{state['num_features']},"
                        + ','.join(f'{ms[k]:.1f}' for k in stages)
                        + f',{filter_ms:.1f},{1000.0 * (time.perf_counter() - t_frame):.1f}\n')
            progress.set_postfix(tracks=len(tracks.ids), stereo=tracks.num_stereo, poses=poses)
    elapsed = time.perf_counter() - started

    frames = n + 1
    counters = {k: int(v) for k, v in vio.counters().items()}
    state = vio.state()
    # How far the filter moved the camera-IMU extrinsics it estimates online.
    R_c0_i = np.asarray(state['R_cam0_imu'])
    extrinsic_rotation_deg = float(np.degrees(Rotation.from_matrix(R_c0_i @ T_i_c0[:3, :3]).magnitude()))
    extrinsic_translation_m = float(np.linalg.norm(np.asarray(state['p_imu_cam0']) - T_i_c0[:3, 3]))
    info = dict(
        sequence=sequence.name, dataset=str(dataset.root), calibration=str(calib_source),
        estimator='msckf_vio', frontend='disk_lightglue', features=config.get('features', 'all'),
        status='failed' if failure else 'ok', failure=failure,
        images=int(len(usable)), frames_run=frames, estimates=poses, frames_before_initialization=skipped,
        stereo_pairs_after_imu_dropped=int(dropped_after_imu), imu_correction=imu_correction,
        config=config, msckf_options=options, frontend_config=asdict(frontend_cfg),
        device=str(frontend.device),
        versions=dict(torch=torch.__version__, kornia=kornia.__version__, opencv=cv2.__version__,
                      numpy=np.__version__),
        counters=counters,
        mean_per_frame={k: v / frames for k, v in sums.items()},
        median_track_age_frames=float(np.median(ages)) if ages else None,
        sudden_motion_frames=int(sudden_frames),
        magsac_frames=frontend.magsac_frames, magsac_skipped_frames=frontend.magsac_skipped,
        extrinsic_rotation_change_deg=extrinsic_rotation_deg,
        extrinsic_translation_change_m=extrinsic_translation_m,
        final_gyro_bias=[float(v) for v in np.asarray(state['gyro_bias'])],
        final_acc_bias=[float(v) for v in np.asarray(state['acc_bias'])],
        gravity_norm=float(np.linalg.norm(np.asarray(state['gravity']))),
        wall_s=elapsed, frames_per_s=frames / max(elapsed, 1e-9), filter_wall_s=filter_s,
        mean_stage_ms={k: 1000.0 * v / frames for k, v in frontend.timings.items()})
    (out/'run_info.json').write_text(json.dumps(info, indent=2) + '\n')

    m = info['mean_per_frame']
    print(f"{frames} stereo pairs in {elapsed:.1f} s ({info['frames_per_s']:.1f} fps, filter "
          f"{1000.0 * filter_s / frames:.1f} ms per pair); per pair: {m['detected']:.0f} detections, "
          f"{m['lightglue_matches']:.0f} LightGlue matches, {m['tracked']:.0f} tracks continued after MAGSAC++, "
          f"{m['new']:.0f} new, {m['tracks']:.0f} tracks, {m['stereo']:.0f} with a cam1 match; "
          f"median track age {info['median_track_age_frames']} frames")
    print(f"filter: {poses} poses ({skipped} pairs before initialization), feature tracks used "
          f"{counters['features_used']}, rejected by gating {counters['features_gated']}, "
          f"dropped (short or not triangulated) {counters['features_invalid']}; large updates {counters['large_updates']}, "
          f"online resets {counters['online_resets']}; extrinsics moved by {extrinsic_rotation_deg:.2f} deg, "
          f"{100.0 * extrinsic_translation_m:.1f} cm")
    print(f'Wrote {out}')
    if failure:
        raise SystemExit('FAILED: ' + failure)


if __name__ == '__main__':
    main()
