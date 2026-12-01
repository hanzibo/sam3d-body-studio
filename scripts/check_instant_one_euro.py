# SPDX-License-Identifier: GPL-3.0-only
"""Replay consecutive RGB frames against the resident InstantHMR worker."""
import argparse
import base64
import itertools
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', type=int, default=100)
    parser.add_argument('--count', type=int, default=30)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output/'scratch'
    target.mkdir(exist_ok=True)
    with (args.sequence/'frames.jsonl').open() as stream:
        frames = [json.loads(line) for line in itertools.islice(stream, args.start, args.start+args.count)]
    payloads = [base64.b64encode((args.sequence/f['rgb']).read_bytes()).decode() for f in frames]
    stamps = [f['host_monotonic_ns']/1e9 for f in frames]
    assert len(frames) == args.count and args.count >= 3
    key = {'pose': 'pred_global_rots', 'translation': 'pred_cam_t'}
    pose_fields = ('pred_vertices', 'pred_keypoints_3d', 'pred_joint_coords', 'pred_global_rots')
    configs = {'off': {}, 'pose': {'pose': {}}, 'translation': {'translation': {}},
               'both': {'pose': {}, 'translation': {}}}
    tuned = {'min_cutoff_hz': 1.5, 'beta': .5, 'd_cutoff_hz': 1.}
    configs['tuned'] = dict(pose=tuned, translation=tuned)
    for field, value in dict(min_cutoff_hz=6, beta=12, d_cutoff_hz=8).items():
        params = tuned | {field: value}
        configs[field] = dict(pose=params, translation=params)

    with (output/'worker.log').open('w') as log, subprocess.Popen(
        ['python3', str(root/'studio_paths.py'), '--launch', 'instanthmr', '--fit', '2', '--device', 'tensorrt'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=root
    ) as worker:
        def receive(events):
            for line in worker.stdout:
                if line.startswith('@@INSTANT '):
                    result = json.loads(line.removeprefix('@@INSTANT '))
                    if result['type'] in (*events, 'fatal'):
                        return result
            raise RuntimeError('worker exited')

        def request(frame, stamp, stream_id, config, expected='result', **extra):
            job = f'{stream_id}-{stamp}'
            fields = dict(type='stream', job=job, output=str(target), jpeg=frame,
                          stream_id=stream_id, include_mhr127=True, one_euro=config, **extra)
            if stamp is not None:
                fields['timestamp_s'] = stamp
            worker.stdin.write(json.dumps(fields)+'\n')
            worker.stdin.flush()
            result = receive(('result', 'empty', 'error'))
            assert result['type'] == expected and result['job'] == job, result
            if expected == 'result':
                with np.load(target/'person_00.npz') as archive:
                    return result['report'], dict(archive)
            return result, None

        try:
            ready = receive(('ready',))
            assert ready['size'] == 288 and ready['fit'] == 2 and ready['provider'] == 'TensorrtExecutionProvider'
            assert ready['capabilities']['one_euro'] == 'instanthmr-one-euro-v1'
            history, last_frames = {}, {}
            for name, config in configs.items():
                arrays = []
                for i, (jpeg, stamp) in enumerate(zip(payloads, stamps)):
                    report, a = request(jpeg, stamp, name, config)
                    if config:
                        info = report['one_euro']
                        assert info['timestamp_s'] == stamp and info['timestamp_source'] == 'capture'
                        if i:
                            assert info['reset_reason'] is None, info
                        for option, values in config.items():
                            assert all(info[option][p] == v for p, v in values.items())
                    arrays.append(a)
                history[name] = {field: np.stack([a[field] for a in arrays])
                                 for field in (*pose_fields, 'pred_cam_t', 'pred_keypoints_2d')}
                last_frames[name] = arrays[-1]
                np.savez(output/f'{name}.npz', **arrays[-1])
                (output/f'{name}.json').write_text(json.dumps(report, indent=2)+'\n')

            def delta(a, b, field):
                return float(np.max(np.abs(history[a][field]-history[b][field])))

            for name in configs:
                assert delta(name, 'off', 'pred_keypoints_2d') == 0
            for field in pose_fields:
                assert delta('translation', 'off', field) == 0 and delta('pose', 'both', field) == 0
                assert delta('pose', 'off', field) > 1e-6
            assert delta('pose', 'off', 'pred_cam_t') == 0
            assert delta('translation', 'both', 'pred_cam_t') == 0 and delta('translation', 'off', 'pred_cam_t') > 1e-6
            changes = {field: {name: delta(field, 'tuned', array) for name, array in key.items()}
                       for field in ('min_cutoff_hz', 'beta', 'd_cutoff_hz')}
            assert all(value > 1e-6 for change in changes.values() for value in change.values()), changes

            def check_reset(reason, stamp, stream_id='reset', config=None, reference='off', **extra):
                report, arr = request(payloads[-1], stamp, stream_id, config or configs['both'], **extra)
                assert report['one_euro']['reset_reason'] == reason, report
                for field in (*pose_fields, 'pred_cam_t'):
                    np.testing.assert_allclose(arr[field], last_frames[reference][field], atol=1e-7, rtol=0)
                return report['one_euro']['reset_reason']

            resets = [check_reset('stream_changed', 0), check_reset('non_increasing_timestamp', 0),
                      check_reset('gap', 1), check_reset('requested', 1.03, reset_one_euro=True),
                      check_reset('configuration_changed', 1.06, config=configs['pose']),
                      check_reset('clock_changed', None, config=configs['pose'])]
            blank = cv2.imencode('.jpg', np.zeros((720, 1280, 3), np.uint8))[1]
            request(base64.b64encode(blank).decode(), 1.1, 'reset', configs['both'], expected='empty')
            resets.append(check_reset('empty', 1.2))
            request(payloads[-1], 1.21, 'reset', {'pose': {'beta': -1}}, expected='error')
            resets.append(check_reset('error', 1.22))
            request(payloads[-1], 1.23, 'reset', {}, expected='result')
            resets.append(check_reset('disabled', 1.24))
        finally:
            if worker.poll() is None:
                worker.stdin.write('{"type":"stop"}\n')
                worker.stdin.flush()
                worker.wait(timeout=30)

    with np.load(root/'third_party/InstantHMR/training/assets/mhr_landmarks70.npz') as lm:
        a = history['both']
        rebuilt = lm['W_joint'] @ a['pred_joint_coords'] + lm['W_vert'] @ a['pred_vertices'][:, lm['vert_idx']]
        kp_error = float(np.abs(rebuilt-a['pred_keypoints_3d']).max())
    assert kp_error < .002
    summary = dict(ready=ready, frame_indices=[f['frame'] for f in frames], capture_time_span_s=stamps[-1]-stamps[0],
                   reset_reasons=resets, independent_parameter_max_deltas=changes,
                   max_pose_rotation_delta=delta('pose', 'off', 'pred_global_rots'),
                   max_translation_delta_m=delta('translation', 'off', 'pred_cam_t'),
                   filtered_landmark_rebuild_max_error_m=kp_error)
    (output/'validation.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
