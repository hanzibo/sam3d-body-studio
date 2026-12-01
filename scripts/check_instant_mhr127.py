# SPDX-License-Identifier: GPL-3.0-only
"""Verify the resident InstantHMR protocol and the native MHR127 FK."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from studio.body.instant_config import model_path
from studio.body.instant_mhr127 import BODY_SHA256, FORMAT, MHR127
from studio_paths import ROOT


def validate_arrays(arrays):
    coords = arrays['pred_joint_coords']
    rotations = arrays['pred_global_rots']
    assert coords.shape == (127, 3) and rotations.shape == (127, 3, 3)
    assert coords.dtype == rotations.dtype == np.float32
    assert np.isfinite(coords).all() and np.isfinite(rotations).all()
    orthogonality = float(np.abs(rotations.transpose(0, 2, 1) @ rotations - np.eye(3)).max())
    determinant = float(np.abs(np.linalg.det(rotations) - 1).max())
    assert max(orthogonality, determinant) < 1e-5
    return orthogonality, determinant


def worker_check(output, images, repetitions, landmarks):
    def receive(worker, events):
        for line in worker.stdout:
            if line.startswith('@@INSTANT '):
                message = json.loads(line.removeprefix('@@INSTANT '))
                if message['type'] in (*events, 'fatal'):
                    return message
        raise RuntimeError('InstantHMR worker exited')

    old_keys = {'faces', 'pred_vertices', 'pred_keypoints_2d', 'pred_keypoints_3d', 'pred_cam_t'}
    timings = {False: [], True: []}
    max_ortho = max_det = max_landmark_error = max_legacy_delta = 0.0
    with (output/'worker.log').open('w') as log, subprocess.Popen(
        ['python3', str(ROOT/'studio_paths.py'), '--launch', 'instanthmr', '--fit', '2', '--device', 'tensorrt'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT
    ) as worker:
        def request(kind, job, target, expected='result', **fields):
            target.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            worker.stdin.write(json.dumps(dict(type=kind, job=job, output=str(target), **fields))+'\n')
            worker.stdin.flush()
            reply = receive(worker, ('result', 'empty', 'error'))
            assert reply['type'] == expected and reply['job'] == job, reply
            return reply.get('report', {}), (time.perf_counter()-started)*1000

        try:
            ready = receive(worker, ('ready',))
            assert ready['capabilities']['include_mhr127'] is True and ready['size'] == 288
            assert ready['provider'] == 'TensorrtExecutionProvider'
            legacy = output/'image-legacy'
            request('image', 'legacy', legacy, image=str(images[0]))
            image_example = output/'image-mhr127'
            cold, _ = request('image', 'example', image_example, image=str(images[0]), include_mhr127=True)
            assert json.loads((image_example/'inference.json').read_text()) == cold
            assert cold['mhr127_format'] == FORMAT and cold['pose_filter'] == 'none'
            with np.load(legacy/'person_00.npz') as before, np.load(image_example/'person_00.npz') as after:
                assert set(before.files) == old_keys
                assert set(after.files) == old_keys | {'pred_joint_coords', 'pred_global_rots'}
                assert before['pred_keypoints_2d'].shape == (70, 2)
                assert before['pred_keypoints_3d'].shape == (70, 3)
                assert before['pred_cam_t'].shape == (3,)
                for key in old_keys:
                    np.testing.assert_allclose(before[key], after[key], atol=1e-4, rtol=1e-5)
                    max_legacy_delta = max(max_legacy_delta, float(np.abs(before[key]-after[key]).max()))

            black = cv2.imencode('.jpg', np.zeros((800, 1280, 3), dtype=np.uint8))[1]
            no_person = output/'empty'
            request('stream', 'empty', no_person, expected='empty', include_mhr127=True,
                    jpeg=base64.b64encode(black).decode())
            assert not (no_person/'person_00.npz').exists()
            # A per-job write failure must not terminate the worker.
            wrong_path = output/'write-failure'
            (wrong_path).mkdir(exist_ok=True)
            (wrong_path/'person_00.npz').mkdir(exist_ok=True)
            request('image', 'failed-write', wrong_path, expected='error', image=str(images[0]), include_mhr127=True)
            request('image', 'bad-option', output/'bad-option', expected='error',
                    image=str(images[0]), include_mhr127='true')
            payloads = [base64.b64encode(p.read_bytes()).decode() for p in images]
            for index in range(repetitions + 5):
                jpeg = payloads[index % len(payloads)]
                for enabled in ((False, True) if index % 2 == 0 else (True, False)):
                    target = output/('stream-mhr127' if enabled else 'stream-legacy')
                    report, wall = request('stream', f'stream-{index}-{enabled}', target, jpeg=jpeg,
                                           include_mhr127=enabled)
                    report['round_trip_ms'] = wall
                    if index >= 5:
                        timings[enabled].append(report)
                    with np.load(target/'person_00.npz') as arrays:
                        if enabled:
                            assert report['mhr127_format'] == FORMAT
                            orthogonality, determinant = validate_arrays(arrays)
                            max_ortho, max_det = max(max_ortho, orthogonality), max(max_det, determinant)
                            rebuilt = landmarks['W_joint'] @ arrays['pred_joint_coords'] + (
                                landmarks['W_vert'] @ arrays['pred_vertices'][landmarks['vert_idx']]
                            )
                            error = float(np.abs(rebuilt-arrays['pred_keypoints_3d']).max())
                            max_landmark_error = max(max_landmark_error, error)
                            assert error < .002, error
                        else:
                            assert set(arrays.files) == old_keys and 'mhr127_format' not in report
        finally:
            if worker.poll() is None:
                worker.stdin.write('{"type":"stop"}\n')
                worker.stdin.flush()
                worker.wait(timeout=30)
    return dict(ready=ready, first_mhr127_ms=cold['mhr127_ms'], max_orthogonality_error=max_ortho,
                max_det_error=max_det, max_landmark_error_m=max_landmark_error, max_legacy_delta=max_legacy_delta,
                samples={str(enabled): records for enabled, records in timings.items()})


def native_check(output, rig_path, joints_csv):
    import torch
    from scipy.spatial.transform import Rotation
    from training.mhr_body import MHRBody

    torch.set_num_threads(2)
    rig = torch.jit.load(str(rig_path), map_location='cpu')
    names = list(rig.get_joint_names())
    parents = rig.character_torch.skeleton.joint_parents.tolist()
    params = list(rig.get_parameter_names())
    del rig
    assert len(names) == len(set(names)) == len(parents) == 127
    native = MHRBody.from_rig(rig_path)
    fk = MHR127(model_path(2).with_name('mhr-body.onnx'))
    rest = np.zeros(204, dtype=np.float32)
    flex = rest.copy()
    for side in ('l', 'r'):
        flex[params.index(f'{side}_elbow_bend')] = 0.6
    fixtures = {'neutral': rest, 'flexion': flex}
    for side in ('l', 'r'):
        twist = flex.copy()
        twist[params.index(f'{side}_lowarm_twist')] = 0.7
        fixtures[f'{side}-twist'] = twist
    rng = np.random.default_rng(127)
    cases = dict(fixtures, **{f'random-{i}': rng.normal(0, .1, 204).astype(np.float32) for i in range(12)})
    axes = np.array([1, -1, -1], dtype=np.float32)
    max_xyz = max_rot = 0.0
    poses = {}
    for label, values in cases.items():
        with torch.inference_mode():
            state = native.skeleton(torch.from_numpy(values[None])).numpy()[0]
        actual = fk(values)
        expected_coords = state[:, :3] * (axes * .01)
        expected_rots = axes[None, :, None] * Rotation.from_quat(state[:, 3:7]).as_matrix()
        max_xyz = max(max_xyz, float(np.abs(actual['pred_joint_coords']-expected_coords).max()))
        max_rot = max(max_rot, float(np.abs(actual['pred_global_rots']-expected_rots).max()))
        validate_arrays(actual)
        if label in fixtures:
            np.savez(output/f'fk-{label}.npz', mhr_params=values, **actual)
            poses[label] = actual
    assert max_xyz < 1e-5 and max_rot < 1e-5

    arms = {}
    for side in ('l', 'r'):
        elbow, wrist = (names.index(f'{side}_{part}') for part in ('lowarm', 'wrist'))
        assert names[parents[wrist]] == f'{side}_wrist_twist'
        rest_coords = poses['neutral']['pred_joint_coords']
        assert np.sign(rest_coords[wrist, 0] - rest_coords[elbow, 0]) == (1 if side == 'l' else -1)
        base = poses['flexion']
        twisted = poses[f'{side}-twist']
        opposite = names.index(('r' if side == 'l' else 'l')+'_wrist')
        np.testing.assert_allclose(base['pred_global_rots'][opposite], twisted['pred_global_rots'][opposite], atol=1e-6)
        movement = float(np.linalg.norm(base['pred_joint_coords'][wrist] - rest_coords[wrist]))
        before, after = (p['pred_global_rots'][wrist] for p in (base, twisted))
        rotation_vector = Rotation.from_matrix(after @ before.T).as_rotvec()
        angle = np.linalg.norm(rotation_vector)
        segment = base['pred_joint_coords'][wrist] - base['pred_joint_coords'][elbow]
        axis_dot = abs(float(rotation_vector @ segment / (angle * np.linalg.norm(segment))))
        tip_shift = float(np.linalg.norm(base['pred_joint_coords'][wrist]-twisted['pred_joint_coords'][wrist]))
        assert movement > .05 and .65 < angle < .75 and axis_dot > .95 and tip_shift < .02
        arms[side] = dict(elbow=elbow, wrist=wrist, flexion_wrist_delta_m=movement,
                          twist_deg=float(np.rad2deg(angle)), twist_axis_abs_dot=axis_dot,
                          twist_wrist_delta_m=tip_shift, flexion_wrist_axes=before.tolist(),
                          twist_wrist_axes=after.tolist(), forearm_vector_m=segment.tolist())

    with joints_csv.open('w', newline='') as f:
        rows = csv.writer(f, lineterminator='\n')
        rows.writerow(('index', 'name', 'parent_index'))
        rows.writerows((i, n, parents[i]) for i, n in enumerate(names))
    with rig_path.open('rb') as f:
        rig_sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(body_sha256=BODY_SHA256, rig_sha256=rig_sha256, cases=len(cases),
                max_xyz_error_m=max_xyz, max_rotation_element_error=max_rot, arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rig', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repetitions', type=int, default=50)
    parser.add_argument('images', nargs='+', type=Path, help='JPEG files containing a person')
    args = parser.parse_args()
    from training.mhr_body import LANDMARKS
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    images = [p.resolve() for p in args.images]
    with np.load(LANDMARKS) as landmarks:
        worker = worker_check(output, images, args.repetitions, landmarks)
    native = native_check(output, args.rig, output/'mhr127-joints.csv')
    report = dict(images=list(map(str, images)), worker=worker, native=native)
    (output/'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
