# SPDX-License-Identifier: GPL-3.0-only
"""Resident FAB image/camera worker and reproducible still-image benchmark."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from studio.core.gpu_lease import acquire_gpu_lease
from studio_paths import path

PREFIX = '@@FAB '


def send(event, **fields):
    print(PREFIX + json.dumps(dict(type=event, **fields), ensure_ascii=False), flush=True)


def read_rgb(filename=None, jpeg=None, raw_rgb=None, shape=None):
    if raw_rgb is not None:
        if not isinstance(shape, (list, tuple)) or len(shape) != 3:
            raise ValueError('无效的原始 RGB 图像尺寸')
        h, w, c = (int(v) for v in shape)
        if h <= 0 or w <= 0 or c != 3:
            raise ValueError('无效的原始 RGB 图像尺寸')
        raw = np.fromfile(raw_rgb, dtype=np.uint8)
        if raw.size != h * w * 3:
            raise ValueError('原始 RGB 图像字节数不匹配')
        return raw.reshape(h, w, 3)
    if jpeg is not None:
        raw = np.frombuffer(base64.b64decode(jpeg, validate=True), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    else:
        image = cv2.imread(str(filename))
    if image is None:
        raise ValueError('无法解码输入图片')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def make_predictor(args):
    from fab.predictor import FABPredictor

    class LimitedPredictor(FABPredictor):
        def _detect(self, image):
            boxes, uploaded = super()._detect(image)
            return boxes[:args.max_people], uploaded  # Detector NMS returns highest confidence first.

        @torch.inference_mode()
        def predict(self, image, matrix=None, boxes=None):
            if args.max_people == 1 or self.body_graph is None or self.backend != 'torch':
                return super().predict(image, matrix, boxes)
            if boxes is None:
                boxes, _ = self._detect(image)
            # Keep one CUDA graph resident on smaller GPUs, even as the number of detected people changes.
            run = super().predict
            return [person for box in boxes for person in run(image, matrix, [box])]

    model = LimitedPredictor(
        args.model, fast=args.backend != 'eager', det_conf=args.conf, det_size=args.det_size,
        body_engine='auto' if args.backend == 'auto' else '',
        smpl_fitter='auto' if args.fit else '', parts=args.maps, mask=args.maps, full_maps=False,
    )
    if model.detector is None:
        raise RuntimeError('未找到 FAB 自带人体检测器权重')
    detector_path = getattr(model.detector, 'ckpt_path', None) or getattr(model.detector, 'model', '')
    detector = 'TensorRT' if str(detector_path).endswith('.engine') else 'PyTorch'
    body = str(model.backend) if str(model.backend).endswith('.engine') else (
        'PyTorch Compile + CUDA Graph' if model.body_graph is not None else 'PyTorch Eager')
    model.studio_mesh_faces = {
        'mesh_mhr': model.model.body.head_pose.faces.detach().cpu().numpy().astype(np.uint32),
    }
    if model.body is not None:
        model.studio_mesh_faces['mesh_smpl_fit'] = model.body.faces.detach().cpu().numpy().astype(np.uint32)
    if detector == 'TensorRT':
        # TensorRT loads its detector lazily, outside PyTorch's allocator.
        torch.cuda.empty_cache()
    return model, body, detector


def predict(model, image, matrix=None, boxes=None):
    from fab.predictor import default_K

    matrix = np.asarray(matrix, np.float32).reshape(3, 3) if matrix is not None else default_K(*image.shape[:2])
    if not np.isfinite(matrix).all() or np.any(matrix.diagonal() <= 0):
        raise ValueError('无效的相机内参')
    torch.cuda.synchronize()
    started = time.perf_counter()
    people = model.predict(image, matrix, boxes)
    torch.cuda.synchronize()
    return people, matrix, (time.perf_counter() - started) * 1000


def save_result(folder, people, matrix, model, *, compact):
    folder.mkdir(parents=True, exist_ok=True)

    for index, person in enumerate(people):
        mesh = 'mesh_smpl_fit' if 'mesh_smpl_fit' in person else 'mesh_mhr'
        vertices, faces = person[mesh], model.studio_mesh_faces[mesh]
        if not np.isfinite(vertices).all() or not len(faces) or faces.max() >= len(vertices):
            raise ValueError('FAB 返回的网格或拓扑无效')
        needed = ('box', 'keypoints2d', 'keypoints3d')
        arrays = {k: np.asarray(v) for k, v in person.items() if v is not None and (not compact or k in needed)}
        arrays.update(vertices=vertices, faces=faces, matrix=matrix)
        np.savez(folder/f'person_{index:02}.npz', **arrays)


def save_stream_result(folder, people, model):
    folder.mkdir(parents=True, exist_ok=True)
    saved_faces = getattr(model, '_studio_saved_faces', None)
    if saved_faces is None:
        saved_faces = set()
        model._studio_saved_faces = saved_faces
    faces_paths = []
    boxes = []
    for index, person in enumerate(people):
        mesh = 'mesh_smpl_fit' if 'mesh_smpl_fit' in person else 'mesh_mhr'
        vertices = np.ascontiguousarray(person[mesh], dtype=np.float32)
        faces = model.studio_mesh_faces[mesh]
        if not np.isfinite(vertices).all() or not len(faces) or faces.max() >= len(vertices):
            raise ValueError('FAB 返回的网格或拓扑无效')
        faces_path = folder / f'faces_{mesh}.npy'
        key = (str(folder), mesh)
        if key not in saved_faces or not faces_path.is_file():
            np.save(faces_path, faces)
            saved_faces.add(key)
        np.save(folder / f'person_{index:02}_v.npy', vertices)
        faces_paths.append(str(faces_path))
        boxes.append(np.asarray(person['box'], dtype=np.float32).tolist())
    return dict(stream_format='npy_v1', faces_paths=faces_paths, boxes=boxes)


def benchmark(model, body, detector, args):
    folder = Path(args.benchmark)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})
    if not files:
        raise ValueError(f'没有评测图片：{folder}')
    rows, samples = [], []
    reference = Path(args.reference) if args.reference else None
    coco = None
    if args.coco:
        subset = json.loads(args.coco.read_text())
        images = {item['id']: item['file_name'] for item in subset['images']}
        coco = {images[item['image_id']]: item for item in subset['annotations']}
        if set(coco) != {file.name for file in files}:
            raise ValueError('COCO 子集需要为每张评测图片提供一个人体标注')
    for file in files:
        image = read_rgb(file)
        fixed_boxes = None
        k = None
        if reference:
            with np.load(reference/file.stem/'person_00.npz', allow_pickle=False) as data:
                # The reference's source-image box is supplied for a matched-person accuracy check.
                fixed_boxes = data['bbox'].reshape(1, 4)
                target = data['pred_keypoints_3d']
                target_cam = data['pred_cam_t']
            report = json.loads((reference/file.stem/'inference.json').read_text())
            k = report['camera_intrinsics_used']['matrix']
        outputs, matrix, _ = predict(model, image, k)
        timings = [predict(model, image, k)[2] for _ in range(args.runs)] if outputs else []
        row = dict(image=file.name, people=len(outputs), ms=timings)
        samples.extend(timings)
        if reference:
            matched, matrix, _ = predict(model, image, k, fixed_boxes)
            camera_kp = matched[0]['keypoints3d']
            kp = camera_kp - matched[0]['cam_t']
            # Center on the two hips of the shared MHR70 layout.
            hips = [9, 10]
            delta = kp - kp[hips].mean(0) - target + target[hips].mean(0)
            row['std_hip_aligned_kp70_mm'] = float(np.linalg.norm(delta, axis=1).mean()*1000)
            row['std_camera_kp70_mm'] = float(np.linalg.norm(camera_kp - target - target_cam, axis=1).mean()*1000)
            save_result(Path(args.output)/file.stem/'fixed-box', matched, matrix, model, compact=False)
        if coco is not None:
            from bench.eval_coco2d import MHR_TO_COCO

            annotation = coco[file.name]
            x, y, w, h = annotation['bbox']
            matched, matrix, _ = predict(model, image, k, [[x, y, x+w, y+h]])
            target = np.asarray(annotation['keypoints']).reshape(17, 3)
            visible = target[:, 2] == 2
            row['coco_visible_keypoints'] = int(visible.sum())
            for key, prefix in (('keypoints2d', 'dense'), ('keypoints2d_projected', 'projected')):
                predicted = matched[0][key][MHR_TO_COCO]
                error = np.linalg.norm(predicted[visible] - target[visible, :2], axis=1)
                # PCK@.05 is normalized by the longest side of the labelled box.
                row[f'coco_{prefix}_px'] = float(error.mean())
                row[f'coco_{prefix}_pck05'] = float(np.mean(error <= .05*max(w, h)))
            save_result(Path(args.output)/file.stem/'gt-box', matched, matrix, model, compact=False)
        save_result(Path(args.output)/file.stem, outputs, matrix, model, compact=False)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'ms'}), flush=True)
    report = dict(model=args.model, body_backend=body, detector_backend=detector,
                  fit=args.fit, warmup=args.warmup, samples=len(samples), images=rows,
                  cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    if samples:
        report.update(p50_ms=float(np.median(samples)), p95_ms=float(np.quantile(samples, .95)),
                      mean_ms=float(np.mean(samples)), fps_at_p50=float(1000/np.median(samples)))
    if coco is not None:
        weights = [row['coco_visible_keypoints'] for row in rows]
        report['coco_visible_keypoints'] = sum(weights)
        for key in ('dense_px', 'dense_pck05', 'projected_px', 'projected_pck05'):
            report[f'coco_{key}'] = float(np.average([row[f'coco_{key}'] for row in rows], weights=weights))
    (Path(args.output)/'benchmark.json').write_text(json.dumps(report, indent=2)+'\n')
    send('benchmark', **report)


def serve(model, body, detector, args):
    for line in sys.stdin:
        job = None
        try:
            recv_mono = time.monotonic()
            t_read0 = time.perf_counter()
            request = json.loads(line)
            job = request['job']
            folder = Path(request['output'])
            image = read_rgb(request.get('image'), request.get('jpeg'),
                             request.get('raw_rgb'), request.get('shape'))
            read_ms = (time.perf_counter() - t_read0) * 1000
            people, matrix, elapsed = predict(model, image, request.get('matrix'), request.get('boxes'))
            compact = request.get('raw_rgb') is not None or request.get('jpeg') is not None
            report = dict(inference_ms=elapsed, read_ms=read_ms, people=len(people), model=args.model,
                          body_backend=body, detector_backend=detector,
                          mesh='SMPL 拟合' if args.fit else 'MHR', matrix=matrix.tolist(),
                          localization='manual_box' if request.get('boxes') else 'fab_detector',
                          worker_receive_monotonic=recv_mono,
                          profile=dict(execution=args.backend, det_size=args.det_size, confidence=args.conf,
                                       max_people=args.max_people, fit=args.fit, maps=args.maps, warmup=args.warmup))
            t_save0 = time.perf_counter()
            if people:
                if compact and request.get('stream_format') == 'npy_v1':
                    report.update(save_stream_result(folder, people, model))
                else:
                    save_result(folder, people, matrix, model, compact=compact)
            if not compact:
                folder.mkdir(parents=True, exist_ok=True)
                (folder/'inference.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
            report['save_ms'] = (time.perf_counter() - t_save0) * 1000
            report['worker_finish_monotonic'] = time.monotonic()
            send('result', job=job, **report)
        except Exception as exc:
            send('error', job=job, message=str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('fab-s', 'fab-l'), default='fab-s')
    parser.add_argument('--execution', dest='backend', choices=('eager', 'compiled', 'auto'), default='auto')
    parser.add_argument('--det-size', type=int, choices=(640, 960), default=640)
    parser.add_argument('--conf', type=float, default=.25)
    parser.add_argument('--max-people', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--fit', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--maps', action='store_true')
    parser.add_argument('--benchmark', type=Path)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--output', type=Path)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--reference', type=Path)
    comparison.add_argument('--coco', type=Path)
    args = parser.parse_args()
    if not (0 < args.conf <= 1 and 1 <= args.max_people <= 4 and 0 <= args.warmup <= 20 and args.runs > 0):
        parser.error('Invalid confidence, person limit, warmup or repetitions.')
    if args.benchmark and args.output is None:
        parser.error('--benchmark requires --output')
    try:
        acquire_gpu_lease('exclusive')
        torch.set_num_threads(4)
        send('stage', message='正在加载 FAB 权重和人体模型…')
        started = time.perf_counter()
        model, body, detector = make_predictor(args)
        if args.warmup:
            send('stage', message='正在预热检测、人体网络和拟合。首次编译可能需要几分钟…')
            demo = read_rgb(path('fab_repo')/'assets/demo/skater_seated.jpg')
            for _ in range(args.warmup):
                people, _, _ = predict(model, demo)
                if not people:
                    # Keep warmup useful even if the configured detector threshold rejects the example.
                    h, w = demo.shape[:2]
                    predict(model, demo, boxes=[[0, 0, w, h]])
        send('ready', body=body, detector=detector,
             startup_ms=(time.perf_counter()-started)*1000)
        if args.benchmark:
            args.output.mkdir(parents=True, exist_ok=True)
            benchmark(model, body, detector, args)
        else:
            serve(model, body, detector, args)
        # Keep the lease until process exit, including CUDA teardown.
        return 0
    except Exception as exc:
        send('fatal', message=str(exc))
        raise


if __name__ == '__main__':
    sys.exit(main())
