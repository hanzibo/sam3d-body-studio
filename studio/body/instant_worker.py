# SPDX-License-Identifier: GPL-3.0-only
"""Resident YOLO TensorRT and InstantHMR worker for the Studio tab."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from studio.body.instant_config import missing_resources, model_path
from studio.core.gpu_lease import acquire_gpu_lease
from studio_paths import path


def emit(kind, **fields):
    print('@@INSTANT ' + json.dumps(dict(type=kind, **fields), ensure_ascii=False), flush=True)


def run(fit, device):
    import cv2
    import numpy as np
    from instanthmr.inference import InstantHMR
    from studio.body.instant_yolo import YoloPersonDetector
    from studio.core.stream_protocol import read_image

    cv2.setNumThreads(4)
    model = InstantHMR(model_path(fit), device=device, max_batch=1)
    providers = model.network.get_providers(), model.body.get_providers()
    expected = 'TensorrtExecutionProvider' if device == 'tensorrt' else 'CUDAExecutionProvider'
    if providers[0][0] != expected or providers[1][0] != 'CUDAExecutionProvider':
        raise RuntimeError(f'推理后端未按预期启用：{providers}')
    detector = YoloPersonDetector(0.5, 1)
    emit('stage', message='正在预热 YOLO 与 InstantHMR…')
    model.warmup(1)
    detector.detect_bgr(np.zeros((800, 1280, 3), dtype=np.uint8))
    faces = np.asarray(model.faces, dtype=np.uint32)
    if faces.ndim != 2 or not faces.size or faces.shape[1] != 3 or int(faces.max()) >= 18439:
        raise ValueError('MHR 网格拓扑无效')
    emit('ready', fit=fit, size=model.input_size, provider=model.provider)
    for line in sys.stdin:
        command = {}
        try:
            command = json.loads(line)
            kind = command['type']
            if kind == 'stop':
                return
            if kind not in ('image', 'stream'):
                raise ValueError('不支持的推理命令')
            started = time.perf_counter()
            bgr = read_image(command)
            if bgr is None:
                raise ValueError('无法读取输入图像')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            decoded = time.perf_counter()
            boxes, scores = detector.detect_bgr(bgr)
            detected = time.perf_counter()
            timing = dict(decode_ms=(decoded-started)*1000, detector_ms=(detected-decoded)*1000)
            if not len(boxes):
                emit('empty', job=command['job'], **timing)
                continue
            height, width = rgb.shape[:2]
            boxes = boxes.clip(0, [width, height]*2)
            focal = model.focal_px(height, width, command.get('focal'))
            if not math.isfinite(focal) or focal <= 0:
                raise ValueError('相机焦距无效')
            person = model.predict(rgb, boxes, scores, focal=focal)[0]
            reconstructed = time.perf_counter()
            arrays = dict(pred_vertices=person.vertices_local, pred_cam_t=person.cam_trans,
                          pred_keypoints_3d=person.joints_3d_local, pred_keypoints_2d=person.joints_2d)
            if arrays['pred_vertices'].shape != (18439, 3) or not all(np.isfinite(a).all() for a in arrays.values()):
                raise ValueError('InstantHMR 返回无效网格或关键点')
            output = Path(command['output'])
            np.savez(output/'person_00.npz', faces=faces, **arrays)
            matrix = [[focal, 0, width/2], [0, focal, height/2], [0, 0, 1]]
            report = dict(**timing, hmr_ms=(reconstructed-detected)*1000,
                          worker_ms=(reconstructed-started)*1000, fit=fit, size=model.input_size,
                          provider=model.provider, detector='YOLO11m-Pose TensorRT', bbox=boxes[0].tolist(),
                          confidence=float(scores[0]), matrix=matrix, focal_source=command.get('focal_source'))
            if kind == 'image':
                (output/'inference.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
            emit('result', job=command['job'], report=report)
        except Exception as exc:
            emit('error', job=command.get('job'), message=str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=int, choices=(0, 1, 2), default=2)
    parser.add_argument('--device', choices=('tensorrt', 'cuda'), default='tensorrt')
    args = parser.parse_args()
    try:
        absent = missing_resources(args.fit)
        if absent:
            raise FileNotFoundError('缺少资源：'+'、'.join(map(str, absent)))
        # Retain the lease until process exit, including CUDA cleanup.
        acquire_gpu_lease('exclusive')
        work = path('instanthmr_runtime')/'work'
        work.mkdir(parents=True, exist_ok=True)
        os.chdir(work)
        emit('stage', message='正在加载模型 · 首次构建 TensorRT 可能需要几分钟')
        run(args.fit, args.device)
    except Exception as exc:
        emit('fatal', message=str(exc))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
