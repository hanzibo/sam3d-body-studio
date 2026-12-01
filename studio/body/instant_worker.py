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
from studio.body.instant_mhr127 import FORMAT, MHR127
from studio.body.instant_stream_filter import StreamFilters, StreamRequest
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
    emit('ready', fit=fit, size=model.input_size, provider=model.provider,
         capabilities={'include_mhr127': True, 'one_euro': 'instanthmr-one-euro-v1'})
    skeleton = None
    filters = StreamFilters()
    for line in sys.stdin:
        command = {}
        kind = None
        try:
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError('请求必须为 JSON 对象')
            command = parsed
            kind = command['type']
            if kind == 'stop':
                return
            if kind not in ('image', 'stream'):
                raise ValueError('不支持的推理命令')
            include_mhr127 = command.get('include_mhr127', False)
            if not isinstance(include_mhr127, bool):
                raise ValueError('include_mhr127 必须是 JSON 布尔值')
            started = time.perf_counter()
            temporal = StreamRequest.parse(command, started)
            if kind == 'stream' and temporal is None:
                filters.reset('disabled')
            bgr = read_image(command)
            if bgr is None:
                raise ValueError('无法读取输入图像')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            decoded = time.perf_counter()
            boxes, scores = detector.detect_bgr(bgr)
            detected = time.perf_counter()
            timing = dict(decode_ms=(decoded-started)*1000, detector_ms=(detected-decoded)*1000)
            if not len(boxes):
                if kind == 'stream':
                    filters.reset('empty')
                emit('empty', job=command['job'], **timing)
                continue
            height, width = rgb.shape[:2]
            boxes = boxes.clip(0, [width, height]*2)
            focal = model.focal_px(height, width, command.get('focal'))
            if not math.isfinite(focal) or focal <= 0:
                raise ValueError('相机焦距无效')
            filter_report = {}
            if temporal is not None:
                actual = filters.prepare(temporal, boxes[0], (width, height, focal))
                filter_report = dict(one_euro=actual, pose_filter='one-euro' if temporal.pose else 'none',
                                     translation_filter='one-euro' if temporal.translation else 'none',
                                     keypoints_2d_source='model')
            model.pose_filter = filters.filter_pose if temporal and temporal.pose else None
            try:
                person = model.predict(rgb, boxes, scores, focal=focal,
                                       timestamp=temporal.timestamp_s if temporal else None)[0]
            finally:
                model.pose_filter = None
            reconstructed = time.perf_counter()
            translation = person.cam_trans
            if temporal and temporal.translation:
                translation = filters.translation(translation, temporal.timestamp_s)
            arrays = dict(pred_vertices=person.vertices_local, pred_cam_t=translation,
                          pred_keypoints_3d=person.joints_3d_local, pred_keypoints_2d=person.joints_2d)
            if arrays['pred_vertices'].shape != (18439, 3) or not all(np.isfinite(a).all() for a in arrays.values()):
                raise ValueError('InstantHMR 返回无效网格或关键点')
            if include_mhr127:
                skeleton_started = time.perf_counter()
                if skeleton is None:
                    skeleton = MHR127(model_path(fit).with_name('mhr-body.onnx'))
                arrays.update(skeleton(person.mhr_params))
                filter_report.update(mhr127_format=FORMAT,
                                     mhr127_ms=(time.perf_counter()-skeleton_started)*1000)
                filter_report.setdefault('pose_filter', 'none')
            output = Path(command['output'])
            write_started = time.perf_counter()
            np.savez(output/'person_00.npz', faces=faces, **arrays)
            write_ms = (time.perf_counter()-write_started)*1000
            matrix = [[focal, 0, width/2], [0, focal, height/2], [0, 0, 1]]
            report = dict(**timing, **filter_report, npz_write_ms=write_ms,
                          image_width=width, image_height=height, hmr_ms=(reconstructed-detected)*1000,
                          worker_ms=(reconstructed-started)*1000, fit=fit, size=model.input_size,
                          provider=model.provider, detector='YOLO11m-Pose TensorRT', bbox=boxes[0].tolist(),
                          confidence=float(scores[0]), matrix=matrix, focal_source=command.get('focal_source'))
            if kind == 'image':
                (output/'inference.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
            emit('result', job=command['job'], report=report)
        except Exception as exc:
            if kind == 'stream':
                filters.reset('error')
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
