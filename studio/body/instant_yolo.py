# SPDX-License-Identifier: GPL-3.0-only
"""Person boxes for InstantHMR using the Studio YOLO11m-Pose engine."""
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from engine_registry import verify_engine
from studio_paths import path


class YoloPersonDetector:
    def __init__(self, confidence, max_persons):
        data = path('instanthmr_runtime')
        config_dir = Path(os.environ.setdefault('YOLO_CONFIG_DIR', str(data/'yolo-config')))
        config_dir.mkdir(parents=True, exist_ok=True)
        from ultralytics import YOLO

        engine = path('yolo_engine')
        with engine.open('rb') as stream:
            verify_engine(engine, hashlib.file_digest(stream, 'sha256').hexdigest())
        self.model = YOLO(str(engine), task='pose')
        self.confidence = confidence
        self.max_persons = max_persons

    def __call__(self, rgb):
        return self.detect_bgr(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def detect_bgr(self, bgr):
        results = self.model(bgr, conf=self.confidence, imgsz=640, device='cuda', verbose=False)
        boxes = results[0].boxes.data[:, [0, 1, 2, 3, 4, -1]].cpu().numpy()
        people = boxes[(boxes[:, 5] == 0) & (boxes[:, 4] >= self.confidence)]
        people = people[np.argsort(-people[:, 4], kind='stable')[:self.max_persons]]
        return people[:, :4], people[:, 4]
