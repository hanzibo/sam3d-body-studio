# SPDX-License-Identifier: GPL-3.0-only
"""Resources for the optional InstantHMR worker."""
from studio_paths import path


def model_path(fit):
    suffix = f'-fit{fit}' if fit else ''
    return path('instanthmr_runtime')/'onnx'/f'instanthmr-medium{suffix}.onnx'


def missing_resources(fit):
    return [p for p in (path('fast_python'), path('instanthmr_repo')/'instanthmr/inference.py',
                        model_path(fit), model_path(fit).with_name('mhr-body.onnx'),
                        path('yolo_engine')) if not p.is_file()]
