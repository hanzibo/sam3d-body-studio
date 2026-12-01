# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 hanzibo and contributors.
"""Machine-local paths and process environments; no model imports at GUI startup.

Copy config/paths.example.json to config/local.json, or set SAM3D_STUDIO_PATHS.
Relative paths resolve against the Studio checkout, never the caller's cwd.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = Path(os.environ.get('SAM3D_STUDIO_PATHS', ROOT/'config/local.json')).expanduser().resolve()
DEFAULTS = {
    'hand_warmup_image': 'assets/hand-warmup.jpg',
    'hand_detector_engine': 'models/hands/detector_fp16.engine',
    'hand_detector_checkpoint': 'models/hands/detector.pt',
    'hand_sequence_outputs': 'outputs/hand-sequences',
    'official_repo': 'third_party/sam-3d-body',
    'fast_repo': 'third_party/Fast-SAM-3D-Body',
    'fab_repo': 'third_party/FAB',
    'fab_home': 'models/fab',
    'fab_outputs': 'outputs/fab',
    'instanthmr_repo': 'third_party/InstantHMR',
    'instanthmr_runtime': 'models/instanthmr',
    'comfy_repo': 'third_party/ComfyUI',
    'sam3_repo': 'third_party/sam3',
    'standard_python': 'envs/standard/bin/python',
    'fast_python': 'envs/fast/bin/python',
    'camera_python': 'envs/camera/bin/python',
    'kinect_python': 'envs/kinect/bin/python',
    'webcam_calibration': 'config/local.webcam.json',
    'sam3_python': 'envs/sam3/bin/python',
    'standard_checkpoint': 'models/sam_3d_body_dinov3_bf16.safetensors',
    'sam3_checkpoint': 'models/sam3/sam3.pt',
    'backbone_engine_512': 'models/engines/512/backbone_dinov3_fp16.engine',
    'backbone_engine_384': 'models/engines/384/backbone_dinov3_fp16.engine',
    'backbone_engine_int8_512': 'models/engines/embedl512/embedl_sam3dbody_int8_trt10_fp16.engine',
    'backbone_engine_int8_384': 'models/engines/embedl384/embedl_sam3dbody_int8_384_trt10_fp16.engine',
    'torch_home': 'models/torch-hub',
    'inductor_cache': 'models/torch-cache/fast',
    'yolo_config': 'outputs/yolo-config',
    'smpl_assets': 'assets/smpl',
    'engine_registry': 'config/local.engines.json',
}
DERIVED = {
    'fast_checkpoint_dir': ('fast_repo', 'checkpoints/sam-3d-body-dinov3'),
    'yolo_engine': ('fast_repo', 'checkpoints/yolo/yolo11m-pose.engine'),
    'yolo_checkpoint': ('fast_repo', 'checkpoints/yolo/yolo11m-pose.pt'),
    'dinov3_repo': ('torch_home', 'hub/facebookresearch_dinov3_main'),
}

def read_config():
    value = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.is_file() else {}
    if not isinstance(value, dict):
        raise ValueError('Path configuration must be a JSON object')
    unknown = value.keys() - (DEFAULTS.keys() | DERIVED.keys())
    if unknown:
        raise ValueError('Unknown path configuration keys: '+', '.join(sorted(unknown)))
    if any(not isinstance(v, str) or not v.strip() for v in value.values()):
        raise ValueError('All configured paths must be non-empty strings')
    return value

VALUES = read_config()

def path(key):
    if key in VALUES:
        result = Path(os.path.expandvars(VALUES[key])).expanduser()
    elif key in DERIVED:
        parent, suffix = DERIVED[key]
        return path(parent)/suffix
    else:
        result = Path(DEFAULTS[key])
    return result.resolve() if result.is_absolute() else (ROOT/result).resolve()


def environment(kind):
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'PYOPENGL_PLATFORM', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR'):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    if kind == 'gui':
        env.update(QT_API='pyqt5', QT_QPA_PLATFORM=env.get('QT_QPA_PLATFORM', 'xcb'))
    elif kind == 'fab':
        home = path('fab_home')
        cache = home/'cache'
        runtime = home/'runtime-deps'
        site_packages = sorted(path('fast_python').parent.parent.glob('lib/python*/site-packages'))
        libraries = [str(library) for site in (runtime, *site_packages)
                     for library in (site/'tensorrt_libs', *sorted(site.glob('nvidia/*/lib')))
                     if library.is_dir()]
        env.update(
            FAB_HOME=str(home), FAB_SAM3D=str(path('fast_checkpoint_dir')),
            PYTHONPATH=os.pathsep.join(map(str, (runtime, path('fab_repo'), ROOT))),
            LD_LIBRARY_PATH=os.pathsep.join(filter(None, (*libraries, env.get('LD_LIBRARY_PATH')))),
            HF_HOME=str(cache/'huggingface'), XDG_CACHE_HOME=str(cache/'xdg'),
            TORCH_HOME=str(cache/'torch'), TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
            CUDA_CACHE_PATH=str(cache/'cuda'),
            TRITON_CACHE_DIR=str(cache/'triton'), YOLO_CONFIG_DIR=str(cache/'yolo'),
            TMPDIR=str(cache/'tmp'), PYOPENGL_PLATFORM='egl', MUJOCO_GL='egl',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCHINDUCTOR_COMPILE_THREADS='1',
            YOLO_AUTOINSTALL='False',
        )
    elif kind == 'instanthmr':
        runtime = path('instanthmr_runtime')
        site_packages = sorted(path('fast_python').parent.parent.glob('lib/python*/site-packages'))
        libraries = [library for site in site_packages
                     for library in (*sorted(site.glob('nvidia/*/lib')), site/'tensorrt_libs')]
        libraries = [str(library) for library in libraries if library.is_dir()]
        if env.get('LD_LIBRARY_PATH'):
            libraries.append(env['LD_LIBRARY_PATH'])
        env.update(PYTHONPATH=os.pathsep.join(map(str, (runtime/'runtime-py312', runtime/'runtime-deps',
                                                      path('instanthmr_repo'), ROOT))),
                   LD_LIBRARY_PATH=os.pathsep.join(libraries), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   HF_HOME=str(runtime/'hf-cache'), XDG_CACHE_HOME=str(runtime/'xdg-cache'),
                   YOLO_CONFIG_DIR=str(runtime/'yolo-config'), TORCH_HOME=str(runtime/'torch-cache'))
    elif kind != 'camera':
        source = [path('fast_repo')] if kind in ('fast', 'build') else [path('comfy_repo'), path('official_repo')]
        env.update(PYTHONPATH=os.pathsep.join(map(str, source)), PYOPENGL_PLATFORM='egl',
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCHINDUCTOR_COMPILE_THREADS='2',
                   TORCH_HOME=str(path('torch_home')), TORCHINDUCTOR_CACHE_DIR=str(path('inductor_cache')),
                   YOLO_CONFIG_DIR=str(path('yolo_config')))
    return env


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', choices=['recorder','gui','standard','fast','camera','render','single','build','instanthmr','fab'])
    parser.add_argument('--doctor', action='store_true')
    parser.add_argument('--backend', choices=['orbbec','kinect','webcam'], default='orbbec')
    args, extra = parser.parse_known_args()
    if args.doctor:
        if extra: parser.error('Unexpected doctor arguments')
        items = {k: {'path': str(path(k)), 'exists': path(k).exists()} for k in [*DEFAULTS, *DERIVED]}
        print(json.dumps({'config': str(CONFIG_FILE), 'configured': CONFIG_FILE.is_file(), 'paths': items}, indent=2))
        return
    if not args.launch: parser.error('Specify --launch or --doctor')
    kind = args.launch
    interpreter = {'recorder':'standard','gui':'standard','standard':'standard','fast':'fast','camera':'camera',
                   'render':'standard','single':'standard','build':'fast','instanthmr':'fast','fab':'fast'}[kind]
    kinect = kind == 'camera' and args.backend == 'kinect'
    executable = path('kinect_python' if kinect else interpreter+'_python')
    if not executable.is_file():
        parser.exit(1, f'Python environment missing: {executable}\nConfigure {CONFIG_FILE}; see docs/INSTALL.md\n')
    scripts = {'recorder':'gui/rgbd_recorder.py', 'gui':'gui/app.py'}
    modules = {
        'standard':'studio.body.resident_worker', 'fast':'studio.body.fast_worker',
        'render':'studio.body.render_comparison', 'single':'studio.body.run_comfy',
        'build':'studio.body.build_backbone',
        'instanthmr':'studio.body.instant_worker',
        'fab':'studio.body.fab_worker',
    }
    if kind == 'camera':
        modules['camera'] = {
            'orbbec':'studio.cameras.camera_worker',
            'kinect':'studio.cameras.kinect_camera_worker',
            'webcam':'studio.cameras.webcam_camera_worker',
        }[args.backend]
    entry = [str(ROOT/scripts[kind])] if kind in scripts else ['-m', modules[kind]]
    if kind == 'gui':
        folder = ROOT/'outputs/gui'; folder.mkdir(parents=True, exist_ok=True)
        with (folder/'desktop.log').open('ab') as log:
            os.dup2(log.fileno(), 1); os.dup2(log.fileno(), 2)
    os.chdir(ROOT)
    os.execve(str(executable), [str(executable), '-u', *entry, *extra], environment('gui' if kind == 'recorder' else kind))

if __name__ == '__main__': main()
