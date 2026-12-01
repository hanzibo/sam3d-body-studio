# FAB in SAM 3D Body Studio

[FAB](https://github.com/noahcao/FAB) provides its own detector and body checkpoints. Studio runs its camera-space reconstruction in a separate worker using the existing Fast Conda environment. The worker shares Studio’s GPU lease with the other model tabs.

## Studio workflow

Open **FAB 重建**. The top card holds the launch profile. The left panel accepts an image, a mouse-drawn person box, or a camera. The right panel has a color overlay and a rotatable 3D preview. **应用并预热** applies the settings and warms the detector, body network, and fitter on a bundled photo. Release the model before changing the launch profile.

| Control | Default | Effect |
| --- | --- | --- |
| 人体模型 | FAB-S | FAB-L uses a larger encoder and needs more memory |
| 执行后端 | Automatic | Use a compatible local body engine when present and the compiled PyTorch path otherwise. Eager shortens initial startup |
| 拟合 SMPL 网格 | On | Fit SMPL from FAB’s predictions. Turn it off to preview and export the MHR mesh |
| 输出身体部位 / 掩码 | Off | Include maps supported by the selected checkpoint in saved still results |
| 检测尺寸 and 检测置信度 | 640 and 0.25 | 960 uses the PyTorch detector and can find smaller people |
| 最多人体 | 1 | Raise up to 4. Compiled PyTorch reuses its single-person CUDA graph for each person to limit VRAM |
| 预热次数 | 3 | Reuses the bundled single-person image. The first compile can take several minutes |
| 使用标定内参 | On | Use the camera calibration or a compatible adjacent `camera.json`. FAB uses the image diagonal as focal length when calibration is unavailable |

The model status shows the active body and detector backends. One still produces `input.png`, `inference.json`, and a `person_XX.npz` per person. The NPZ includes the selected mesh and faces plus FAB’s available raw output, including MHR70, dense surface points, camera translation, and SMPL pose and shape when fitted. Mesh coordinates are in meters, with x right, y down, and z forward. Choose **另存网格 PLY…** to export the displayed person. Continuous camera preview uses the latest available frame and temporary results. It does not write a recording.

The result panel has a **One Euro** switch and a collapsible **滤波参数** row. Smoothing is off by default. The saved defaults are 1.50 Hz minimum cutoff, 5.00 speed response β and 1.00 Hz derivative cutoff. The control can be adjusted while streaming. It smooths camera-space mesh vertices for both preview modes using the camera frame timestamps. Still reconstruction and PLY export use the raw geometry. History resets after a stream restart, a settings change, a gap over 0.5 s, or a loss of confident box correspondence.

## Local setup

Use the paths in [paths.example.json](../config/paths.example.json) as a template for the ignored `config/local.json`. This machine uses the existing `fast-sam3d-body` Conda environment, the upstream checkout at `third_party/FAB`, and these Data locations.

| Setting | Local path |
| --- | --- |
| `fab_home` | `/run/media/hzb/Data/models/FAB` |
| `fab_outputs` | `/run/media/hzb/Data/experiments/FAB/studio` |
| `fast_python` | `/run/media/hzb/Data/conda-envs/fast-sam3d-body/bin/python` |

The checkout is pinned to `181e5bdc026cafa6144737a0a3984a13dfbb688f`. Model files come from [the upstream release](https://huggingface.co/noahcao/FAB/tree/0332cd2f45f4aaf4c1eff4f7b802b6d00c551657). Follow the [upstream installation instructions](https://github.com/noahcao/FAB#quick-start) for the Data directory layout and asset checksums. Studio passes `fast_checkpoint_dir` as `FAB_SAM3D`. FAB reads the SAM 3D Body model configuration and MHR asset from there. Its inference weights come from its own release. Additional Python packages can live under `fab_home/runtime-deps` so the shared Conda environment stays intact. The launcher sends package caches, temporary files, and compiler caches to the Data disk.

## Repeat the still-image benchmark

Run from the Studio root. Without `--reference` or `--coco`, the worker measures automatic detection through mesh output.

```bash
python3 studio_paths.py --launch fab --model fab-s --execution auto \
  --benchmark /run/media/hzb/Data/experiments/FAB/inputs/gemini12 \
  --reference /run/media/hzb/Data/experiments/standard-reference-yolo-20261109/std512 \
  --output /run/media/hzb/Data/experiments/FAB/bench-repeat
```

Timing includes detection, crop, body inference, output transfer, and optional fitting, with CUDA synchronization. Image decoding, mesh writes and display are outside the timer. The comparison with SAM 3D Body Standard uses its saved box and uses matching intrinsics on the same 12 images. Those differences measure agreement between predictions. A COCO evaluation uses ground-truth boxes and labeled visible 2D keypoints. FAB’s published speed and 3DPW accuracy use [a different benchmark protocol](https://github.com/noahcao/FAB/blob/main/docs/acceleration.md).

### Local measurements

The timing run used 12 single-person Gemini 336L photos on an RTX 4060 Laptop GPU with 8 GB of VRAM. FAB ran 10 timed repetitions per photo. Standard used 20 repetitions per photo and its saved person box. All FAB rows include automatic detection and SMPL fitting.

| Pipeline | Median (ms) | P95 (ms) | FPS at median |
| --- | ---: | ---: | ---: |
| SAM 3D Body Standard BF16 512, supplied box | 150.01 | 151.48 | 6.67 |
| FAB-S Eager, PyTorch detector | 57.32 | 59.75 | 17.45 |
| FAB-S compiled body, PyTorch detector | 24.67 | 24.91 | 40.53 |
| FAB-S compiled body, FP16 TensorRT detector | 20.41 | 20.78 | 49.00 |
| FAB-S BF16 TensorRT body, FP16 TensorRT detector | **18.94** | **19.62** | **52.79** |

With matched boxes and Gemini intrinsics, the dual TensorRT path differed from Standard by a mean 74.27 mm over MHR70 after centering on the hips, and by 71.98 mm in camera coordinates. The Gemini photos lack 3D joint labels. The dual TensorRT and compiled body paths differed from FAB-S Eager by a mean 5.75 mm and 4.65 mm, respectively, over the same joints in camera coordinates.

The local body engine uses TensorRT 10.16.1.11. Its FP32 ONNX export was checked against PyTorch. The build lowered static scatter and sequence operators for the local parser. Studio’s automatic preset now loads this engine and the detector engine from `fab_home/engines/<gpu>/`. The two-person compiled profile measured 39.07 ms median on the upstream joggers photo. This measurement uses sequential reuse of the single-person graph.

In camera coordinates, the same 12 RGB-D frames provide a visible-surface check using the archived person masks. Each image contributes equally. Depth MAE uses pixels with both measured depth and projected mesh. Capped MAE includes all valid foreground depth pixels, caps each error at 100 mm and assigns 100 mm to missing mesh pixels.

| Mesh | Depth MAE (mm) | Capped MAE (mm) | Silhouette IoU |
| --- | ---: | ---: | ---: |
| Standard MHR | 72.00 | 63.98 | 0.843 |
| FAB-S dual TensorRT, fitted SMPL | 61.51 | 58.74 | 0.787 |
| FAB-S dual TensorRT, direct MHR | 83.08 | 70.38 | 0.777 |

The COCO subset contained 20 single-person images and 296 visible annotated joints. The distance is measured on the original image. PCK uses 5% of the longest side of the labeled person box as the threshold.

| Keypoints | Mean error (px) | PCK@5% |
| --- | ---: | ---: |
| Standard, projected | 6.69 | 92.23% |
| FAB-S compiled, dense 2D head | 6.90 | 92.57% |
| FAB-S compiled, projected | 8.62 | 87.84% |
| FAB-S dual TensorRT, dense 2D head | 6.92 | 92.57% |
| FAB-S dual TensorRT, projected | 8.68 | 88.18% |

Upstream reports 63.8 FPS on an RTX 4070 Ti SUPER with TensorRT detector and body engines on a mixed COCO/3DPW sample. The local SMPL asset has a different checksum from the one prescribed in the upstream evaluation. The COCO subset measures 2D accuracy and leaves 3DPW MPJPE and PA-MPJPE unverified.

### FAB-L on the RTX 4060 Laptop GPU

The **精度优先 · FAB-L** preset uses the upstream ViT-L checkpoint at 512 × 512.
The released checkpoint stores its floating-point tensors in FP32. The installed
single-person engine uses BF16 mixed precision, with the shared FP16 TensorRT
detector. The automatic backend uses
`fab_home/engines/<gpu>/fab-l/body-m1.engine` and its adjacent metadata.

The verified `weights/fab-l/model.pt` SHA-256 is
`83531ac15212feb72aec8ba520e3e7bb19493e2263867bde1bf06d828a17fc6d`.
TensorRT 10.16.1.11 built the 1.05 GB engine on this GPU. The FP32 export
passed the upstream-style parity check on a real COCO crop. Loading the body
and detector together on this 8 GB card requires releasing PyTorch's unused
CUDA cache before the detector is initialized.

The 100-image COCO val2017 subset contains 1,308 visible joints. It covers
one labeled person per image and includes the 20 images above. Each timing
row uses the FP16 TensorRT detector at 640, SMPL fitting, five warmups, and
ten timed repetitions per image. Accuracy uses the labeled boxes.

| Body backend | P50 (ms) | P95 (ms) | FPS at P50 | Dense error (px) | MHR projected error (px) | Dense / projected OKS AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FAB-S TensorRT | 18.98 | 20.14 | 52.68 | 7.68 | 10.17 | 75.71 / 63.44 |
| FAB-L PyTorch Compile + CUDA Graph | 47.78 | 49.19 | 20.93 | 6.65 | 8.35 | 84.11 / 75.40 |
| FAB-L TensorRT | 46.67 | 48.27 | 21.43 | 6.65 | 8.43 | 83.99 / 75.52 |

FAB-L TensorRT reduced median time by 2.3% relative to compiled FAB-L.
Its projected PCK@5% changed from 88.38% to 87.69%. With the same inputs,
the two FAB-L backends differed by a mean 8.83 mm over camera-space MHR70
and 5.98 mm over fitted SMPL vertices. The 2D scores apply to this subset
and its labeled boxes. The 3D distances measure backend agreement.

Repeat the local COCO benchmark from the project root with the subset
manifest and images under `/run/media/hzb/Data/experiments/FAB/inputs/coco`.

```bash
DATA=/run/media/hzb/Data/experiments/FAB
python3 studio_paths.py --launch fab --model fab-l --execution auto \
  --benchmark "$DATA/inputs/coco/val2017-subset100" \
  --coco "$DATA/inputs/coco/subset100.json" --warmup 5 --runs 10 \
  --output "$DATA/fab-l/coco100-repeat"
```

## Run the upstream video demo

Release the other Studio GPU models first. The following command runs all 180 frames and writes the overlay video, a poster frame and per-frame results to Data.

```bash
mkdir -p /run/media/hzb/Data/experiments/FAB/video-s-full
python3 -c 'import os, sys; from studio_paths import environment, path; p = str(path("fast_python")); os.execve(p, [p, "-u", *sys.argv[1:]], environment("fab"))' \
  -m fab.video third_party/FAB/assets/demo/dancer_street.mp4 \
  --model fab-s \
  --out /run/media/hzb/Data/experiments/FAB/video-s-full/dancer.mp4
```

The Studio tab covers camera-space motion and mesh preview. Upstream [world reconstruction](https://github.com/noahcao/FAB/blob/main/docs/world.md) needs a separate set of scene and camera estimation tools. Use [the full evaluation instructions](https://github.com/noahcao/FAB/blob/main/docs/evaluation.md) with the prescribed SMPL release and 3DPW data to reproduce the published 3D metrics.
