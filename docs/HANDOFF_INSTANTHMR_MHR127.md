# InstantHMR 常驻 worker · MHR127 交接

InstantHMR 的 `image` 和 `stream` 请求均支持 `"include_mhr127": true`。同一份 `person_00.npz` 会追加 127 个关节位置及全局旋转矩阵。骨骼来自该帧 `HMRPrediction.mhr_params` 的 204 个参数。fit 2 使用拟合后的参数。worker 按原生 MHR 正向运动学计算关节位姿，保持网格和关键点的原有输出。

## 启动与请求

从 Studio 仓库执行。启动前挂载 Data 并在 Studio 中释放其他已预热模型，常驻 worker 会持有独占 GPU 锁。

```bash
cd /home/hzb/Work/sam3d-body-deploy
python3 studio_paths.py --launch instanthmr --fit 2 --device tensorrt
```

等待输出以 `@@INSTANT ` 开头的 `ready`，其中包含 `capabilities.include_mhr127 == true`。使用 UTF-8 JSONL，通过标准输入逐行提交。创建结果目录后，按下例提交单图和同一张图的 JPEG 流请求。

```bash
cd /home/hzb/Work/sam3d-body-deploy
image="$PWD/docs/images/acceleration-overlays/tree-rgb.jpg"
out="$(mktemp -d -t instanthmr-mhr127.XXXXXX)"
mkdir -p "$out/image" "$out/stream"
python3 - "$image" "$out" <<'PY' | python3 studio_paths.py --launch instanthmr --fit 2 --device tensorrt
import base64
import json
import sys
from pathlib import Path

image, out = map(Path, sys.argv[1:])
print(json.dumps(dict(type="image", job="example-image", image=str(image),
                      output=str(out/"image"), include_mhr127=True)))
print(json.dumps(dict(type="stream", job="example-stream", jpeg=base64.b64encode(image.read_bytes()).decode(),
                      output=str(out/"stream"), include_mhr127=True)))
print(json.dumps(dict(type="stop")))
PY
printf '结果目录 %s\n' "$out"
```

常驻调用时，等待对应 `job` 回报再派下一帧。复用输出目录前先读取上一次结果。只消费 `result` 对应的文件，因为 `empty` 与 `error` 可能留有旧文件。

| 事件 | 含义 |
| --- | --- |
| `result` | 文件已经写完。开启时 `report.mhr127_format` 为 `instanthmr-mhr127-camera-v1`，默认 `report.pose_filter` 为 `none`。单图同时保存 `inference.json`。 |
| `empty` | 本帧未检测到人体。携带原 `job`，不生成本帧的 NPZ。 |
| `error` | 当前 `job` 失败，例如布尔字段无效、骨骼计算失败、MHR body 版本不支持或输出不可写。worker 继续接受请求。 |

省略 `include_mhr127` 或传 JSON 布尔值 `false` 时，继续输出原有的五个 NPZ 字段。worker 返回最高置信度的检测框 `report.bbox`（像素 xyxy）以及 YOLO 检测分数 `report.confidence`。每帧独立选人，人物身份需由调用方跨帧关联。GUI 的 One Euro 只影响 GUI 显示。worker 默认提供原始输出，流请求可显式开启 [One Euro](HANDOFF_INSTANTHMR_ONE_EURO.md)。

## 数组、坐标和索引

| NPZ 字段 | 形状 | 约定 |
| --- | --- | --- |
| `pred_joint_coords` | `(127, 3)`，float32 | 原生 rig 节点顺序。与网格一致的相机轴向、米制人体局部位置，尚未加平移。 |
| `pred_global_rots` | `(127, 3, 3)`，float32 | 同一 rig 顺序，每个节点的**全局**旋转，矩阵列分别为该关节原生局部 +X、+Y、+Z 轴在相机轴向下的方向。 |
| `pred_cam_t` | `(3,)` | 模型估计的相机轴向平移，单位米。投影或构造相机空间骨架时加一次。 |
| `pred_keypoints_3d` | `(70, 3)` | SDK 的 MHR70 地标，和网格一样尚未加平移。MHR70 有自己的索引，不能当作 rig 节点索引。 |
| `pred_keypoints_2d` | `(70, 2)` | SDK 返回的二维地标，映射回送入 worker 的完整解码图像，单位像素。 |
| `pred_vertices` / `faces` | `(18439, 3)` / 三角面索引 | 保留原有网格与拓扑。 |

令 `C = diag(1, -1, -1)`。对原生位置 `p_native`（厘米）和旋转 `R_native`，输出为 `p_body = C @ p_native / 100`、`R = C @ R_native`。相机 +X 向画面右，+Y 向下，+Z 向前。矩阵使用列向量，保留关节原生局部轴的朝向约定，仅转换全局基。用 `p_camera = p_body + pred_cam_t` 得到相机位置，用 `p_camera + R @ d_local` 把以米表示的关节局部偏移放入相机空间。若对照 SAM 3D Body 的原生 `joint_global_rots`，先左乘 `C`。若使用父节点局部旋转，计算 `R_parent.T @ R_child`。

`report.matrix` 给出本帧实际使用的内参，形式为 `[[f,0,width/2],[0,f,height/2],[0,0,1]]`。可传可选字段 `focal`（像素），否则使用 SDK 默认焦距。即使由相机标定值提供 `focal`，横纵焦距仍共用这个值，主点仍在图像中心。`report.image_width`、`report.image_height` 是解码后的完整输入尺寸。worker 不做去畸变，若调用方事先校正，二维输出对应校正后的输入。投影三维点时使用 `p_camera` 和 `report.matrix`。

完整名称与父索引见 [MHR127 节点表](instanthmr_mhr127_joints.csv)，根节点父索引为 `-1`。左右表示被拍摄者的解剖侧。

| 部位 | 右侧 | 左侧 |
| --- | --- | --- |
| 锁骨 | 38 `r_clavicle` | 74 `l_clavicle` |
| 上臂／肩关节 | 39 `r_uparm` | 75 `l_uparm` |
| 前臂／肘关节 | 40 `r_lowarm` | 76 `l_lowarm` |
| 腕部扭转节点 | 41 `r_wrist_twist` | 77 `l_wrist_twist` |
| 手腕 | 42 `r_wrist` | 78 `l_wrist` |

例如右前臂骨段方向可用 `p[42] - p[40]`。把变化前后的腕部全局旋转记为 `R_before`、`R_after`，`R_after @ R_before.T` 表示在相机轴向下的全局旋转变化。位移方向本身不足以恢复沿骨段长轴的扭转。合成样例中的左右前臂分别只更改对应侧的原生 `lowarm_twist` 参数，验证扭转轴与骨段是否一致。中性样例由 204 个零生成，用于核对节点静止姿态和局部轴。

### Rig 固定方式

- MHR body ONNX SHA-256 为 `eca2224d724f91b9e4f4bd7c86f6eafc74ab59ff0494bfb462e375cd04dac0fb`。
- 节点表和原生 FK 对照所用本地 TorchScript rig SHA-256 为 `352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc`。
- 请求开启时，首次检测到人后初始化 CPU FK session，复用现有 ONNX 的骨骼子图，运行阶段无需加载 TorchScript rig 或新增 GPU 引擎。保留已有 GPU MHR 网格链路。对不同 SHA 的 body 图，请先复核骨骼输出张量、节点顺序和数值再发布新的兼容版本。旧请求无需运行该子图。

## 验证与样例

在本机 RTX 4060 Laptop GPU 上，用 Medium 288 / fit 2 / TensorRT 和 YOLO11m-Pose TensorRT 实测。常驻进程完成启动预热后，再用 3 张 Gemini RGB 录制帧循环运行，交错开启和关闭，共 50 次/档计入统计。每档另有 5 次流预热，首次启用也排除在统计外。

| 指标（ms，P50 / P95） | 关闭 | 开启 |
| --- | ---: | ---: |
| JPEG 解码与转 RGB | 3.34 / 3.41 | 3.34 / 3.51 |
| YOLO 检测 | 5.30 / 6.01 | 5.32 / 6.07 |
| `hmr_ms` | 4.97 / 5.50 | 5.00 / 5.56 |
| `worker_ms` | 13.64 / 14.83 | 13.68 / 15.03 |
| `mhr127_ms` | — | 0.53 / 0.56 |
| `npz_write_ms` | 0.80 / 0.95 | 0.82 / 0.95 |
| 请求到收到结果 | 15.22 / 16.38 | 15.81 / 17.30 |

`hmr_ms` 仅计 InstantHMR SDK 预测和原有 MHR 网格与 MHR70 计算。`worker_ms` 从输入解码开始计至 SDK 返回。两者都保持原计时边界，不包含新增骨骼和写盘。`mhr127_ms` 包含骨骼 FK 和矩阵转换，首次启用还包含初始化，本次为 215.71 ms。实时接入可先用已知包含人体的图片预热该路径。`npz_write_ms` 计至 NPZ 写入结束。请求到结果从调用方开始序列化及发送 JSON 起计，停在读到结果事件。这里不计相机采集、构造 Base64、客户端读取 NPZ 或渲染。

- 验证省略字段的 `image`、显式关闭的 `stream`、开启的两种请求、无人帧、无效参数与输出路径错误。对同图切换骨骼选项，原字段逐元素一致。
- 127 个位置和旋转均为有限值。实拍帧 `RᵀR-I` 最大元素绝对值和 `|det(R)-1|` 均为 1.19×10⁻⁷。从同帧 127 节点和网格重算 MHR70，与 SDK CUDA 输出的最大逐轴差为 0.477 mm。
- 16 组相同 MHR204 输入经过导出 FK 与 InstantHMR 原生 `MHRBody.skeleton()` 对照，最大位置分量差为 3.58×10⁻⁷ m，最大旋转元素差为 4.22×10⁻⁷。左右合成扭转均约 40.11°，扭转轴与前臂骨段单位向量的绝对点积为 0.9953，腕部位置和对侧腕部旋转无变化。合成屈肘使左右腕各移动约 160 mm。这些结果检验导出协议、索引和坐标一致性。实拍中人体姿态精度需要独立真值。
- `outputs/instanthmr-mhr127/image-mhr127/person_00.npz` 为实拍单图样例。`outputs/instanthmr-mhr127/stream-mhr127/person_00.npz` 为实拍流样例。
- 同一目录的 `fk-neutral.npz`、`fk-flexion.npz`、`fk-r-twist.npz`、`fk-l-twist.npz` 为合成样例，包含所用 `mhr_params` 和输出的骨骼数组。`validation.json` 含原始逐帧耗时与两侧腕部轴方向。

从仓库根目录复跑校验。使用现有 Fast Conda 环境及可信本地 rig，可将三个 JPEG 替换为其他能检测到人的样本。

```bash
rgb='outputs/rgbd-sequences/前臂上臂手腕直线转圈__20261107-194918-014822/rgb'
PYTHONPATH="$PWD:$PWD/third_party/InstantHMR" \
  /run/media/hzb/Data/conda-envs/fast-sam3d-body/bin/python3.12 scripts/check_instant_mhr127.py \
  --rig /home/hzb/Work/work_files/Fast-SAM-3D-Body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt \
  --output outputs/instanthmr-mhr127 \
  "$rgb"/000{000,120,300}.jpg
```
