# InstantHMR 实时 One Euro · WT901 接入

在 Studio 根目录运行 `python3 studio_paths.py --launch instanthmr --fit 2 --device tensorrt`。等待 `@@INSTANT` 的 `ready` 事件，检查 `capabilities.one_euro == "instanthmr-one-euro-v1"`。原有 [MHR127 协议](HANDOFF_INSTANTHMR_MHR127.md) 仍适用。滤波仅用于 `stream`，两个滤波器默认关闭。

## 请求

WT901 可把启动配置放进每帧请求。以下是完整字段示例，将 JPEG 内容、已存在的输出目录、作业 ID 和采集时间替换为实际值。

```json
{
  "type": "stream",
  "job": "frame-42",
  "jpeg": "<base64 JPEG>",
  "output": "/tmp/instant-preview",
  "include_mhr127": true,
  "stream_id": "gemini-session-1",
  "timestamp_s": 3527.8224,
  "one_euro": {
    "pose": {"min_cutoff_hz": 12.0, "beta": 0.5, "d_cutoff_hz": 1.0},
    "translation": {"min_cutoff_hz": 1.5, "beta": 5.0, "d_cutoff_hz": 1.0}
  }
}
```

`pose`、`translation` 各自省略或传 `false` 即关闭。传 `{}` 即以默认参数启用，也可只提供要覆盖的参数。省略整个 `one_euro` 保持旧行为。关闭时无需其它滤波字段。传了启用选项的 `image` 请求会收到该作业的 `error`。

| 参数 | 姿态默认 | 相机平移默认 | 单位与范围 |
| --- | ---: | ---: | --- |
| `min_cutoff_hz` | 12.0 | 1.5 | Hz，闭区间 [0.001, 1000] |
| `beta` | 0.5 | 5.0 | 姿态 Hz/(rad/s)，平移 Hz/(m/s)，闭区间 [0, 1000] |
| `d_cutoff_hz` | 1.0 | 1.0 | Hz，闭区间 [0.001, 1000] |

使用 JSON 数值。发送非法值或未知参数会收到该 `job` 的 `error`。`beta=0` 时导数截止频率仍可设置，速度项不再影响最终截止频率。两路滤波均为因果滤波，响应滞后取决于设置和动作速度。

推荐 `timestamp_s=host_monotonic_ns/1e9`，使用该帧实际采集的单调时钟，范围 [0, 10¹⁵] 秒。省略时用 worker 的 `time.perf_counter()`。同一会话持续使用一种时钟。建议每次启动采集或切换相机时更换 `stream_id`，允许 1–128 字符，省略时为 `"default"`。也可在新源首帧传 `"reset_one_euro": true`，后续帧省略。

## 输出与状态

只有作业收到 `result` 才读取 `person_00.npz`。字段形状和坐标约定沿用 MHR127。启用了滤波的作业会回报 `report.one_euro`，包含实际补全的 `pose` 与 `translation` 参数（关闭为 `false`）、`stream_id`、`timestamp_s`、`timestamp_source`（`capture` 或 `worker_monotonic`）和 `reset_reason`（连续时为 `null`）。`report.pose_filter` 与 `report.translation_filter` 分别是 `one-euro` 或 `none`。`report.keypoints_2d_source` 始终为 `model`（启用时回报）。旧调用按原规则回报。

- **姿态**复用 SDK 的环绕角 One Euro，在 SDK 的 FK 之前处理 `mhr_params[3:68]`，单位弧度，包含根旋转和 SDK 定义的身体角。网格、MHR70 三维和 MHR127 的位置及全局旋转由同一份参数计算。SDK 切片以外的参数保持本帧预测值。
- **平移**复用 Studio 的三维向量速度 One Euro，仅处理相机平移 `pred_cam_t`，单位米。相机空间仍为人体局部点加一次 `pred_cam_t`。
- `pred_keypoints_2d` 保留 fit 2 图的本帧像素预测。需要与平滑后骨架严格对齐的二维叠加时，用相机空间三维点和 `report.matrix` 重投影。`person_00.npz` 里的标准字段按生效开关保存对应结果。要同时对照原值，可以对同一 JPEG 另跑关闭滤波的请求，使用独立 worker 或分段回放，避免中断当前流的滤波历史。

worker 只维护一个活动流的历史。切到另一流不会继承历史，切回也从当前帧重新起算。`stream_id`、输入宽高或焦距变化触发 `stream_changed`。同分辨率同焦距的换相机由调用方更换 ID 或显式重置。其它重置原因是 `first_frame`、`requested`、`configuration_changed`、`clock_changed`、`non_increasing_timestamp`、相邻采集时间差超过 0.5 秒的 `gap`、相邻最高分框 IoU 低于 0.3 的 `low_iou`、`empty`、`error` 和 `disabled`。重置后的首帧直接输出本帧数据。独立单图请求不参与实时流历史。框重叠是粗略的连续性检查，两个人框互相覆盖时仍可能误关联。

## 回放验证

用 RTX 4060 Laptop GPU、Medium 288 / fit 2 / TensorRT 和 YOLO11m-Pose TensorRT，逐帧回放 Gemini 录制序列中第 100–129 帧，使用原始单调采集时钟，跨度 0.967 秒。

- 分别验证关闭、只开姿态、只开平移、两者都开。只开姿态时相机平移逐元素不变。只开平移时网格、MHR70 三维、MHR127 位置和旋转逐元素不变。全部方案的二维关键点逐元素一致。用同帧已滤波的网格与 MHR127 节点重算 MHR70，与 SDK 输出的最大逐轴差为 0.590 mm。
- 以两实例的实设参数 `1.5 Hz / β 0.5 / 1 Hz` 为基线，每次仅改一项。改最小截止到 6 Hz、改 β 到 12、改导数截止到 8 Hz，三个改动分别改变了姿态旋转矩阵和平移数据。实际配置由每组样例的 JSON 回报。
- 回放验证流 ID 更换、时间戳相等、断流、显式重置、配置更改、时钟更换、空帧、无效请求及关闭再开启。每次重置后的首帧均回到同一原始预测。另做了低 IoU、焦距更换及时间戳回退的状态边界检查，并通过原 MHR127 导出回归检查。这是录制回放验证。

从仓库根目录复现：

```bash
/run/media/hzb/Data/conda-envs/fast-sam3d-body/bin/python3.12 scripts/check_instant_one_euro.py \
  'outputs/rgbd-sequences/前臂上臂手腕直线转圈__20261107-194918-014822' \
  outputs/instanthmr-one-euro
```

`outputs/instanthmr-one-euro/` 下有 `validation.json` 及各方案末帧的 NPZ 和对应回报。优先对照同一图像的 `off.npz`、`pose.npz`、`translation.npz`、`both.npz`。其中姿态默认 12 / 0.5 / 1，平移默认 1.5 / 5 / 1。
