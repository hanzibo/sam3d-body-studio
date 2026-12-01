# InstantHMR 启动指南

本机已部署 InstantHMR。Studio 默认使用 **InstantHMR Medium 288 / fit 2 / TensorRT**，人体检测由 **YOLO11m-Pose TensorRT** 完成。启动前确认 Data 盘已挂载，并在 Studio 里释放其他已预热的 GPU 模型。

## 从 Studio 启动

```bash
cd /home/hzb/Work/sam3d-body-deploy
./launch_gui.sh
```

进入「InstantHMR」标签页，保留默认方案，点击「应用并预热」。显示「已就绪」后，点击「载入示例」或「选择图片…」，再点击「重建当前图片」。右侧可查看 3D 预览或彩色叠加。单图结果保存在 `outputs/instant-reconstruction/`。

## 从终端跑一张图

以下命令复用 Studio 的模型路径和 Python 环境，在临时目录写入结果。把 `image` 改成自己的图片绝对路径即可。

```bash
cd /home/hzb/Work/sam3d-body-deploy
image="$PWD/docs/images/acceleration-overlays/tree-rgb.jpg"
out="$(mktemp -d -t instanthmr.XXXXXX)"
python3 - "$image" "$out" <<'PY' | python3 studio_paths.py --launch instanthmr --fit 2 --device tensorrt
import json
import sys

print(json.dumps({"type": "image", "job": "demo", "image": sys.argv[1], "output": sys.argv[2]}))
print(json.dumps({"type": "stop"}))
PY
printf '结果目录：%s\n' "$out"
```

看到 `@@INSTANT` 的 `result` 事件即表示成功。结果目录包含 `person_00.npz`（网格、相机平移和 2D/3D 关键点）与 `inference.json`（耗时和检测框）。下游程序可保持 worker 常驻，按行写入 JSON 请求，等上一条返回后再发送下一条。

模型和运行环境位于 `/run/media/hzb/Data/models/InstantHMR`。启动路径由 `config/local.json` 配置，推理协议入口在 [instant_worker.py](../studio/body/instant_worker.py)。
