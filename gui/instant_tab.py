# SPDX-License-Identifier: GPL-3.0-only
"""InstantHMR workspace with a resident worker and a latest-frame camera stream."""
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
import uuid

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from overlay_view import OverlayView
from studio.body.instant_config import missing_resources
from studio.body.instant_temporal import InstantMeshFilter
from studio.cameras.gui_camera import select_camera_intrinsics
from studio.rgbd.rgbd_geometry import write_ply
from studio_paths import ROOT


class InstantTab(QtWidgets.QWidget):
    def __init__(self, host, canvas_factory, viewer_factory, sample):
        super().__init__()
        self.host, self.sample = host, sample
        self.state = 'off'
        self.pending = None
        self.buffer = b''
        self.source = self.metadata = None
        self.result = self.result_dir = None
        self.streaming = False
        self.mesh_filter = None
        self.filtered_geometry = None
        self.deadline = None
        self.last_index = None
        self.temp = None
        self.closing = False
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.kill_timer = QtCore.QTimer(self, singleShot=True, interval=2500)
        self.kill_timer.timeout.connect(self.process.kill)
        self.job_timer = QtCore.QTimer(self, singleShot=True, interval=30000)
        self.job_timer.timeout.connect(self.timeout)
        self.countdown = QtCore.QTimer(self, interval=100)
        self.countdown.timeout.connect(self.countdown_tick)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(16)
        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel('InstantHMR')
        title.setObjectName('title')
        header.addWidget(title)
        header.addStretch()
        self.demo_btn = self.button('载入示例', lambda: self.load_image(self.sample))
        self.open_btn = self.button('选择图片…', self.choose_image)
        header.addWidget(self.demo_btn)
        header.addWidget(self.open_btn)
        layout.addLayout(header)

        profile = QtWidgets.QFrame(objectName='card')
        settings = QtWidgets.QGridLayout(profile)
        settings.addWidget(QtWidgets.QLabel('启动方案'), 0, 0)
        settings.addWidget(QtWidgets.QLabel('Medium · 288 × 288 · YOLO11m-Pose TensorRT'), 0, 1, 1, 4)
        self.fit = QtWidgets.QComboBox()
        for label, value in [('fit 2 · 双裁剪拟合', 2), ('fit 1 · 单裁剪拟合', 1), ('fit 0 · 仅网络', 0)]:
            self.fit.addItem(label, value)
        self.device = QtWidgets.QComboBox()
        self.device.addItem('TensorRT', 'tensorrt')
        self.device.addItem('CUDA', 'cuda')
        self.preload = self.button('应用并预热', self.start)
        self.release = self.button('释放模型', self.stop)
        settings.addWidget(QtWidgets.QLabel('姿态拟合'), 1, 0)
        settings.addWidget(self.fit, 1, 1)
        settings.addWidget(QtWidgets.QLabel('重建后端'), 1, 2)
        settings.addWidget(self.device, 1, 3)
        settings.addWidget(self.preload, 1, 4)
        settings.addWidget(self.release, 1, 5)
        self.model_status = QtWidgets.QLabel('模型未加载', objectName='muted', wordWrap=True)
        settings.addWidget(self.model_status, 2, 0, 1, 6)
        layout.addWidget(profile)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        layout.addWidget(split, 1)
        left, right = QtWidgets.QFrame(objectName='card'), QtWidgets.QFrame(objectName='card')
        split.addWidget(left)
        split.addWidget(right)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 6)
        inputs, outputs = QtWidgets.QVBoxLayout(left), QtWidgets.QVBoxLayout(right)
        inputs.addWidget(QtWidgets.QLabel('01  输入图片 / 相机'))
        self.source_label = QtWidgets.QLabel('尚未选择图片', objectName='muted', wordWrap=True)
        inputs.addWidget(self.source_label)
        self.canvas = canvas_factory()
        self.canvas.setAcceptDrops(True)
        self.canvas.fileDropped.connect(self.load_image)
        inputs.addWidget(self.canvas, 1)
        self.camera_select = QtWidgets.QComboBox()
        combo = host.camera_backend
        for i in range(combo.count()):
            self.camera_select.addItem(combo.itemText(i), combo.itemData(i))
        self.camera_select.setCurrentIndex(combo.currentIndex())
        self.camera_select.currentIndexChanged.connect(combo.setCurrentIndex)
        combo.currentIndexChanged.connect(self.camera_select.setCurrentIndex)
        inputs.addWidget(self.camera_select)
        self.camera_open = self.button('打开相机', host.open_camera)
        self.camera_close = self.button('关闭相机', host.close_camera)
        camera_buttons = QtWidgets.QHBoxLayout()
        camera_buttons.addWidget(self.camera_open)
        camera_buttons.addWidget(self.camera_close)
        inputs.addLayout(camera_buttons)
        self.delay = QtWidgets.QSpinBox(minimum=0, maximum=30, value=5, suffix=' 秒')
        self.photo_btn = self.button('倒计时拍照并重建', self.start_countdown)
        photo_buttons = QtWidgets.QHBoxLayout()
        photo_buttons.addWidget(self.delay)
        photo_buttons.addWidget(self.photo_btn, 1)
        inputs.addLayout(photo_buttons)
        self.intrinsics = QtWidgets.QCheckBox('使用相机标定焦距')
        self.intrinsics.setChecked(True)
        self.intrinsics.setToolTip('使用照片或相机元数据中的 fx、fy；InstantHMR 以图像中心为主点')
        inputs.addWidget(self.intrinsics)
        self.live_btn = self.button('开始连续推理', self.toggle_stream)
        self.run_btn = self.button('重建当前图片', self.reconstruct)
        inputs.addWidget(self.live_btn)
        inputs.addWidget(self.run_btn)

        filter_box = QtWidgets.QGroupBox('连续推理滤波')
        filter_layout = QtWidgets.QGridLayout(filter_box)
        self.one_euro = QtWidgets.QCheckBox('启用 One Euro')
        self.one_euro.setChecked(True)
        self.one_euro.setToolTip('平滑实时网格和相机平移，可在推理过程中开关对照')
        filter_layout.addWidget(self.one_euro, 0, 0, 1, 3)
        self.filter_params = []
        for column, (label, default, lower, upper, tip) in enumerate((
            ('最小截止 Hz', 1.5, 0.01, 30, '调低可以减少静止时的抖动，但会增加动作滞后'),
            ('速度响应 β', 5, 0, 100, '调高可以让快速动作跟得更紧'),
            ('导数截止 Hz', 1, 0.01, 30, '控制速度估计的平滑程度'),
        )):
            spin = QtWidgets.QDoubleSpinBox(minimum=lower, maximum=upper, value=default,
                                           decimals=2, singleStep=0.1, keyboardTracking=False)
            spin.setToolTip(tip)
            spin.valueChanged.connect(self.update_filter)
            filter_layout.addWidget(QtWidgets.QLabel(label), 1, column)
            filter_layout.addWidget(spin, 2, column)
            self.filter_params.append(spin)
        outputs.addWidget(filter_box)
        self.one_euro.toggled.connect(self.update_filter)
        self.update_filter()

        outputs.addWidget(QtWidgets.QLabel('02  重建结果'))
        self.views = QtWidgets.QTabWidget()
        self.viewer = viewer_factory()
        self.overlay = OverlayView(self)
        self.overlay.renderFailed.connect(self.status_for_render_error)
        self.views.addTab(self.viewer, '3D 预览')
        self.views.addTab(self.overlay, '彩色叠加')
        self.views.currentChanged.connect(self.refresh_view)
        outputs.addWidget(self.views, 1)
        views = QtWidgets.QHBoxLayout()
        for name, angle in [('正面', -90), ('侧面', 0), ('背面', 90)]:
            views.addWidget(self.button(name, lambda value=angle: self.viewer.preset(value)))
        views.addWidget(self.button('重置视角', self.viewer.reset_view))
        self.export = self.button('另存网格 PLY…', self.export_mesh)
        views.addStretch()
        views.addWidget(self.export)
        outputs.addLayout(views)
        self.result_label = QtWidgets.QLabel('等待重建', objectName='muted', wordWrap=True)
        outputs.addWidget(self.result_label)
        self.status = QtWidgets.QLabel('预热模型后，可以重建图片或启动相机连续推理。', wordWrap=True)
        layout.addWidget(self.status)
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log.document().setMaximumBlockCount(120)
        self.log.setMaximumHeight(110)
        self.log.hide()
        layout.addWidget(self.log)

        host.camera.frame.connect(self.camera_frame)
        host.camera.stopped.connect(self.camera_stopped)
        self.refresh()

    def button(self, title, slot):
        button = QtWidgets.QPushButton(title)
        button.clicked.connect(lambda: slot())
        return button

    @property
    def active(self):
        return self.state != 'off'

    def refresh(self):
        host = self.host
        ready = self.state == 'ready' and self.pending is None
        camera = host.camera.active
        own_live = self.streaming or self.deadline is not None
        shared_busy = (host.inference_busy or getattr(host.hand.live, 'running', False)
                       or host.camera_state in ('countdown', 'stopping'))
        preview = host.camera_state == 'preview' and not shared_busy
        self.preload.setEnabled(self.state == 'off')
        self.release.setEnabled(self.state in ('loading', 'ready'))
        self.device.setEnabled(self.state == 'off')
        self.fit.setEnabled(self.state == 'off')
        can_select = not own_live and self.pending is None and not camera
        self.demo_btn.setEnabled(can_select and self.sample.is_file())
        self.open_btn.setEnabled(can_select)
        self.canvas.selection_enabled = can_select
        self.camera_select.setEnabled(host.camera_backend.isEnabled() and not own_live)
        self.camera_open.setEnabled(not own_live and self.pending is None and host.camera_btn.isEnabled())
        self.camera_close.setEnabled(camera and host.camera_state != 'stopping')
        self.delay.setEnabled(not own_live)
        self.intrinsics.setEnabled(not own_live and self.pending is None)
        self.photo_btn.setText('取消拍照' if self.deadline is not None else '倒计时拍照并重建')
        self.photo_btn.setEnabled(self.deadline is not None or (ready and preview and not self.streaming))
        self.live_btn.setText('停止连续推理' if self.streaming else '开始连续推理')
        self.live_btn.setEnabled(self.streaming or (ready and preview and self.deadline is None))
        self.run_btn.setEnabled(ready and not camera and self.source is not None and not own_live)
        self.export.setEnabled(self.result is not None and not self.streaming)

    def start(self):
        host = self.host
        if self.state != 'off':
            return
        if getattr(host, 'fab', None) and host.fab.active:
            self.status.setText('请先在 FAB 页释放模型。')
            return
        if host.model_state != 'off' or host.hand.active or host.sam3_blocks_models() or host.rgbd.batch.active:
            self.status.setText('请先释放 SAM 3D / 手部模型，或结束 SAM3 分割与批处理。')
            return
        fit = self.fit.currentData()
        missing = missing_resources(fit)
        if missing:
            self.status.setText('缺少 InstantHMR 资源，请检查 Data 挂载和路径配置。')
            self.log.setPlainText('\n'.join(map(str, missing)))
            self.log.show()
            return
        self.buffer = b''
        self.log.clear()
        self.log.hide()
        self.state = 'loading'
        self.model_status.setText('正在加载和预热…')
        self.temp = tempfile.TemporaryDirectory(prefix='studio-instant-')
        self.process.setWorkingDirectory(str(ROOT))
        self.process.start('python3', [str(ROOT/'studio_paths.py'), '--launch', 'instanthmr',
                                       '--fit', str(fit), '--device', self.device.currentData()])
        host.update_camera_controls()

    def stop(self):
        self.end_stream()
        self.cancel_countdown()
        if self.state in ('off', 'stopping'):
            return
        self.state = 'stopping'
        self.model_status.setText('正在释放模型…')
        self.process.terminate()
        self.kill_timer.start()
        self.host.update_camera_controls()

    def timeout(self):
        self.status.setText('推理响应超时，正在释放模型。')
        self.stop()

    def choose_image(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, '选择人体图片', str(Path.home()), '图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)')
        if filename:
            self.load_image(filename)

    def load_image(self, filename):
        if self.host.camera.active or self.pending or self.streaming:
            return
        reader = QtGui.QImageReader(str(filename))
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            self.status.setText('无法读取这张图片。')
            return
        self.metadata = None
        sidecar = Path(filename).with_name('camera.json')
        if sidecar.is_file():
            try:
                metadata = json.loads(sidecar.read_text())
                if not isinstance(metadata, dict):
                    raise ValueError('camera.json 应为一个对象')
                self.metadata = metadata
                self.status.setText('图片已就绪，已读取照片标定。')
            except (OSError, ValueError) as exc:
                self.status.setText(f'无法读取照片标定，将使用默认焦距。{exc}')
        else:
            self.status.setText('图片已就绪。')
        self.set_source(Path(filename), image)
        self.refresh()

    def set_source(self, filename, image):
        self.source = filename
        self.source_image = image
        self.source_label.setText(filename.name)
        self.canvas.set_image(image)
        self.clear_result()

    def clear_result(self):
        self.result = self.result_dir = None
        self.filtered_geometry = None
        if self.mesh_filter is not None:
            self.mesh_filter.reset()
        self.viewer.clear_mesh()
        self.viewer.stream_anchor = None
        self.overlay.clear_frame()
        self.result_label.setText('等待重建')

    def reconstruct(self):
        if self.state == 'ready' and self.pending is None and self.source:
            self.submit(self.source_image, self.metadata, filename=self.source)

    def start_countdown(self):
        if self.deadline is not None:
            self.cancel_countdown()
            self.status.setText('已取消拍照。')
            return
        self.deadline = time.monotonic()+self.delay.value()
        self.countdown.start()
        self.countdown_tick()
        self.refresh()

    def cancel_countdown(self):
        self.deadline = None
        self.countdown.stop()
        self.canvas.overlay = ''
        self.canvas.update()
        self.refresh()

    def countdown_tick(self):
        remaining = max(0, math.ceil(self.deadline-time.monotonic()))
        self.canvas.overlay = str(remaining) if remaining else '…'
        self.canvas.update()
        self.status.setText(f'请摆好姿势 · {remaining} 秒后拍照' if remaining else '等待倒计时后的下一帧…')

    def toggle_stream(self):
        if self.streaming:
            self.end_stream('连续推理已停止，保留最后的结果。')
            return
        self.clear_result()
        self.streaming = True
        self.last_index = None
        self.status.setText('等待最新相机帧…')
        self.host.update_camera_controls()

    def end_stream(self, message=None):
        if not self.streaming:
            return
        self.streaming = False
        if self.mesh_filter is not None:
            self.mesh_filter.reset()
        self.viewer.stream_anchor = None
        if message:
            self.status.setText(message)
        self.host.update_camera_controls()

    def tab_changed(self, selected):
        if not selected:
            self.cancel_countdown()
            self.end_stream('已离开 InstantHMR 页，连续推理已停止。')
        self.refresh()

    def camera_stopped(self):
        self.cancel_countdown()
        self.end_stream('相机已关闭。')
        if self.source is not None:
            self.canvas.set_image(self.source_image)
            self.source_label.setText(self.source.name)
        self.refresh()

    def camera_frame(self, image):
        if not self.isVisible() or self.host.camera_state != 'preview':
            return
        if self.source_label.text() != '相机实时预览 · 请让头脚完整入画':
            self.source_label.setText('相机实时预览 · 请让头脚完整入画')
        self.canvas.set_preview(image)
        frame = self.host.camera.latest_frame
        if not frame or self.pending or frame['index'] == self.last_index:
            return
        if self.deadline is not None and frame['gui_receive_monotonic'] >= self.deadline:
            self.cancel_countdown()
            self.capture(image)
        elif self.streaming:
            self.last_index = frame['index']
            self.submit(image, self.host.capture_metadata, frame=frame)

    def capture(self, image):
        folder = self.new_output()
        try:
            folder.mkdir(parents=True)
            filename = folder/'input.jpg'
            if not image.save(str(filename), 'JPG', 95):
                raise OSError('相机照片保存失败')
            self.metadata = self.host.capture_metadata
            if self.metadata:
                (folder/'camera.json').write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2))
            self.set_source(filename, image)
            self.submit(image, self.metadata, filename=filename, directory=folder)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            self.refresh()

    def new_output(self):
        return ROOT/'outputs/instant-reconstruction'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')

    def submit(self, image, metadata, *, filename=None, directory=None, frame=None):
        if self.state != 'ready' or self.pending is not None:
            return
        try:
            k, origin = select_camera_intrinsics(self.intrinsics.isChecked() and metadata is not None,
                                                 image.width(), image.height(), metadata)
            label = origin['label'] if k else '默认估计焦距'
            command = dict(type='stream' if frame else 'image', job=uuid.uuid4().hex,
                           focal=math.sqrt(k['fx']*k['fy']) if k else None,
                           focal_source=label)
            if frame:
                directory = Path(self.temp.name)
                command.update(jpeg=frame['jpeg'])
            else:
                if directory is None:
                    directory = self.new_output()
                    directory.mkdir(parents=True)
                    copied = directory/('input'+filename.suffix.lower())
                    shutil.copyfile(filename, copied)
                    if metadata:
                        (directory/'camera.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
                    filename = copied
                command.update(image=str(filename))
            command['output'] = str(directory)
            self.pending = dict(job=command['job'], directory=directory, image=image, frame=frame)
            self.process.write((json.dumps(command)+'\n').encode())
            self.job_timer.start()
            if not frame:
                self.status.setText('正在检测人体并重建…')
            self.refresh()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.end_stream()
            self.status.setText(f'无法启动重建。{exc}')

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            if line.startswith(b'@@INSTANT '):
                try:
                    self.model_event(json.loads(line[len(b'@@INSTANT '):]))
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    self.pending = None
                    self.job_timer.stop()
                    self.end_stream()
                    self.status.setText(f'无法显示重建结果。{exc}')
                    self.refresh()
            elif line:
                self.log.appendPlainText(line.decode(errors='replace'))

    def model_event(self, event):
        kind = event['type']
        if self.state == 'stopping':
            return
        if kind == 'stage':
            self.model_status.setText(event['message'])
        elif kind == 'ready':
            self.state = 'ready'
            self.model_status.setText(f"已就绪 · fit {event['fit']} · {event['size']} × {event['size']} · {self.device.currentText()}")
            self.host.update_camera_controls()
        elif kind == 'fatal':
            self.status.setText(event['message'])
            self.log.appendPlainText(event['message'])
            self.log.show()
        elif self.pending is not None and event.get('job') == self.pending['job']:
            request, self.pending = self.pending, None
            self.job_timer.stop()
            if request['frame'] and not self.streaming:
                self.refresh()
                return
            if kind == 'empty':
                self.clear_result()
                self.overlay.clear_frame(request['image'])
                self.result_label.setText(f"未检测到人体 · YOLO {event['detector_ms']:.1f} ms")
                self.status.setText('请让人体完整入画。')
            elif kind == 'error':
                self.end_stream()
                self.status.setText(f"重建失败。{event['message']}")
            elif kind == 'result':
                with np.load(request['directory']/'person_00.npz', allow_pickle=False) as data:
                    arrays = dict(data)
                self.result = (request['image'], arrays, event['report'])
                self.result_dir = None if request['frame'] else request['directory']
                self.filtered_geometry = None
                frame = request['frame']
                if frame and self.mesh_filter is not None:
                    started = time.perf_counter()
                    stamp = frame.get('received_monotonic', frame['gui_receive_monotonic'])
                    self.filtered_geometry = self.mesh_filter(arrays['pred_vertices'], arrays['pred_cam_t'], stamp)
                    filter_ms = (time.perf_counter()-started)*1000
                self.refresh_view()
                timing = event['report']
                label = (f"检测 {timing['detector_ms']:.1f} ms · 重建 {timing['hmr_ms']:.1f} ms"
                         f" · 工作进程 {timing['worker_ms']:.1f} ms")
                if frame:
                    age = (time.monotonic()-frame['gui_receive_monotonic'])*1000
                    label += f' · GUI 收帧到结果 {age:.0f} ms'
                    if self.filtered_geometry is not None:
                        label += f' · One Euro {filter_ms:.2f} ms'
                self.result_label.setText(label)
                self.status.setText(timing['focal_source'])
            self.refresh()

    def status_for_render_error(self, error):
        self.status.setText(f'彩色叠加渲染失败。{error}')

    def update_filter(self):
        enabled = self.one_euro.isChecked()
        for spin in self.filter_params:
            spin.setEnabled(enabled)
        self.mesh_filter = InstantMeshFilter(*(spin.value() for spin in self.filter_params)) if enabled else None

    def displayed_geometry(self, arrays):
        if self.filtered_geometry is not None:
            return self.filtered_geometry
        return arrays['pred_vertices'], arrays['pred_cam_t']

    def refresh_view(self):
        if self.result is None:
            return
        image, data, report = self.result
        vertices, translation = self.displayed_geometry(data)
        if self.views.currentWidget() is self.viewer:
            self.viewer.set_mesh(vertices, data['faces'], continuous=self.streaming)
        else:
            self.overlay.set_frame(image, vertices, translation, data['faces'], report['matrix'], 0)

    def export_mesh(self):
        if self.result is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, '另存人体网格', str(Path.home()/'InstantHMR.ply'), 'PLY 网格 (*.ply)')
        if path:
            data = self.result[1]
            try:
                filename = Path(path)
                if filename.suffix.lower() != '.ply':
                    filename = filename.with_suffix('.ply')
                vertices, translation = self.displayed_geometry(data)
                write_ply(filename, vertices + translation, faces=data['faces'])
                self.status.setText(f'网格已保存到 {filename}')
            except OSError as exc:
                self.status.setText(f'保存失败。{exc}')

    def process_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.status.setText(self.process.errorString())
            self.finished(1, QtCore.QProcess.NormalExit)

    def finished(self, code, _status):
        self.read_output()
        expected = self.state == 'stopping'
        self.state = 'off'
        self.pending = None
        self.kill_timer.stop()
        self.job_timer.stop()
        self.end_stream()
        self.cancel_countdown()
        self.model_status.setText('模型已释放' if expected else '模型进程已退出')
        if code != 0 and not expected:
            self.log.show()
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None
        if not self.closing:
            self.host.update_camera_controls()

    def shutdown(self):
        self.closing = True
        self.stop()
        if self.process.state() != QtCore.QProcess.NotRunning and not self.process.waitForFinished(2000):
            self.process.kill()
            self.process.waitForFinished(2000)
        self.overlay.release()
