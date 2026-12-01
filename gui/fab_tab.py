# SPDX-License-Identifier: GPL-3.0-only
"""FAB workspace with a dedicated model process and shared camera preview."""
from datetime import datetime
import json
import math
from pathlib import Path
import tempfile
import time
import uuid

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from overlay_view import OverlayView
from studio.body.fab_temporal import FabMeshFilter
from studio.cameras.gui_camera import select_camera_intrinsics
from studio.rgbd.rgbd_geometry import write_ply
from studio_paths import ROOT, path


class FabTab(QtWidgets.QWidget):
    PROFILES = {
        '实时优先 · FAB-S': ('fab-s', 'auto', True, False, 640, .25, 1, 3),
        '精度优先 · FAB-L': ('fab-l', 'auto', True, False, 640, .25, 1, 3),
        '快速启动 · FAB-S Eager': ('fab-s', 'eager', True, False, 640, .25, 1, 3),
    }

    def __init__(self, host, canvas_factory, viewer_factory):
        super().__init__()
        self.host = host
        self.state = 'off'
        self.pending = self.source = self.metadata = self.temp = self.result = self.result_dir = None
        self.mesh_filter = self.filtered_vertices = None
        self.deadline = None
        self.streaming = self.closing = False
        self.last_index = None
        self.faces_cache = {}
        self.last_preview_monotonic = 0.0
        self.buffer = b''
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.watchdog = QtCore.QTimer(self, singleShot=True)
        self.watchdog.timeout.connect(self.timeout)
        self.kill_timer = QtCore.QTimer(self, singleShot=True, interval=2500)
        self.kill_timer.timeout.connect(self.process.kill)
        self.countdown = QtCore.QTimer(self, interval=100)
        self.countdown.timeout.connect(self.countdown_tick)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(14)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(QtWidgets.QLabel('FAB 人体重建', objectName='title'))
        header.addStretch()
        self.demo = self.button('载入示例', lambda: self.load_image(self.demo_path))
        self.open_image = self.button('选择图片…', self.choose_image)
        header.addWidget(self.demo)
        header.addWidget(self.open_image)
        layout.addLayout(header)

        self.settings_card = QtWidgets.QFrame(objectName='card')
        settings = QtWidgets.QGridLayout(self.settings_card)
        self.preset = QtWidgets.QComboBox()
        self.preset.addItems((*self.PROFILES, '自定义'))
        self.model = self.combo(('FAB-S · ViT-S+', 'fab-s'), ('FAB-L · ViT-L', 'fab-l'))
        self.backend = self.combo(('自动加速 · TensorRT / 编译', 'auto'),
                                  ('人体网络仅用 PyTorch 编译', 'compiled'), ('PyTorch Eager', 'eager'))
        self.fit = QtWidgets.QCheckBox('拟合 SMPL 网格')
        self.fit.setToolTip('启用 FAB 的点到 SMPL 拟合。关闭后直接预览与导出 MHR 网格。')
        self.maps = QtWidgets.QCheckBox('输出身体部位 / 掩码')
        self.maps.setToolTip('在输出数据中保留模型提供的部位和掩码图。需要额外计算和传输。')
        settings.addWidget(QtWidgets.QLabel('启动方案'), 0, 0)
        settings.addWidget(self.preset, 0, 1, 1, 4)
        settings.addWidget(self.button('恢复默认', lambda: self.apply_profile(next(iter(self.PROFILES)))), 0, 5)
        settings.addWidget(QtWidgets.QLabel('人体模型'), 1, 0)
        settings.addWidget(self.model, 1, 1)
        settings.addWidget(QtWidgets.QLabel('执行后端'), 1, 2)
        settings.addWidget(self.backend, 1, 3)
        settings.addWidget(self.fit, 1, 4)
        settings.addWidget(self.maps, 1, 5)
        self.advanced = QtWidgets.QToolButton(text='高级设置', checkable=True)
        self.advanced.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.advanced.setArrowType(QtCore.Qt.RightArrow)
        settings.addWidget(self.advanced, 2, 0)
        advanced_panel = QtWidgets.QWidget()
        advanced = QtWidgets.QGridLayout(advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        self.det_size = self.combo(('640 · 默认', 640), ('960 · 远景小人', 960))
        self.det_size.setToolTip('960 可帮助检测远处人体，会强制使用 PyTorch 检测器。人体网络输入尺寸独立。')
        self.conf = QtWidgets.QDoubleSpinBox(minimum=.01, maximum=1, singleStep=.05, decimals=2)
        self.cap = QtWidgets.QSpinBox(minimum=1, maximum=4)
        self.cap.setToolTip('编译模式逐人复用单人图，人数增加会提高每帧耗时。')
        self.warmup = QtWidgets.QSpinBox(minimum=0, maximum=20)
        self.warmup.setToolTip('用自带单人图片预热检测器、人体模型和拟合。')
        controls = (('检测尺寸', self.det_size), ('检测置信度', self.conf),
                    ('最多人体', self.cap), ('预热次数', self.warmup))
        for column, (label, control) in enumerate(controls):
            advanced.addWidget(QtWidgets.QLabel(label), 0, 2*column)
            advanced.addWidget(control, 0, 2*column+1)
        settings.addWidget(advanced_panel, 3, 0, 1, 6)
        advanced_panel.hide()
        self.advanced.toggled.connect(advanced_panel.setVisible)
        self.advanced.toggled.connect(lambda opened: self.advanced.setArrowType(
            QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow))
        layout.addWidget(self.settings_card)
        self.config_widgets = (self.model, self.backend, self.fit, self.maps, self.det_size,
                               self.conf, self.cap, self.warmup)
        for widget in self.config_widgets:
            signal = (widget.currentIndexChanged if isinstance(widget, QtWidgets.QComboBox)
                      else widget.toggled if isinstance(widget, QtWidgets.QCheckBox) else widget.valueChanged)
            signal.connect(self.config_changed)
        self.preset.activated.connect(lambda: self.apply_profile(self.preset.currentText()))
        try:
            self.apply_options(json.loads(host.settings.value('fab/profile', 'null')))
        except (TypeError, ValueError):
            self.apply_profile(next(iter(self.PROFILES)))

        launch_row = QtWidgets.QHBoxLayout()
        self.preload = self.button('应用并预热', self.start)
        self.preload.setObjectName('primary')
        self.release = self.button('释放模型', self.stop)
        self.model_status = QtWidgets.QLabel('模型未加载', objectName='muted', wordWrap=True)
        launch_row.addWidget(self.preload)
        launch_row.addWidget(self.release)
        launch_row.addWidget(self.model_status, 1)
        layout.addLayout(launch_row)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        inputs, outputs = QtWidgets.QFrame(objectName='card'), QtWidgets.QFrame(objectName='card')
        split.addWidget(inputs)
        split.addWidget(outputs)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 6)
        split.setSizes([420, 900])
        left, right = QtWidgets.QVBoxLayout(inputs), QtWidgets.QVBoxLayout(outputs)
        left.addWidget(QtWidgets.QLabel('01  输入图片 / 相机'))
        self.source_label = QtWidgets.QLabel('选择图片或打开相机', objectName='muted', wordWrap=True)
        left.addWidget(self.source_label)
        self.canvas = canvas_factory()
        self.canvas.selectable = True
        self.canvas.setAcceptDrops(True)
        self.canvas.fileDropped.connect(self.load_image)
        left.addWidget(self.canvas, 1)
        self.clear_box = self.button('清除手动框', self.reset_box)
        self.canvas.bboxChanged.connect(self.refresh)
        self.intrinsics = QtWidgets.QCheckBox('使用标定内参')
        self.intrinsics.setChecked(True)
        self.intrinsics.setToolTip('读取当前相机或与图片同目录的 camera.json。无对应标定时使用 FAB 默认内参。')
        image_row = QtWidgets.QHBoxLayout()
        image_row.addWidget(self.intrinsics)
        image_row.addStretch()
        image_row.addWidget(self.clear_box)
        left.addLayout(image_row)
        self.run_btn = self.button('重建当前图片', self.reconstruct)
        self.run_btn.setObjectName('primary')
        left.addWidget(self.run_btn)
        self.camera_select = QtWidgets.QComboBox()
        source = host.camera_backend
        for index in range(source.count()):
            self.camera_select.addItem(source.itemText(index), source.itemData(index))
        self.camera_select.setCurrentIndex(source.currentIndex())
        self.camera_select.currentIndexChanged.connect(source.setCurrentIndex)
        source.currentIndexChanged.connect(self.camera_select.setCurrentIndex)
        left.addWidget(self.camera_select)
        self.camera_open = self.button('打开相机', host.open_camera)
        self.camera_close = self.button('关闭相机', host.close_camera)
        camera_row = QtWidgets.QHBoxLayout()
        camera_row.addWidget(self.camera_open)
        camera_row.addWidget(self.camera_close)
        left.addLayout(camera_row)
        photo_row = QtWidgets.QHBoxLayout()
        self.delay = QtWidgets.QSpinBox(minimum=0, maximum=30, value=5, suffix=' 秒')
        self.photo_btn = self.button('倒计时拍照并重建', self.start_countdown)
        photo_row.addWidget(self.delay)
        photo_row.addWidget(self.photo_btn, 1)
        left.addLayout(photo_row)
        self.live_btn = self.button('开始连续推理', self.toggle_stream)
        left.addWidget(self.live_btn)

        title_row = QtWidgets.QHBoxLayout()
        title_row.addWidget(QtWidgets.QLabel('02  重建结果'))
        title_row.addStretch()
        self.one_euro = QtWidgets.QCheckBox('One Euro')
        self.one_euro.setToolTip('平滑连续推理的网格位置和姿态。彩色叠加和 3D 预览共用滤波结果。')
        self.filter_details = QtWidgets.QToolButton(text='滤波参数', checkable=True)
        title_row.addWidget(self.one_euro)
        title_row.addWidget(self.filter_details)
        self.person = QtWidgets.QComboBox()
        self.person.setPlaceholderText('等待重建')
        self.person.currentIndexChanged.connect(self.refresh_view)
        title_row.addWidget(self.person)
        right.addLayout(title_row)
        self.add_filter_controls(right)
        self.viewer = viewer_factory()
        self.overlay = OverlayView(self)
        self.overlay.set_layers(True, False, False)
        self.overlay.renderFailed.connect(lambda error: self.status.setText(f'彩色叠加失败。{error}'))
        self.views = QtWidgets.QTabWidget()
        self.views.addTab(self.overlay, '彩色叠加')
        self.views.addTab(self.viewer, '3D 预览')
        self.views.currentChanged.connect(self.refresh_view)
        right.addWidget(self.views, 1)
        export_row = QtWidgets.QHBoxLayout()
        for name, angle in (('正面', -90), ('侧面', 0), ('背面', 90)):
            export_row.addWidget(self.button(name, lambda value=angle: self.viewer.preset(value)))
        export_row.addWidget(self.button('重置视角', self.reset_preview))
        export_row.addStretch()
        self.open_results = self.button('打开结果目录', self.open_result_directory)
        self.export = self.button('另存网格 PLY…', self.export_mesh)
        export_row.addWidget(self.open_results)
        export_row.addWidget(self.export)
        right.addLayout(export_row)
        self.result_label = QtWidgets.QLabel('等待重建', objectName='muted', wordWrap=True)
        right.addWidget(self.result_label)
        self.status = QtWidgets.QLabel('可以直接检测人体，也可以在输入图上拖动框选一人。', wordWrap=True)
        layout.addWidget(self.status)
        self.log = QtWidgets.QPlainTextEdit(readOnly=True, maximumHeight=105)
        self.log.document().setMaximumBlockCount(150)
        self.log.hide()
        layout.addWidget(self.log)
        host.camera.frame.connect(self.camera_frame)
        host.camera.stopped.connect(self.camera_stopped)
        self.update_filter()
        self.refresh()

    def add_filter_controls(self, layout):
        options = QtWidgets.QWidget()
        row = QtWidgets.QGridLayout(options)
        row.setContentsMargins(0, 0, 0, 0)
        self.filter_params = []
        for column, (key, label, default, lower, upper, tip) in enumerate((
            ('min_cutoff', '最小截止 Hz', 1.5, .01, 30., '调低可减少静止抖动，动作响应会变慢。'),
            ('beta', '速度响应 β', 5., 0., 100., '调高可让网格跟紧快速动作。'),
            ('d_cutoff', '导数截止 Hz', 1., .01, 30., '调低会让速度估计更平滑。'),
        )):
            try:
                value = self.host.settings.value(f'fab/one_euro/{key}', default, type=float)
            except TypeError:
                value = default
            spin = QtWidgets.QDoubleSpinBox(minimum=lower, maximum=upper, value=value,
                                           decimals=2, singleStep=.1, keyboardTracking=False)
            spin.setToolTip(tip)
            row.addWidget(QtWidgets.QLabel(label), 0, column)
            row.addWidget(spin, 1, column)
            self.filter_params.append((key, spin))
            spin.valueChanged.connect(self.update_filter)
        layout.addWidget(options)
        options.hide()
        self.filter_details.toggled.connect(options.setVisible)
        self.one_euro.setChecked(self.host.settings.value('fab/one_euro/enabled', False, type=bool))
        self.one_euro.toggled.connect(self.update_filter)

    def update_filter(self):
        enabled = self.one_euro.isChecked()
        self.host.settings.setValue('fab/one_euro/enabled', enabled)
        for key, spin in self.filter_params:
            self.host.settings.setValue(f'fab/one_euro/{key}', spin.value())
        self.mesh_filter = FabMeshFilter(*(spin.value() for _, spin in self.filter_params)) if enabled else None
        self.filtered_vertices = None
        self.refresh_view()

    def button(self, title, slot):
        button = QtWidgets.QPushButton(title)
        button.clicked.connect(lambda: slot())
        return button

    @staticmethod
    def combo(*options):
        box = QtWidgets.QComboBox()
        for label, value in options:
            box.addItem(label, value)
        return box

    @property
    def active(self):
        return self.state != 'off'

    @property
    def demo_path(self):
        return path('fab_repo')/'assets/demo/skater_seated.jpg'

    def options(self):
        return (self.model.currentData(), self.backend.currentData(), self.fit.isChecked(), self.maps.isChecked(),
                self.det_size.currentData(), self.conf.value(), self.cap.value(), self.warmup.value())

    def apply_options(self, values):
        if not isinstance(values, (tuple, list)) or len(values) != len(self.config_widgets):
            raise ValueError('配置不完整')
        blockers = [QtCore.QSignalBlocker(widget) for widget in self.config_widgets]
        for widget, value in zip(self.config_widgets, values):
            if isinstance(widget, QtWidgets.QComboBox):
                index = widget.findData(value)
                if index < 0:
                    raise ValueError('配置选项无效')
                widget.setCurrentIndex(index)
            elif isinstance(widget, QtWidgets.QCheckBox):
                widget.setChecked(value)
            else:
                widget.setValue(value)
        del blockers
        self.config_changed()

    def apply_profile(self, name):
        if name in self.PROFILES:
            self.apply_options(self.PROFILES[name])

    def config_changed(self):
        values = self.options()
        name = next((name for name, profile in self.PROFILES.items() if values == profile), '自定义')
        self.preset.setCurrentText(name)
        self.host.settings.setValue('fab/profile', json.dumps(values))

    def refresh(self):
        host = self.host
        camera = host.camera.active
        ready = self.state == 'ready' and self.pending is None
        own_live = self.streaming or self.deadline is not None
        select = not camera and self.pending is None and not own_live
        self.settings_card.setEnabled(not self.active)
        self.preload.setEnabled(not self.active)
        self.release.setEnabled(self.state in ('loading', 'ready'))
        self.demo.setEnabled(select and self.demo_path.is_file())
        self.open_image.setEnabled(select)
        self.canvas.selection_enabled = select
        self.clear_box.setEnabled(select and self.canvas.bbox is not None)
        self.run_btn.setEnabled(ready and select and self.source is not None)
        self.camera_select.setEnabled(host.camera_backend.isEnabled() and not own_live)
        self.camera_open.setEnabled(not own_live and self.pending is None and host.camera_btn.isEnabled())
        self.camera_close.setEnabled(camera and host.camera_state != 'stopping')
        self.intrinsics.setEnabled(not own_live and self.pending is None)
        self.delay.setEnabled(not own_live)
        self.photo_btn.setText('取消拍照' if self.deadline is not None else '倒计时拍照并重建')
        self.photo_btn.setEnabled(self.deadline is not None or (ready and host.camera_state == 'preview' and not own_live))
        self.live_btn.setText('停止连续推理' if self.streaming else '开始连续推理')
        self.live_btn.setEnabled(self.streaming or (ready and host.camera_state == 'preview' and not own_live))
        self.person.setEnabled(self.person.count() > 1)
        self.export.setEnabled(self.result is not None and not self.streaming)
        self.open_results.setEnabled(self.result_dir is not None)

    def start(self):
        h = self.host
        if self.active:
            return
        if h.model_state != 'off' or h.instant.active or h.hand.active or h.sam3_blocks_models() or h.rgbd.batch.active:
            self.status.setText('请先释放其它人体模型，或结束 SAM3 / 视频 / RGB-D 任务。')
            return
        if h.lab.client.device != 'cpu' and h.lab.client.process.state() != QtCore.QProcess.NotRunning:
            self.status.setText('请先在 MHR 实验室释放 GPU 模型。')
            return
        home = path('fab_home')
        model, backend, fit, maps, size, confidence, cap, warmup = self.options()
        teacher = path('fast_checkpoint_dir')
        required = [path('fast_python'), self.demo_path, teacher/'model_config.yaml', teacher/'assets/mhr_model.pt',
                    home/f'weights/{model}/model.pt', home/'weights/shared/detector.pt',
                    home/'g1/g1_29dof.urdf', home/'body_models/mhr/mhr2smpl_mapping.npz',
                    home/'body_models/smpl/J_regressor_h36m.npy', home/'body_models/smpl/SMPL_NEUTRAL.pkl']
        if fit:
            required.append(home/'weights/shared/smpl_fitter.pt')
        missing = [str(item) for item in required if not item.is_file()]
        if missing:
            self.status.setText('FAB 资源缺失，请检查 Data 盘挂载和部署路径。')
            self.log.setPlainText('\n'.join(missing))
            self.log.show()
            return
        try:
            shm = Path('/dev/shm')
            if shm.is_dir():
                try:
                    self.temp = tempfile.TemporaryDirectory(prefix='studio-fab-', dir=shm)
                except OSError:
                    self.temp = None
            else:
                self.temp = None
            if self.temp is None:
                temp_parent = home/'cache/tmp'
                temp_parent.mkdir(parents=True, exist_ok=True)
                self.temp = tempfile.TemporaryDirectory(prefix='studio-fab-', dir=temp_parent)
        except OSError as exc:
            self.status.setText(f'无法创建 FAB 工作目录。{exc}')
            return
        self.faces_cache.clear()
        self.buffer = b''
        self.log.clear()
        self.log.hide()
        self.state = 'loading'
        self.model_status.setText('正在启动 FAB…')
        args = ['--model', model, '--execution', backend, '--det-size', str(size), '--conf', str(confidence),
                '--max-people', str(cap), '--warmup', str(warmup), '--fit' if fit else '--no-fit']
        if maps:
            args.append('--maps')
        self.process.setWorkingDirectory(str(ROOT))
        self.process.start('python3', [str(ROOT/'studio_paths.py'), '--launch', 'fab', *args])
        self.watchdog.start(900000)
        h.update_camera_controls()

    def stop(self):
        self.end_camera_job()
        if self.state in ('off', 'stopping'):
            return
        self.state = 'stopping'
        self.model_status.setText('正在释放模型…')
        self.process.terminate()
        self.kill_timer.start()
        self.host.update_camera_controls()

    def timeout(self):
        self.status.setText('FAB 响应超时，正在释放模型。请查看日志。')
        self.log.show()
        self.stop()

    def choose_image(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, '选择人体图片', str(Path.home()), '图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)')
        if filename:
            self.load_image(filename)

    def load_image(self, filename):
        if self.host.camera.active or self.pending:
            return
        source = Path(filename)
        reader = QtGui.QImageReader(str(source))
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            self.status.setText('无法读取这张图片。')
            return
        self.metadata = None
        sidecar = source.with_name('camera.json')
        self.status.setText('图片已就绪。可拖动框选人体，也可自动检测。')
        if sidecar.is_file():
            try:
                metadata = json.loads(sidecar.read_text())
                if not isinstance(metadata, dict):
                    raise ValueError('camera.json 应为一个对象')
                self.metadata = metadata
            except (OSError, ValueError) as exc:
                self.status.setText(f'照片标定读取失败，将使用默认估计。{exc}')
        self.set_source(image, source.name)

    def set_source(self, image, label):
        self.source = image
        self.canvas.set_image(image)
        self.source_label.setText(label)
        self.clear_result(image)
        self.refresh()

    def reset_box(self):
        self.canvas.bbox = None
        self.canvas.update()
        self.refresh()

    def reconstruct(self):
        if self.source is not None:
            self.submit(self.source, self.metadata, box=self.canvas.bbox)

    def start_countdown(self):
        if self.deadline is not None:
            self.end_camera_job()
            self.status.setText('已取消拍照。')
            return
        self.deadline = time.monotonic() + self.delay.value()
        self.countdown.start()
        self.countdown_tick()
        self.refresh()

    def countdown_tick(self):
        if self.deadline is None:
            return
        remaining = max(0, math.ceil(self.deadline-time.monotonic()))
        self.canvas.overlay = str(remaining) if remaining else '…'
        self.canvas.update()
        self.status.setText(f'请摆好姿势 · {remaining} 秒后拍摄' if remaining else '等待最新帧…')

    def toggle_stream(self):
        if self.streaming:
            self.end_camera_job()
            self.status.setText('已停止连续推理。')
        else:
            self.streaming = True
            self.last_index = None
            self.clear_result()
            self.status.setText('等待相机帧…')
        self.refresh()

    def end_camera_job(self):
        self.countdown.stop()
        self.deadline = None
        self.streaming = False
        if self.mesh_filter is not None:
            self.mesh_filter.reset()
        self.canvas.overlay = ''
        self.canvas.update()
        self.viewer.stream_anchor = None
        self.refresh()

    def tab_changed(self, selected):
        if not selected:
            self.end_camera_job()

    def camera_stopped(self):
        self.end_camera_job()
        if self.source is not None:
            self.canvas.set_image(self.source)
            self.source_label.setText('最近载入或拍摄的图片')
        self.refresh()

    @staticmethod
    def _write_raw_rgb(image, target):
        rgb = image if image.format() == QtGui.QImage.Format_RGB888 else image.convertToFormat(QtGui.QImage.Format_RGB888)
        height, width = rgb.height(), rgb.width()
        stride = rgb.bytesPerLine()
        ptr = rgb.constBits()
        ptr.setsize(stride * height)
        if stride == width * 3:
            buf = memoryview(ptr)
        else:
            buf = np.ascontiguousarray(np.frombuffer(ptr, dtype=np.uint8).reshape(height, stride)[:, :width * 3])
        with open(target, 'wb') as handle:
            handle.write(buf)
        return [height, width, 3]

    def _load_faces(self, faces_path):
        faces = self.faces_cache.get(faces_path)
        if faces is None:
            faces = np.load(faces_path, allow_pickle=False)
            self.faces_cache[faces_path] = faces
        return faces

    def dispatch_latest_frame(self):
        if not self.streaming or self.pending is not None or not self.isVisible() or self.host.camera_state != 'preview':
            return
        frame = self.host.camera.latest_frame
        if not frame or frame['index'] == self.last_index:
            return
        image = frame.get('_image')
        if image is None or image.isNull():
            return
        self.last_index = frame['index']
        self.submit(image, self.host.capture_metadata, frame=frame)

    def camera_frame(self, image):
        if not self.isVisible() or self.host.camera_state != 'preview':
            return
        now = time.monotonic()
        if not self.streaming:
            self.canvas.set_preview(image)
            self.last_preview_monotonic = now
        else:
            # Throttle left preview repaints during streaming to avoid 60 Hz VSync contention with OverlayView/QProcess.
            interval = 0.20 if self.views.currentWidget() is self.overlay else 0.06
            if now - self.last_preview_monotonic >= interval:
                self.canvas.set_preview(image)
                self.last_preview_monotonic = now
        if self.source_label.text() != '实时相机 · 请让人体完整入画':
            self.source_label.setText('实时相机 · 请让人体完整入画')
        frame = self.host.camera.latest_frame
        if not frame or self.pending is not None or frame['index'] == self.last_index:
            return
        if self.deadline is not None and frame['gui_receive_monotonic'] >= self.deadline:
            self.end_camera_job()
            self.metadata = self.host.capture_metadata
            self.set_source(image, '相机照片')
            self.submit(image, self.metadata)
        elif self.streaming:
            self.last_index = frame['index']
            self.submit(image, self.host.capture_metadata, frame=frame)

    def submit(self, image, metadata, *, frame=None, box=None):
        if self.state != 'ready' or self.pending is not None:
            return
        try:
            t_prep0 = time.perf_counter()
            k, origin = select_camera_intrinsics(self.intrinsics.isChecked() and metadata is not None,
                                                image.width(), image.height(), metadata)
            matrix = [[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1]] if k else None
            label = origin['label'] if k else 'FAB 默认内参 · 焦距取图像对角线'
            job = uuid.uuid4().hex
            if frame:
                folder = Path(self.temp.name)
                raw_path = folder / 'input_rgb.bin'
                shape = self._write_raw_rgb(image, raw_path)
                payload = {'raw_rgb': str(raw_path), 'shape': shape, 'stream_format': 'npy_v1'}
            else:
                folder = path('fab_outputs')/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
                folder.mkdir(parents=True)
                filename = folder/'input.png'
                if not image.save(str(filename)):
                    raise OSError('图片保存失败')
                if metadata:
                    (folder/'camera.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
                payload = {'image': str(filename), 'boxes': [box] if box else None}
            command = dict(payload, job=job, output=str(folder), matrix=matrix)
            if self.process.write((json.dumps(command)+'\n').encode()) == -1:
                raise OSError('FAB 工作进程已退出')
            submitted_mono = time.monotonic()
            prep_ms = (time.perf_counter() - t_prep0) * 1000
            self.pending = (job, folder, image, frame, label, submitted_mono, prep_ms)
            self.watchdog.start(180000)
            if not frame:
                self.status.setText('正在重建…')
                self.refresh()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.end_camera_job()
            self.status.setText(f'无法启动重建。{exc}')

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            if line.startswith(b'@@FAB '):
                try:
                    self.handle_event(json.loads(line[6:]))
                except (KeyError, ValueError, TypeError, OSError) as exc:
                    self.pending = None
                    self.watchdog.stop()
                    self.end_camera_job()
                    self.status.setText(f'无法读取重建结果。{exc}')
            elif line:
                self.log.appendPlainText(line.decode(errors='replace'))

    def handle_event(self, event):
        kind = event['type']
        if self.state == 'stopping':
            return
        if kind == 'stage':
            self.model_status.setText(event['message'])
        elif kind == 'fatal':
            self.status.setText(event['message'])
            self.log.show()
        elif kind == 'ready':
            self.watchdog.stop()
            self.state = 'ready'
            body = 'TensorRT' if event['body'].endswith('.engine') else event['body']
            self.model_status.setText(f"已就绪 · 身体 {body} · 检测 {event['detector']} · {event['startup_ms']/1000:.1f} 秒")
            self.host.update_camera_controls()
        elif self.pending is not None and event.get('job') == self.pending[0]:
            event_recv_mono = time.monotonic()
            t_apply0 = time.perf_counter()
            _, folder, image, frame, label, submitted_mono, prep_ms = self.pending
            self.pending = None
            self.watchdog.stop()
            if frame and not self.streaming:
                self.refresh()
                return
            if kind == 'error':
                self.end_camera_job()
                self.status.setText(f"FAB 重建失败。{event['message']}")
                return
            if not event['people']:
                self.clear_result(image)
                self.status.setText('未检测到人体。可降低检测阈值或在照片上手动框选。')
                self.result_label.setText(f"检测 {event['inference_ms']:.1f} ms")
                self.result_label.setToolTip('')
            else:
                people = []
                mesh_filter = self.mesh_filter if frame else None
                if event.get('stream_format') == 'npy_v1':
                    faces_paths = event['faces_paths']
                    boxes = event.get('boxes') or []
                    for index in range(event['people']):
                        item = {
                            'vertices': np.load(folder/f'person_{index:02}_v.npy', allow_pickle=False),
                            'faces': self._load_faces(faces_paths[index]),
                        }
                        if mesh_filter is not None and index < len(boxes):
                            item['box'] = np.asarray(boxes[index], dtype=np.float32)
                        people.append(item)
                else:
                    keys = ('vertices', 'faces', 'box') if mesh_filter is not None else ('vertices', 'faces')
                    for index in range(event['people']):
                        with np.load(folder/f'person_{index:02}.npz', allow_pickle=False) as data:
                            people.append({key: data[key] for key in keys})
                if not frame and self.result_dir is not None:
                    self.viewer.stream_anchor = None
                self.result = (image, people, event)
                self.result_dir = None if frame else folder
                self.filtered_vertices = None
                if mesh_filter is not None:
                    stamp = frame.get('received_monotonic', frame['gui_receive_monotonic'])
                    geometry = (image.width(), image.height(), event['matrix'], event['mesh'])
                    self.filtered_vertices = mesh_filter(people, stamp, geometry)
                if self.person.count() != len(people):
                    with QtCore.QSignalBlocker(self.person):
                        self.person.clear()
                        self.person.addItems([f'人体 {i+1}' for i in range(len(people))])
                        self.person.setCurrentIndex(0)
                    self.person.setEnabled(self.person.count() > 1)
                self.refresh_view()
                gui_apply_ms = (time.perf_counter() - t_apply0) * 1000
                timing = f"{len(people)} 人 · {event['mesh']} · 推理 {event['inference_ms']:.1f} ms"
                if frame:
                    now = time.monotonic()
                    age = (now - frame['gui_receive_monotonic']) * 1000
                    timing += f' · GUI 收帧到结果 {age:.0f} ms'
                    send_q = max(0.0, (event.get('worker_receive_monotonic', submitted_mono) - submitted_mono) * 1000)
                    recv_q = max(0.0, (event_recv_mono - event.get('worker_finish_monotonic', event_recv_mono)) * 1000)
                    self.result_label.setToolTip(
                        '阶段耗时拆分（悬停查看）：\n'
                        f"提交准备（RGB 写入 shm）：{prep_ms:.1f} ms\n"
                        f"发送管道排队：{send_q:.1f} ms\n"
                        f"Worker 读帧：{event.get('read_ms', 0.0):.1f} ms\n"
                        f"模型推理 + 拟合：{event['inference_ms']:.1f} ms\n"
                        f"Worker 写网格：{event.get('save_ms', 0.0):.1f} ms\n"
                        f"结果回传排队：{recv_q:.1f} ms\n"
                        f"GUI 读网格 + 滤波 + 提交渲染：{gui_apply_ms:.1f} ms\n"
                        f"GUI 收帧到结果总计：{age:.1f} ms"
                    )
                else:
                    self.result_label.setToolTip('')
                self.result_label.setText(timing)
                if self.status.text() != label:
                    self.status.setText(label)
            if frame and self.streaming:
                QtCore.QTimer.singleShot(0, self.dispatch_latest_frame)
            else:
                self.refresh()

    def clear_result(self, image=None):
        self.result = self.result_dir = None
        self.filtered_vertices = None
        if self.mesh_filter is not None:
            self.mesh_filter.reset()
        self.person.clear()
        self.viewer.clear_mesh()
        self.viewer.stream_anchor = None
        self.overlay.clear_frame(image)
        self.result_label.setText('等待重建')

    def refresh_view(self):
        if self.result is None or self.person.currentIndex() < 0:
            return
        image, people, report = self.result
        index = self.person.currentIndex()
        person = people[index]
        vertices, faces = person['vertices'], person['faces']
        if self.filtered_vertices is not None:
            vertices = self.filtered_vertices[index]
        if self.views.currentWidget() is self.viewer:
            first = not self.streaming or self.viewer.stream_anchor is None
            if self.streaming:
                vertices = vertices - np.median(vertices, axis=0)
            self.viewer.set_mesh(vertices, faces, continuous=self.streaming)
            if first:
                self.fit_preview()
        else:
            self.overlay.set_frame(image, vertices, np.zeros(3), faces, report['matrix'], self.last_index)

    def fit_preview(self):
        # The wide FAB preview needs a little more distance to keep the feet in frame.
        self.viewer.setCameraPosition(distance=self.viewer.opts['distance'] * 1.25)

    def reset_preview(self):
        self.viewer.reset_view()
        self.fit_preview()

    def open_result_directory(self):
        if self.result_dir:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.result_dir)))

    def export_mesh(self):
        if self.result is None:
            return
        folder = self.result_dir or path('fab_outputs')
        name, _ = QtWidgets.QFileDialog.getSaveFileName(self, '另存人体网格', str(folder/'fab.ply'), 'PLY 网格 (*.ply)')
        if name:
            try:
                target = Path(name).with_suffix('.ply')
                person = self.result[1][self.person.currentIndex()]
                write_ply(target, person['vertices'], faces=person['faces'])
                self.status.setText(f'网格已保存到 {target}')
            except OSError as exc:
                self.status.setText(f'保存失败。{exc}')

    def process_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.status.setText(self.process.errorString())
            self.finished(1, QtCore.QProcess.NormalExit)

    def finished(self, code, _exit_status):
        self.read_output()
        expected = self.state == 'stopping'
        self.state = 'off'
        self.pending = None
        self.kill_timer.stop()
        self.watchdog.stop()
        self.end_camera_job()
        self.model_status.setText('模型已释放' if expected else 'FAB 进程已退出')
        if code != 0 and not expected:
            self.log.show()
        if self.temp:
            self.temp.cleanup()
            self.temp = None
        self.faces_cache.clear()
        if not self.closing:
            self.host.update_camera_controls()

    def shutdown(self):
        self.closing = True
        self.stop()
        if self.process.state() != QtCore.QProcess.NotRunning and not self.process.waitForFinished(2000):
            self.process.kill()
            self.process.waitForFinished(2000)
        self.overlay.release()
