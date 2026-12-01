# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 hanzibo and contributors.
"""Construct all Studio tabs without GPU/model loading; isolate user settings."""
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'gui'),str(ROOT)]
from PyQt5 import QtCore
from app import MainWindow,create_application

with tempfile.TemporaryDirectory() as folder:
    QtCore.QSettings.setPath(QtCore.QSettings.NativeFormat,QtCore.QSettings.UserScope,folder)
    app=create_application();w=MainWindow()
    assert w.workspace_tabs.count()==9
    titles = [w.workspace_tabs.tabText(i) for i in range(w.workspace_tabs.count())]
    assert titles[:3] == ['SAM 3D 重建', 'InstantHMR', 'FAB 重建']
    assert titles[-1]=='手部实验'
    assert w.hand.state=='off'
    assert w.hand.tabs.count()==6 and w.hand.tabs.tabText(5)=='⑥ 相机实时'
    assert not w.hand.live.running and not w.hand.live.start.isEnabled()
    assert '数据管理' in titles and '视频重建' in titles
    assert w.fab.options() == ('fab-s', 'auto', True, False, 640, .25, 1, 3)
    assert not w.fab.advanced.isChecked()
    assert not w.fab.one_euro.isChecked() and w.fab.mesh_filter is None
    assert not w.fab.filter_details.isChecked()
    assert [spin.value() for _, spin in w.fab.filter_params] == [1.5, 5., 1.]
    assert w.fab.state == 'off' and not w.fab.run_btn.isEnabled()
    assert w.model_state=='off'
    assert w.process.state()==QtCore.QProcess.NotRunning
    w.close();app.processEvents()
    print('GUI_STARTUP_OK: nine tabs; no model or camera started')
