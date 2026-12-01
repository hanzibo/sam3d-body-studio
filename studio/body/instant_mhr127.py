# SPDX-License-Identifier: GPL-3.0-only
"""Extract the native FK branch of the deployed InstantHMR MHR body graph."""

import hashlib

import numpy as np

FORMAT = 'instanthmr-mhr127-camera-v1'
BODY_SHA256 = 'eca2224d724f91b9e4f4bd7c86f6eafc74ab59ff0494bfb462e375cd04dac0fb'
_CAMERA_AXES = np.array([1, -1, -1], dtype=np.float32)
_FK_OUTPUT = '/Where_3_output_0'


class MHR127:
    def __init__(self, body_path):
        import onnx
        import onnxruntime as ort
        from scipy.spatial.transform import Rotation

        # Internal tensor names and rig node ordering belong to this exact export.
        with body_path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != BODY_SHA256:
                raise ValueError('MHR127 不支持当前 mhr-body.onnx 版本')
        model = onnx.load(body_path)
        model.graph.value_info.append(
            onnx.helper.make_tensor_value_info(_FK_OUTPUT, onnx.TensorProto.FLOAT, ['batch', 127, 8])
        )
        fk = onnx.utils.Extractor(model).extract_model(['mhr_params'], [_FK_OUTPUT])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(fk.SerializeToString(), options, providers=['CPUExecutionProvider'])
        self.rotation = Rotation

    def __call__(self, mhr_params):
        params = np.asarray(mhr_params, dtype=np.float32)
        if params.shape != (204,) or not np.isfinite(params).all():
            raise ValueError('MHR127 需要 204 个有限 MHR 参数')
        state = self.session.run([_FK_OUTPUT], {'mhr_params': params[None]})[0]
        if state.shape != (1, 127, 8) or not np.isfinite(state).all():
            raise ValueError('MHR127 正向运动学返回无效数据')
        joints = state[0, :, :3] * (_CAMERA_AXES * 0.01)
        # Change the world basis and keep each joint's original local basis.
        rotations = self.rotation.from_quat(state[0, :, 3:7]).as_matrix().astype(np.float32)
        return dict(pred_joint_coords=joints, pred_global_rots=rotations * _CAMERA_AXES[None, :, None])
