# SPDX-License-Identifier: GPL-3.0-only
"""Request parsing and One Euro state for one active InstantHMR stream."""

from dataclasses import asdict, dataclass

from studio.core.one_euro import OneEuroFilter

MAX_GAP_S = 0.5
MIN_IOU = 0.3


@dataclass(frozen=True)
class Parameters:
    min_cutoff_hz: float
    beta: float
    d_cutoff_hz: float


DEFAULTS = {'pose': Parameters(12., .5, 1.), 'translation': Parameters(1.5, 5., 1.)}


def parse_parameters(value, name):
    if value is False:
        return None
    defaults = asdict(DEFAULTS[name])
    if not isinstance(value, dict) or value.keys() - defaults.keys():
        raise ValueError(f'one_euro.{name} 必须为 false 或参数对象')
    defaults.update(value)
    for key, raw in defaults.items():
        minimum = 0 if key == 'beta' else .001
        if type(raw) not in (float, int) or not minimum <= raw <= 1000:
            raise ValueError(f'one_euro.{name}.{key} 必须为 [{minimum}, 1000] 范围内的数值')
    return Parameters(**defaults)


@dataclass(frozen=True)
class StreamRequest:
    pose: Parameters | None
    translation: Parameters | None
    stream_id: str
    timestamp_s: float
    clock: str
    reset: bool

    @classmethod
    def parse(cls, command, received):
        config = command.get('one_euro', {})
        if not isinstance(config, dict) or config.keys() - DEFAULTS.keys():
            raise ValueError('one_euro 必须为包含 pose 和/或 translation 的对象')
        pose, translation = (parse_parameters(config.get(name, False), name) for name in DEFAULTS)
        if not (pose or translation):
            return None
        if command['type'] != 'stream':
            raise ValueError('One Euro 仅支持 stream 请求')
        stream_id = command.get('stream_id', 'default')
        if not isinstance(stream_id, str) or not 0 < len(stream_id) <= 128:
            raise ValueError('stream_id 必须为 1–128 字符的字符串')
        stamp = command.get('timestamp_s', received)
        if type(stamp) not in (float, int) or not 0 <= stamp <= 1e15:
            raise ValueError('timestamp_s 必须为有限的单调采集时间（秒）')
        reset = command.get('reset_one_euro', False)
        if not isinstance(reset, bool):
            raise ValueError('reset_one_euro 必须是 JSON 布尔值')
        clock = 'capture' if 'timestamp_s' in command else 'worker_monotonic'
        return cls(pose, translation, stream_id, float(stamp), clock, reset)


class StreamFilters:
    def __init__(self):
        self.reset('first_frame')

    def reset(self, reason):
        self.previous = None
        self.box = None
        self.camera_geometry = None
        self.pose = None
        self.translation = None
        self.reason = reason

    def prepare(self, request, box, camera_geometry):
        from instanthmr.smoothing import _OneEuro, _iou

        previous = self.previous
        reason = self.reason if previous is None else None
        if request.reset:
            reason = 'requested'
        elif previous is not None:
            dt = request.timestamp_s - previous.timestamp_s
            if request.stream_id != previous.stream_id or camera_geometry != self.camera_geometry:
                reason = 'stream_changed'
            elif request.clock != previous.clock:
                reason = 'clock_changed'
            elif (request.pose, request.translation) != (previous.pose, previous.translation):
                reason = 'configuration_changed'
            elif dt <= 0:
                reason = 'non_increasing_timestamp'
            elif dt > MAX_GAP_S:
                reason = 'gap'
            elif _iou(self.box, box) < MIN_IOU:
                reason = 'low_iou'
        if reason is not None:
            self.reset(reason)
            if request.pose:
                p = request.pose
                self.pose = _OneEuro(p.min_cutoff_hz, p.beta, p.d_cutoff_hz, angles=True)
            if request.translation:
                p = request.translation
                self.translation = OneEuroFilter(p.min_cutoff_hz, p.beta, p.d_cutoff_hz, vector_speed=True)

        self.previous = request
        self.box = box.copy()
        self.camera_geometry = camera_geometry
        return dict(
            pose=asdict(request.pose) if request.pose else False,
            translation=asdict(request.translation) if request.translation else False,
            stream_id=request.stream_id,
            timestamp_s=request.timestamp_s,
            timestamp_source=request.clock,
            reset_reason=reason,
        )

    def filter_pose(self, _boxes, mhr_params, timestamp):
        from instanthmr.smoothing import POSE

        # The worker sends one top-scoring person. The SDK applies this callback
        # before running the body graph and returning mhr_params for MHR127.
        result = mhr_params.copy()
        result[0, POSE] = self.pose(result[0, POSE], timestamp)
        return result
