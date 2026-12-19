"""仅处理方向二的标准轨迹；缺帧、失去目标和身份中断均切断连续性。"""
from collections import deque
import math
import numpy as np


class TrajectoryFeatures:
    def __init__(self, width, height, window_s=2.0, smoothing_s=0.17, min_speed=0.005):
        if width <= 0 or height <= 0 or window_s <= 0 or smoothing_s < 0:
            raise ValueError('图像尺寸、窗口必须有效')
        self.width, self.height = width, height
        self.window_s, self.smoothing_s, self.min_speed = window_s, smoothing_s, min_speed
        self.states = {}
        self.segments = {}
        self.last_frame, self.last_time = None, None

    def update(self, packet):
        frame, time_s = packet['frame_index'], float(packet['time_s'])
        if not math.isfinite(time_s) or (self.last_frame is not None and
                (frame <= self.last_frame or time_s <= self.last_time)):
            raise ValueError('帧号与时间戳必须严格递增，不能跨视频拼接')
        ids = [t['id'] for t in packet['tracks']]
        if len(set(ids)) != len(ids):
            raise ValueError('同一帧出现重复身份编号')
        output = []
        for track in packet['tracks']:
            identity = track['id']
            box = np.asarray(track['bbox_xyxy'], float)
            if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                raise ValueError('无效的目标边框')
            center = (box[:2] + box[2:]) / 2
            state = self.states.get(identity)
            if state is None or state['frame'] != frame - 1:
                segment = self.segments.get(identity, -1) + 1
                self.segments[identity] = segment
                state = {'positions': deque(), 'features': deque(), 'segment': segment,
                         'smooth': None, 'velocity': None, 'speed': None,
                         'low_duration': 0.0, 'since': time_s, 'time': time_s}
            state['positions'].append((time_s, center))
            while len(state['positions']) > 1 and state['positions'][0][0] < time_s - self.smoothing_s:
                state['positions'].popleft()
            smooth = np.mean([p for _, p in state['positions']], axis=0)
            dt = time_s - state['time']
            velocity, speed, angular = None, None, None
            if state['smooth'] is not None and dt > 0:
                velocity = (smooth - state['smooth']) / dt
                speed = float(np.linalg.norm(velocity) / self.width)
                if state['velocity'] is not None and speed >= self.min_speed and state['speed'] >= self.min_speed:
                    denominator = np.linalg.norm(velocity) * np.linalg.norm(state['velocity'])
                    cosine = np.clip(np.dot(velocity, state['velocity']) / max(denominator, 1e-9), -1, 1)
                    angular = float(np.degrees(np.arccos(cosine)) / dt)
                state['low_duration'] = state['low_duration'] + dt if speed < self.min_speed else 0.0
            else:
                state['low_duration'] = 0.0
            row = {'frame_index': frame, 'time_s': time_s, 'id': identity,
                   'segment': state['segment'], 'x_norm': float(smooth[0] / self.width),
                   'y_norm': float(smooth[1] / self.height), 'speed_widths_per_s': speed,
                   'turn_deg_per_s': angular, 'low_speed_duration_s': state['low_duration'],
                   'continuous_s': time_s - state['since']}
            state['features'].append(row)
            while state['features'] and state['features'][0]['time_s'] < time_s - self.window_s:
                state['features'].popleft()
            row['window_turns_deg_per_s'] = [r['turn_deg_per_s'] for r in state['features'] if r['turn_deg_per_s'] is not None]
            state.update(frame=frame, time=time_s, smooth=smooth, velocity=velocity, speed=speed)
            self.states[identity] = state
            output.append(row)
        self.states = {k: v for k, v in self.states.items() if k in ids}
        self.last_frame, self.last_time = frame, time_s
        return output
