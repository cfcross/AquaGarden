"""可解释的候选规则；不诊断疾病、不推断翻肚、不将丢检视为静止。"""
import math


class TimeRules:
    def __init__(self, config):
        self.config = config
        for name in ('window_s', 'low_speed_widths_per_s', 'immobility_s', 'turn_deg_per_s', 'surface_dwell_s'):
            if not math.isfinite(config[name]) or config[name] <= 0:
                raise ValueError(f'{name} 必须大于0')
        if not 0 < config['turn_window_fraction'] <= 1:
            raise ValueError('turn_window_fraction 必须在(0,1]')
        roi = config.get('surface_roi')
        if roi is not None:
            if not config.get('side_view') or len(roi) != 4 or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
                raise ValueError('水面规则必须显式设置侧视条件和有效的归一化水面区域')
        self.active = {}
        self.surface_since = {}

    def update(self, features, time_s):
        conditions, closed = {}, []
        seen = {(r['id'], r['segment']) for r in features}
        for row in features:
            key = row['id'], row['segment']
            flags = []
            if row['low_speed_duration_s'] >= self.config['immobility_s']:
                flags.append(('长时间低活动候选', time_s - row['low_speed_duration_s']))
            turns = row['window_turns_deg_per_s']
            fraction = sum(t > self.config['turn_deg_per_s'] for t in turns) / max(len(turns), 1)
            if row['continuous_s'] >= self.config['window_s'] and turns and fraction >= self.config['turn_window_fraction']:
                flags.append(('频繁转向候选', max(0.0, time_s - self.config['window_s'])))
            roi = self.config.get('surface_roi')
            inside = roi is not None and roi[0] <= row['x_norm'] <= roi[2] and roi[1] <= row['y_norm'] <= roi[3]
            if inside:
                self.surface_since.setdefault(key, time_s)
                if time_s - self.surface_since[key] >= self.config['surface_dwell_s']:
                    flags.append(('水面区域持续停留候选', self.surface_since[key]))
            else:
                self.surface_since.pop(key, None)
            row['candidate_types'] = [name for name, _ in flags]
            for name, onset in flags:
                conditions[(key, name)] = onset
        self.surface_since = {k: v for k, v in self.surface_since.items() if k in seen}
        for key in list(self.active):
            if key not in conditions:
                event = self.active.pop(key)
                event['end_reason'] = 'track_interrupted' if key[0] not in seen else 'condition_cleared'
                closed.append(event)
        for key, onset in conditions.items():
            if key not in self.active:
                self.active[key] = {'id': key[0][0], 'segment': key[0][1], 'type': key[1],
                                    'start_s': onset, 'detected_at_s': time_s, 'end_s': time_s,
                                    'meaning': '规则候选，尚未证明是真实异常或疾病'}
            self.active[key]['end_s'] = time_s
        return closed

    def finish(self):
        events = []
        for event in self.active.values():
            event['end_reason'] = 'stream_ended_while_active'
            events.append(event)
        self.active.clear()
        return events
