"""迁移后的合成输入接口检查；不训练、不下载权重，不代表真实鱼缸性能。"""
from pathlib import Path
import ast
import copy
import json
import sys
ROOT = Path(__file__).resolve().parents[2]
for folder in ['01_植物异常检测', '02_鱼类识别与数量统计', '03_鱼类异常行为检测']:
    sys.path.insert(0, str(ROOT / folder / '算法代码'))
import numpy as np
from plant_pipeline import analyze_masks
from fish_pipeline import make_tracker, update_tracker, SCHEMA
from trajectory_features import TrajectoryFeatures
from behavior_rules import TimeRules
from behavior_pipeline import validate_metadata


def packet(frame, tracks, fps=10):
    return {'type': 'frame', 'frame_index': frame, 'time_s': frame / fps, 'tracks': tracks}


def check():
    checks = []
    for f in ROOT.rglob('*.py'):
        if not any(x in f.parts for x in ['临时整理工作区_20261103', '运行工作区']):
            ast.parse(f.read_text())
    checks.append('Python AST 语法检查')
    image = np.full((80, 100, 3), (0, 220, 255), np.uint8)
    masks = np.zeros((2, 80, 100), bool)
    masks[0, 10:50, 10:40] = True; masks[1, 10:50, 60:90] = True
    report, yellow, brown = analyze_masks(image, masks)
    assert len(report['leaves']) == 2 and report['union_candidate_ratio'] > .9
    assert not (yellow | brown)[~masks.any(0)].any()
    empty, _, _ = analyze_masks(image, np.zeros((0, 80, 100), bool))
    assert empty['union_candidate_ratio'] == 0
    checks.append('颜色输出局限于叶区；逐叶和空掩膜接口')
    config = json.loads((ROOT / '03_鱼类异常行为检测/规则配置/时间规则.json').read_text())
    tracker = make_tracker()
    extractor = TrajectoryFeatures(100, 80)
    rules = TimeRules(config)
    ids = set()
    for frame in range(20):
        tracks = update_tracker(tracker, [[20, 20, 35, 30, .9, 0]], image)
        ids.update(t['id'] for t in tracks)
        rules.update(extractor.update(packet(frame, tracks)), frame / 10)
    assert len(ids) == 1
    checks.append('实际 Ultralytics BoT-SORT＋合成检测框 → 标准轨迹 → 特征 → 规则')
    static = [{'id': 7, 'bbox_xyxy': [20, 20, 35, 30], 'confidence': .9, 'class_id': 0}]
    extractor = TrajectoryFeatures(100, 80); rules = TimeRules(config)
    events = []
    for frame in range(321):
        rows = extractor.update(packet(frame, static))
        events.extend(rules.update(rows, frame / 10))
    events.extend(rules.finish())
    assert len(events) == 1 and events[0]['detected_at_s'] >= 30
    checks.append('合成30秒低活动触发；首次无速度不误计时')
    extractor = TrajectoryFeatures(100, 80); rules = TimeRules(config); events = []
    for frame in range(321):
        rows = extractor.update(packet(frame, [] if frame == 160 else static))
        events.extend(rules.update(rows, frame / 10))
    assert not events and not rules.finish()
    checks.append('缺失目标切断计时，不跨缺失段累计静止')
    extractor = TrajectoryFeatures(100, 80)
    extractor.update(packet(0, static)); row = extractor.update(packet(3, static))[0]
    assert row['speed_widths_per_s'] is None and row['continuous_s'] == 0
    checks.append('缺帧重置速度和连续段')
    # 相同恒定运动在10/20 FPS下，经过时间平滑后的速度应一致。
    velocities = []
    for fps in [10, 20]:
        extractor = TrajectoryFeatures(100, 80)
        for frame in range(2 * fps + 1):
            x = frame / fps * 10
            tracks = [{'id': 1, 'bbox_xyxy': [x, 20, x + 10, 30]}]
            row = extractor.update(packet(frame, tracks, fps))[0]
        velocities.append(row['speed_widths_per_s'])
    assert np.allclose(velocities, [.1, .1], atol=1e-6)
    checks.append('按时间归一化速度：10/20 FPS合成运动一致')
    bad = copy.deepcopy(config); bad['surface_roi'] = [0, 0, 1, .2]
    try:
        TimeRules(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('禁止将俯视图顶边当水面')
    meta = {'schema': SCHEMA, 'tracker': 'BoT-SORT', 'media_type': 'video', 'width': 100, 'height': 80, 'fps': 10}
    validate_metadata(meta)
    for key, value in [('tracker', 'ByteTrack'), ('media_type', 'image')]:
        try:
            validate_metadata({**meta, key: value})
        except ValueError:
            pass
        else:
            raise AssertionError('必须拒绝旧跟踪格式或单张图片')
    checks.append('侧视水面门控；拒绝旧ByteTrack输入与单图行为分析')
    return {'status': 'passed', 'input_type': '合成数组和检测框，无真实图像推理或异常准确率测试',
            'checks': checks, 'full_pipeline_with_weights': 'not_run'}


if __name__ == '__main__':
    print(json.dumps(check(), ensure_ascii=False, indent=2))
