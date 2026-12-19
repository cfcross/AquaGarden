"""复用方向二的 BoT-SORT 轨迹，或直接复用其视频生成器；不复制检测/跟踪代码。"""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '04_公共资源' / '共享代码'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '02_鱼类识别与数量统计' / '算法代码'))
from baseline_common import configure_runtime, require_file, prepare_output, save_json, plot_setup
from trajectory_features import TrajectoryFeatures
from behavior_rules import TimeRules

DEFAULT_RULES = Path(__file__).resolve().parents[1] / '规则配置' / '时间规则.json'


def read_packets(path):
    with require_file(path).open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line), None


def validate_metadata(packet):
    if packet.get('schema') != 'aquagarden.tracks.v1' or packet.get('tracker') != 'BoT-SORT':
        raise ValueError('仅接受方向二输出的 aquagarden.tracks.v1 / BoT-SORT 轨迹')
    if packet.get('media_type') != 'video':
        raise ValueError('行为规则需要连续视频，不能用单张图片验证')
    if packet.get('width', 0) <= 0 or packet.get('height', 0) <= 0 or packet.get('fps', 0) <= 0:
        raise ValueError('轨迹元数据缺少有效尺寸/帧率')


def plot_features(rows, events, path):
    """仅绘制实际输入轨迹生成的曲线，最长连续段作为代表。"""
    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[(row['id'], row['segment'])].append(row)
    if not groups:
        return False
    key = max(groups, key=lambda x: len(groups[x]))
    data = groups[key]
    plt = plot_setup()
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs[0, 0].plot([x['x_norm'] for x in data], [x['y_norm'] for x in data])
    axs[0, 0].invert_yaxis()
    axs[0, 0].set_title(f'连续轨迹 ID {key[0]} / 段 {key[1]}')
    for ax, field, label in [(axs[0, 1], 'speed_widths_per_s', '速度 / 图像宽度每秒'),
                              (axs[1, 0], 'turn_deg_per_s', '转向角速度 / 度每秒'),
                              (axs[1, 1], 'low_speed_duration_s', '连续低速 / 秒')]:
        ax.plot([x['time_s'] for x in data], [x[field] for x in data])
        ax.set_ylabel(label); ax.set_xlabel('视频时间 / 秒')
        for event in events:
            if (event['id'], event['segment']) == key:
                ax.axvspan(event['start_s'], event['end_s'], color='red', alpha=.15)
    fig.suptitle('输入轨迹的实际特征；红色为规则候选，不代表异常真值或疾病')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--tracks', help='方向二生成的轨迹.jsonl')
    source.add_argument('--video', help='本地视频，直接复用方向二处理')
    parser.add_argument('--weights', help='--video 模式的本地鱼类专用权重')
    parser.add_argument('--device', default='0')
    parser.add_argument('--rules', default=str(DEFAULT_RULES))
    parser.add_argument('--output', required=True, help='新的空目录')
    parser.add_argument('--max-frames', type=int)
    args = parser.parse_args()
    if args.video and not args.weights:
        parser.error('--video 需要 --weights')
    config = json.loads(require_file(args.rules).read_text())
    engine = TimeRules(config)
    if args.tracks:
        packets = read_packets(args.tracks)
    else:
        require_file(args.weights); require_file(args.video)
        from fish_pipeline import iter_packets
        packets = iter_packets(args.weights, args.video, args.device, max_frames=args.max_frames)
    metadata, _ = next(packets)
    validate_metadata(metadata)
    configure_runtime()
    out = prepare_output(args.output)
    extractor = TrajectoryFeatures(metadata['width'], metadata['height'], config['window_s'],
                                   config['smoothing_s'], config['low_speed_widths_per_s'])
    features, events = [], []
    for packet, _ in packets:
        if packet.get('type') != 'frame':
            raise ValueError('元数据之后只允许逐帧记录')
        rows = extractor.update(packet)
        events.extend(engine.update(rows, packet['time_s']))
        features.extend(rows)
    events.extend(engine.finish())
    with (out / '轨迹特征.jsonl').open('w', encoding='utf-8') as handle:
        for row in features:
            row = {k: v for k, v in row.items() if k != 'window_turns_deg_per_s'}
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    save_json(out / '候选事件.json', {'source_metadata': metadata, 'rules': config,
                                    'validation': '仅规则输出，准确性需人工事件真值验证', 'events': events})
    plot_features(features, events, out / '轨迹与行为曲线.png')


if __name__ == '__main__':
    main()
