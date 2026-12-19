"""单份 YOLOv8n 检测和 BoT-SORT 实现，输出逐帧标准轨迹供行为方向复用。"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import math
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '04_公共资源' / '共享代码'))
from baseline_common import ROOT, configure_runtime, require_file, prepare_output, save_json, sha256
import numpy as np
import cv2
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / '模型配置' / 'botsort.yaml'
SCHEMA = 'aquagarden.tracks.v1'


def make_tracker(config=DEFAULT_CONFIG):
    args = yaml.safe_load(require_file(config).read_text())
    if args.get('tracker_type') != 'botsort' or args.get('with_reid') is not False:
        raise ValueError('本基线仅支持 BoT-SORT，且 with_reid 必须为 false')
    configure_runtime()
    try:
        import lap  # 先检查，避免 Ultralytics 隐式安装依赖
    except ImportError as exc:
        raise RuntimeError('缺少 lap==0.5.12；请按环境与依赖说明配置，程序不会自动安装') from exc
    from ultralytics.trackers.bot_sort import BOTSORT
    return BOTSORT(SimpleNamespace(**args))


def update_tracker(tracker, detections, image):
    """统一接口：Nx6 [x1,y1,x2,y2,confidence,class] → 当前确认轨迹。"""
    from ultralytics.engine.results import Boxes
    data = np.asarray(detections, dtype=np.float32).reshape(-1, 6)
    output = tracker.update(Boxes(data, image.shape[:2]), image)
    return [{'id': int(r[4]), 'bbox_xyxy': [float(x) for x in r[:4]],
             'confidence': float(r[5]), 'class_id': int(r[6])} for r in output]


def load_fish_model(weights):
    weights = require_file(weights)
    configure_runtime()
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != 'detect':
        raise ValueError('鱼类链路需要目标检测权重')
    if len(model.names) == 80 and model.names.get(0) == 'person':
        raise ValueError('通用 COCO 模型不能作为鱼类专用模型')
    return model


def iter_packets(weights, source, device='0', config=DEFAULT_CONFIG, max_frames=None, roi=None):
    """只接受本地文件；逐帧处理，不缓存整段视频、不连接相机。"""
    path = require_file(source)
    model = load_fish_model(weights)
    tracker = make_tracker(config)
    static_image = path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    cap = None
    if static_image:
        first = cv2.imread(str(path))
        if first is None:
            raise ValueError(f'无法读取图片：{path}')
        fps = 1.0
    else:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, first = cap.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            cap.release()
            raise ValueError('视频无法读取或缺少有效帧率')
    height, width = first.shape[:2]
    if roi is not None and not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
        if cap: cap.release()
        raise ValueError('ROI 必须为归一化的 x1 y1 x2 y2，范围0～1且非空')
    yield {'type': 'metadata', 'schema': SCHEMA, 'tracker': 'BoT-SORT', 'with_reid': False,
           'source': str(path), 'media_type': 'image' if static_image else 'video',
           'fps': fps, 'width': width, 'height': height, 'classes': model.names,
           'weight_sha256': sha256(weights), 'roi': roi,
           'tracker_config': yaml.safe_load(Path(config).read_text())}, None
    frame = 0
    image = first
    try:
        while image is not None and (max_frames is None or frame < max_frames):
            result = model.predict(image, imgsz=640, rect=False, conf=.1, iou=.7,
                                   half=False, device=device, verbose=False)[0]
            det = result.boxes.data.cpu().numpy()
            if roi is not None and len(det):
                centers = (det[:, :2] + det[:, 2:4]) / 2 / [width, height]
                inside = ((centers >= roi[:2]) & (centers <= roi[2:])).all(axis=1)
                det = det[inside]
            tracks = update_tracker(tracker, det, image)
            yield {'type': 'frame', 'frame_index': frame, 'time_s': frame / fps,
                   'detection_count_conf_025': int((det[:, 4] >= .25).sum()),
                   'visible_count_estimate': len(tracks), 'tracks': tracks}, image
            frame += 1
            if static_image:
                break
            ok, image = cap.read()
            if not ok:
                break
    finally:
        if cap is not None:
            cap.release()


def draw_tracks(image, tracks, histories):
    canvas = image.copy()
    for track in tracks:
        x1, y1, x2, y2 = (int(x) for x in track['bbox_xyxy'])
        identity = track['id']
        color = tuple(int(x) for x in np.random.default_rng(identity).integers(60, 255, 3))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"ID{identity} C{track['class_id']} {track['confidence']:.2f}",
                    (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
        points = np.asarray(histories.get(identity, [])[-30:], np.int32)
        if len(points) > 1:
            cv2.polylines(canvas, [points], False, color, 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--input', required=True, help='本地图片/视频')
    parser.add_argument('--output', required=True, help='新的空目录')
    parser.add_argument('--device', default='0')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--roi', type=float, nargs=4, help='缸内区域，归一化 x1 y1 x2 y2')
    parser.add_argument('--keyframes', default='0,60,120,179', help='仅保存这些帧，不保存输出视频')
    args = parser.parse_args()
    require_file(args.weights); require_file(args.input)
    out = prepare_output(args.output)
    snapshots = {int(x) for x in args.keyframes.split(',') if x.strip()}
    histories, last_seen, ids = {}, {}, set()
    frames = 0
    with (out / '轨迹.jsonl').open('w', encoding='utf-8') as handle:
        for packet, image in iter_packets(args.weights, args.input, args.device, args.config, args.max_frames, args.roi):
            handle.write(json.dumps(packet, ensure_ascii=False, allow_nan=False) + '\n')
            if packet['type'] == 'metadata':
                continue
            frame = packet['frame_index']; frames += 1
            for track in packet['tracks']:
                identity = track['id']; ids.add(identity)
                if last_seen.get(identity) != frame - 1:
                    histories[identity] = []
                box = track['bbox_xyxy']
                histories[identity].append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
                histories[identity] = histories[identity][-30:]
                last_seen[identity] = frame
            if frame in snapshots:
                cv2.imwrite(str(out / f'关键帧_{frame:06d}.png'), draw_tracks(image, packet['tracks'], histories))
    save_json(out / '运行摘要.json', {'frames': frames, 'cumulative_output_ids': len(ids),
              'meaning': '累计ID不是鱼数；当前确认轨迹数仅估计可见数量，可能误检/漏检；不是全缸数量真值'})


if __name__ == '__main__':
    main()
