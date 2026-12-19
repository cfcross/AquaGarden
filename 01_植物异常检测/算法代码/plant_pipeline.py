"""叶片专用 YOLO11n-seg → HSV/Lab → 形态学；只报告颜色候选。"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '04_公共资源' / '共享代码'))
from baseline_common import configure_runtime, require_file, prepare_output, save_json, sha256, benchmark_prediction
import numpy as np
import cv2


def color_candidates(image, roi):
    """从旧 run_plants.py 保留的阈值，单位为 OpenCV 的8位颜色值。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    yellow = ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) &
              (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 85) & (lab[:, :, 2] > 145))
    brown = ((hsv[:, :, 0] >= 3) & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] > 70) &
             (hsv[:, :, 2] < 150) & (hsv[:, :, 2] > 30))
    result = []
    for mask in (yellow, brown):
        mask = (mask & roi).astype('uint8') * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        result.append((mask > 0) & roi)
    return result


def analyze_masks(image, masks):
    """新增逐叶统计；历史图统计的是合并叶区，两者不可混作同一次实验。"""
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 3 or tuple(masks.shape[1:]) != image.shape[:2]:
        raise ValueError('叶片掩膜必须为 N×H×W，且与输入图像对齐')
    records = []
    for index, mask in enumerate(masks):
        yellow, brown = color_candidates(image, mask)
        area = int(mask.sum())
        records.append({'leaf_index': index, 'leaf_pixels': area,
                        'yellow_pixels': int(yellow.sum()), 'brown_pixels': int(brown.sum()),
                        'candidate_ratio': float((yellow | brown).sum() / max(area, 1))})
    union = masks.any(axis=0)
    yellow, brown = color_candidates(image, union)
    return {'leaves': records, 'leaf_count_prediction': len(masks),
            'union_candidate_ratio': float((yellow | brown).sum() / max(int(union.sum()), 1)),
            'meaning': '颜色候选占比，不是疾病概率或真实病斑面积；无自动裁剪指令'}, yellow, brown


def load_leaf_model(weights):
    weights = require_file(weights)
    configure_runtime()
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != 'segment' or not any(str(v).lower() == 'leaf' for v in model.names.values()):
        raise ValueError('需要带 Leaf 类的叶片分割权重，不能使用通用 COCO 权重')
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True, help='本地 GenYOLO-Leaf nano .pt')
    parser.add_argument('--input', nargs='+', required=True, help='本地图片路径')
    parser.add_argument('--output', required=True, help='新的空输出目录')
    parser.add_argument('--device', default='0', help='0 或 cpu')
    parser.add_argument('--benchmark', action='store_true', help='显式执行每图20次性能计时')
    args = parser.parse_args()
    weights = require_file(args.weights)
    inputs = [require_file(x) for x in args.input]
    model = load_leaf_model(weights)
    out = prepare_output(args.output)
    summary = {'weight_sha256': sha256(weights), 'task': 'leaf_color_screening',
               'input_size': 640, 'implementation': '三基线迁移版；逐叶统计新增，未验证自采精度', 'images': []}
    for index, path in enumerate(inputs):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'无法读取图片：{path}')
        def predict():
            return model.predict(image, imgsz=640, rect=False, conf=.25, iou=.7,
                                 device=args.device, half=False, retina_masks=True, verbose=False)[0]
        result = predict()
        masks = (result.masks.data.cpu().numpy() > .5 if result.masks is not None
                 else np.zeros((0, *image.shape[:2]), bool))
        record, yellow, brown = analyze_masks(image, masks)
        record['source'] = str(path)
        record['detections'] = result.boxes.data.cpu().numpy().tolist()
        if args.benchmark:
            record['timing'] = benchmark_prediction(predict, args.device)
        colored = image.copy()
        colored[yellow] = (0, 220, 255)
        colored[brown] = (180, 50, 240)
        panels = np.concatenate([image, result.plot(labels=False, boxes=False), colored], axis=1)
        cv2.imwrite(str(out / f'{index:02d}_原图_叶片分割_颜色候选.png'), panels)
        summary['images'].append(record)
    save_json(out / '颜色筛查结果.json', summary)


if __name__ == '__main__':
    main()
