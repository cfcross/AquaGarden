"""三条离线基线共享工具；导入不创建目录、不下载模型、不连接硬件。"""
from pathlib import Path
import hashlib
import json
import os
import sys
import platform
import importlib.util

ROOT = Path(__file__).resolve().parents[2]


def configure_runtime():
    """只在显式运行推理入口后，将第三方缓存限制在项目内。"""
    cache = ROOT / '运行工作区' / '缓存'
    for name, sub in {'YOLO_CONFIG_DIR': 'yolo', 'MPLCONFIGDIR': 'matplotlib',
                      'TORCH_HOME': 'torch', 'XDG_CACHE_HOME': 'xdg'}.items():
        path = cache / sub
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['MPLBACKEND'] = 'Agg'
    # 本机缺少 lap；只保留已验证的 CPython3.11/Linux x86_64 最小运行组件。
    local_deps = ROOT / '04_公共资源' / '运行依赖'
    if (importlib.util.find_spec('lap') is None and sys.version_info[:2] == (3, 11)
            and sys.platform == 'linux' and platform.machine() == 'x86_64'
            and (local_deps / 'lap').is_dir()):
        sys.path.insert(0, str(local_deps))


def require_file(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'需要本地文件（不会自动下载）：{path}')
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def prepare_output(path):
    """新运行不能覆盖保存的历史证据或已有输出。"""
    path = Path(path).expanduser().resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'请选择空的输出目录：{path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_setup():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = [p for p in font_manager.findSystemFonts() if 'NotoSansCJK' in p]
    if fonts:
        font_manager.fontManager.addfont(fonts[0])
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=fonts[0]).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def benchmark_prediction(predict, device, repeats=20):
    """保留旧报告计时方法：预热3次，GPU同步；不包含模型加载/文件解码。"""
    import time
    import numpy as np
    import torch
    for _ in range(3):
        predict()
    gpu = str(device) != 'cpu'
    if gpu:
        torch.cuda.synchronize()
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict()
        if gpu:
            torch.cuda.synchronize()
        elapsed.append(1000 * (time.perf_counter() - start))
    return {'median_ms': float(np.median(elapsed)), 'p95_ms': float(np.percentile(elapsed, 95)),
            'iterations': repeats, 'scope': 'predict()，不含加载/解码/绘图'}
