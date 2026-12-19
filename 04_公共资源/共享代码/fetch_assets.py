"""按来源清单显式获取选中的两种专用权重/少量样例；默认只列清单。"""
from pathlib import Path
import argparse
import json
import urllib.request
from baseline_common import ROOT, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', action='append', default=[], help='可重复指定清单中的资源ID；不指定则不下载')
    args = parser.parse_args()
    assets = json.loads((ROOT / '04_公共资源/来源与版本.json').read_text())['assets']
    if not args.asset:
        for key, item in assets.items():
            print(key, item['kind'], item['filename'])
        return
    for key in args.asset:
        if key not in assets:
            parser.error(f'未知资源ID：{key}')
        item = assets[key]
        folder = ROOT / ('04_公共资源/共享模型' if item['kind'] == 'weights' else '运行工作区/下载输入')
        path = folder / item['filename']
        if path.exists():
            if sha256(path) != item['sha256']:
                raise RuntimeError(f'现有文件校验不符，保留原文件并停止：{path}')
            print('已有且校验通过：', path)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.part')
        if temporary.exists():
            raise FileExistsError(f'请先检查既有临时文件：{temporary}')
        try:
            with urllib.request.urlopen(item['url'], timeout=45) as response, temporary.open('xb') as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            if sha256(temporary) != item['sha256']:
                raise RuntimeError(f'{key} SHA256不匹配，不能当作已验证权重/样例')
            temporary.rename(path)
            print('下载并校验通过：', path)
        finally:
            if temporary.exists():
                temporary.unlink()


if __name__ == '__main__':
    main()
