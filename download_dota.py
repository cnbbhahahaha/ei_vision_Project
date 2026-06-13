"""
下载 DOTAv1.0 数据集到 D:/dataset_DOTAv1
使用 ultralytics 内置下载工具
"""
import os
import sys
import zipfile
from pathlib import Path

# 禁用 SSL 验证（网络代理/防火墙环境）
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip"
DEST_DIR = Path("D:/dataset_DOTAv1")
ZIP_PATH = DEST_DIR / "DOTAv1.zip"

DEST_DIR.mkdir(parents=True, exist_ok=True)

# 创建不验证 SSL 的 session
session = requests.Session()
session.verify = False

print(f"正在下载 {URL} ...")
print(f"保存到 {ZIP_PATH}")

try:
    response = session.get(URL, stream=True, timeout=600)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    if total > 0:
        print(f"文件大小: {total / 1024 / 1024:.1f} MB")

    with open(ZIP_PATH, "wb") as f:
        downloaded = 0
        for chunk in response.iter_content(chunk_size=32768):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded / total * 100
                print(f"\r下载进度: {downloaded / 1024 / 1024:.1f} MB / {total / 1024 / 1024:.1f} MB ({pct:.1f}%)", end="")
    print("\n下载完成！")

    # 验证文件
    file_size_mb = ZIP_PATH.stat().st_size / 1024 / 1024
    print(f"已保存文件: {file_size_mb:.1f} MB")

    # 解压
    print(f"正在解压到 {DEST_DIR} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DEST_DIR)
    print("解压完成！")

    # 清理 zip
    ZIP_PATH.unlink()
    print(f"已删除临时文件 {ZIP_PATH.name}")

    # 查看目录结构
    print("\n数据集目录结构:")
    for root, dirs, files in os.walk(DEST_DIR):
        level = root.replace(str(DEST_DIR), "").count(os.sep)
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/")
        if level < 3:
            subindent = "  " * (level + 1)
            for d in sorted(dirs)[:6]:
                print(f"{subindent}{d}/")
            if len(dirs) > 6:
                print(f"{subindent}... 还有 {len(dirs) - 6} 个目录")
            for f_name in sorted(files)[:3]:
                fsize = (Path(root) / f_name).stat().st_size
                print(f"{subindent}{f_name} ({fsize / 1024:.0f} KB)")
            if len(files) > 3:
                print(f"{subindent}... 还有 {len(files) - 3} 个文件")

except Exception as e:
    print(f"\n错误: {e}")
    sys.exit(1)
