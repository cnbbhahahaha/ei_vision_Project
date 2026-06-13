"""
使用 yolov8n-obb 对 DOTAv1.0 验证集中的一张图片进行推理。
如果本地没有数据集，则自动下载到 D:/dataset_DOTAv1。
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent
ULTRALYTICS_REPO = PROJECT_ROOT / "ultralytics_git"
if ULTRALYTICS_REPO.exists():
    sys.path.insert(0, str(ULTRALYTICS_REPO))

from ultralytics import YOLO
from ultralytics.utils.downloads import download

DATASET_ROOT = Path("D:\dataset_DOTAv1\DOTAv1")
VAL_IMAGES_DIR = DATASET_ROOT / "images" / "val"
DOWNLOAD_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "obb" / "dotav1_val_demo"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_dataset_available() -> None:
    """Download DOTAv1 if the validation images are not available locally."""
    if VAL_IMAGES_DIR.exists() and any(VAL_IMAGES_DIR.iterdir()):
        return

    DATASET_ROOT.parent.mkdir(parents=True, exist_ok=True)
    print(f"未找到验证集图片，开始下载 DOTAv1 到 {DATASET_ROOT} ...")
    download(DOWNLOAD_URL, dir=DATASET_ROOT.parent, delete=True)

    extracted = DATASET_ROOT.parent / "DOTAv1"
    if extracted.exists() and extracted != DATASET_ROOT:
        if DATASET_ROOT.exists():
            if any(DATASET_ROOT.iterdir()):
                print(f"{DATASET_ROOT} 已存在内容，保留新增下载目录: {extracted}")
            else:
                DATASET_ROOT.rmdir()
                extracted.rename(DATASET_ROOT)
        else:
            extracted.rename(DATASET_ROOT)

    if not VAL_IMAGES_DIR.exists() or not any(VAL_IMAGES_DIR.iterdir()):
        raise FileNotFoundError(f"下载完成后仍未在 {VAL_IMAGES_DIR} 中找到验证集图片。")


def find_first_val_image() -> Path:
    """Return the first supported validation image."""
    for image_path in sorted(VAL_IMAGES_DIR.iterdir()):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
            return image_path
    raise FileNotFoundError(f"未在 {VAL_IMAGES_DIR} 中找到支持的图片文件。")


def class_name_for(model: YOLO, cls_id: int) -> str:
    """Resolve class names from Ultralytics model metadata."""
    names = model.names
    if isinstance(names, dict):
        return names.get(cls_id, str(cls_id))
    if isinstance(names, list) and 0 <= cls_id < len(names):
        return names[cls_id]
    return str(cls_id)


def main() -> None:
    ensure_dataset_available()
    image_path = find_first_val_image()

    print(f"推理图片: {image_path}")
    print("加载模型: yolov8n-obb.pt")

    model = YOLO("yolov8n-obb.pt")
    results = model.predict(
        source=str(image_path),
        task="obb",
        conf=0.25,
        imgsz=1024,
        save=True,
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=True,
    )

    result = results[0]
    print(f"结果已保存到: {OUTPUT_DIR}")

    if result.obb is None or len(result.obb) == 0:
        print("未检测到目标。")
        return

    print(f"检测到 {len(result.obb)} 个目标:")
    classes = result.obb.cls.tolist()
    confidences = result.obb.conf.tolist()
    for index, (cls_value, conf_value) in enumerate(zip(classes, confidences), start=1):
        cls_id = int(cls_value)
        print(f"{index:02d}. 类别: {class_name_for(model, cls_id)}, 置信度: {conf_value:.4f}")


if __name__ == "__main__":
    main()
