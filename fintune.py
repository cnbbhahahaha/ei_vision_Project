import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = Path(r"D:\dataset_VisDrone2019")
BASE_DATASET_YAML = PROJECT_DIR / "ultralytics_git" / "ultralytics" / "cfg" / "datasets" / "VisDrone.yaml"
LOCAL_DATASET_YAML = PROJECT_DIR / "VisDrone_local.yaml"


def prepare_visdrone_yaml() -> Path:
    """生成指向指定下载目录的 VisDrone 数据集配置。"""
    yaml_text = BASE_DATASET_YAML.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("path: VisDrone # dataset root dir", f"path: {DATASET_ROOT.as_posix()} # dataset root dir", 1)
    LOCAL_DATASET_YAML.write_text(yaml_text, encoding="utf-8")
    return LOCAL_DATASET_YAML


def main() -> None:
    model = YOLO("yolov8s.pt")  # 加载 COCO 预训练权重
    dataset_yaml = prepare_visdrone_yaml()
    model.train(data=str(dataset_yaml), epochs=10, imgsz=640)  # 自动下载 VisDrone 后开始微调


if __name__ == "__main__":
    main()
