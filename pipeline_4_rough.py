"""
两阶段策略——粗检阶段：
1. 将DOTAv1的OBB标签转换为YOLOv8检测(HBB)格式，拷贝到新数据集目录
2. 在转换后的数据集上微调训练yolov8n模型
"""

import os
import shutil
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from ultralytics import YOLO

# ============================================================
# 配置
# ============================================================
PROJECT_DIR = Path(__file__).resolve().parent
SRC_DATASET = Path(r"D:\dataset_DOTAv1\DOTAv1")          # OBB原始数据集
DST_DATASET = Path(r"D:\dataset_DOTAv1\DOTAv1_detect")    # 转换为detect格式后的数据集
YAML_PATH = PROJECT_DIR / "DOTAv1_detect.yaml"

SPLITS = ["train", "val", "test"]  # DOTA数据集三个划分

# DOTA v1.0 15个类别名称
CLASS_NAMES = [
    "plane",
    "ship",
    "storage-tank",
    "baseball-diamond",
    "tennis-court",
    "basketball-court",
    "ground-track-field",
    "harbor",
    "bridge",
    "small-vehicle",
    "large-vehicle",
    "helicopter",
    "roundabout",
    "soccer-ball-field",
    "swimming-pool",
]

# ============================================================
# 步骤1: OBB → YOLOv8 detect(HBB) 格式转换 + 拷贝数据集
# ============================================================
def convert_obb_to_detect(src_label_path: Path, dst_label_path: Path) -> None:
    """
    将单文件从OBB格式(class_id x1 y1 x2 y2 x3 y3 x4 y4)转换为detect格式。
    计算OBB四边形的轴对齐包围盒(HBB): class_id cx cy w h (归一化)
    """
    lines_out = []
    with open(src_label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]

            # OBB 4个顶点 → HBB min/max
            xs = coords[0::2]
            ys = coords[1::2]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            w = x_max - x_min
            h = y_max - y_min

            lines_out.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    with open(dst_label_path, "w") as f:
        f.writelines(lines_out)


def convert_dataset() -> None:
    """拷贝图片 + 转换标签，生成detect任务可直接使用的数据集。"""
    for split in SPLITS:
        src_img_dir = SRC_DATASET / "images" / split
        dst_img_dir = DST_DATASET / "images" / split
        dst_lbl_dir = DST_DATASET / "labels" / split

        if not src_img_dir.exists():
            print(f"  [跳过] images/{split} 不存在 → {src_img_dir}")
            continue

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img in src_img_dir.iterdir():
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                shutil.copy2(img, dst_img_dir / img.name)

        src_lbl_dir = SRC_DATASET / "labels" / split
        if src_lbl_dir.exists():
            for lbl in src_lbl_dir.glob("*.txt"):
                dst_lbl = dst_lbl_dir / lbl.name
                convert_obb_to_detect(lbl, dst_lbl)

        n_imgs = len(list(dst_img_dir.glob("*")))
        n_lbls = len(list(dst_lbl_dir.glob("*.txt")))
        print(f"  [{split}] 图片: {n_imgs}, 标签: {n_lbls}")


def create_yaml() -> None:
    """生成YOLO格式的数据集配置文件。"""
    nc = len(CLASS_NAMES)
    yaml_content = f"""# DOTAv1_detect — 由OBB转换而来的detect任务数据集
path: {DST_DATASET.as_posix()}
train: images/train
val: images/val
test: images/test

nc: {nc}
names: {CLASS_NAMES}
"""
    YAML_PATH.write_text(yaml_content, encoding="utf-8")
    print(f"  数据集YAML已生成: {YAML_PATH}")


# ============================================================
# 步骤2: 微调训练 yolov8n
# ============================================================
def train_model() -> None:
    """在转换后的数据集上微调yolov8n。"""
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(YAML_PATH),
        epochs=100,
        imgsz=1024,
        batch=4,
        workers=4,
        project=str(PROJECT_DIR / "runs" / "train"),
        name="dotav1_rough_yolov8n",
        exist_ok=True,
    )


# ============================================================
# 主流程
# ============================================================
def main() -> None:
    print("=" * 60)
    print("步骤1: 转换数据集 (OBB → YOLOv8 detect)")
    print("=" * 60)
    convert_dataset()
    create_yaml()

    print()
    print("=" * 60)
    print("步骤2: 微调训练 yolov8n")
    print("=" * 60)
    train_model()


if __name__ == "__main__":
    main()
