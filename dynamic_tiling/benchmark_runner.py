"""
第7层：四策略对比实验 + 出图
在 VisDrone2019 / DOTAv1 验证集上跑 4 种策略的完整对比实验：
  FULL_IMAGE / RESIZE / FIXED_TILE_1024 / DYNAMIC_TILE
支持 detect (水平框) 和 obb (旋转框) 两种检测模式。
通过 --dataset 参数自动切换默认配置。
"""

import json
import logging
import time
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

if not __package__:
    from image_slicer import slice_image
    from tile_inference import TileInferenceEngine
    from tile_nms import merge_tiles, _iou_obb, _iou_single
    from dynamic_tile_predictor import DynamicTilePredictor
    from vram_monitor import VRAMMonitor
else:
    from .image_slicer import slice_image
    from .tile_inference import TileInferenceEngine
    from .tile_nms import merge_tiles, _iou_obb, _iou_single
    from .dynamic_tile_predictor import DynamicTilePredictor
    from .vram_monitor import VRAMMonitor

logger = logging.getLogger(__name__)


class Strategy(Enum):
    FULL_IMAGE = "Full Image"
    RESIZE_640 = "Resize"  # 实际尺寸由 BenchmarkRunner.resize_size 决定
    FIXED_TILE_1024 = "Fixed Tile 1024"
    DYNAMIC_TILE = "Dynamic Tile (Ours)"


# ── mAP 计算辅助 ──────────────────────────────────────────────────

def _compute_ap_per_class_from_txts(
    pred_dir: str,
    label_dir: str,
    num_classes: int = 10,
    iou_threshold: float = 0.5,
    task: str = "detect",
) -> tuple:
    """
    从 YOLO 格式 txt 文件中计算 mAP@iou_threshold。
    简化实现：计算每个类别的 AP，然后取平均。

    Args:
        pred_dir: 预测 txt 目录
        label_dir: 标签 txt 目录
        num_classes: 类别数
        iou_threshold: IoU 阈值
        task: "detect" (水平框) 或 "obb" (旋转框)

    Returns:
        float: mAP 值
    """
    from collections import defaultdict

    pred_dir = Path(pred_dir)
    label_dir = Path(label_dir)

    all_gt: dict[int, list] = defaultdict(list)
    all_pred: dict[int, list] = defaultdict(list)

    txt_files = sorted(pred_dir.glob("*.txt"))
    for txt_file in txt_files:
        name = txt_file.stem
        label_file = label_dir / f"{name}.txt"

        # 读取 GT
        if label_file.exists():
            with open(label_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if task == "obb":
                        if len(parts) >= 9:
                            cls_id = int(parts[0])
                            # OBB label: cls x1 y1 x2 y2 x3 y3 x4 y4
                            all_gt[cls_id].append((name, list(map(float, parts[1:9]))))
                    else:
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            all_gt[cls_id].append((name, list(map(float, parts[1:5]))))

        # 读取预测
        with open(txt_file) as f:
            for line in f:
                parts = line.strip().split()
                if task == "obb":
                    if len(parts) >= 10:
                        cls_id = int(parts[0])
                        # OBB pred: cls x1 y1 x2 y2 x3 y3 x4 y4 conf
                        coords = list(map(float, parts[1:9]))
                        conf = float(parts[9])
                        all_pred[cls_id].append((name, coords, conf))
                else:
                    if len(parts) >= 6:
                        cls_id = int(parts[0])
                        xc, yc, w, h = map(float, parts[1:5])
                        conf = float(parts[5])
                        all_pred[cls_id].append((name, [xc, yc, w, h], conf))

    # 对每个类别计算 AP
    aps = []
    for cls_id in sorted(all_gt.keys()):
        gt_for_class = all_gt.get(cls_id, [])
        pred_for_class = all_pred.get(cls_id, [])

        if not pred_for_class and not gt_for_class:
            continue
        if not pred_for_class:
            aps.append(0.0)
            continue
        if not gt_for_class:
            continue

        # 按置信度排序预测
        pred_for_class.sort(key=lambda x: x[2], reverse=True)

        tp = np.zeros(len(pred_for_class))
        fp = np.zeros(len(pred_for_class))
        num_gt = len(gt_for_class)

        # 已匹配的 GT
        gt_matched: dict[str, set] = defaultdict(set)

        for i, (p_name, p_box, _) in enumerate(pred_for_class):
            best_iou = 0.0
            best_j = -1
            for j, (g_name, g_box) in enumerate(gt_for_class):
                if j in gt_matched[p_name]:
                    continue
                if g_name != p_name:
                    continue

                if task == "obb":
                    # p_box 和 g_box 都是 8 值归一化坐标 [x1,y1,x2,y2,x3,y3,x4,y4]
                    p_arr = np.array(p_box, dtype=np.float32)
                    g_arr = np.array(g_box, dtype=np.float32)
                    iou = _iou_obb(p_arr, g_arr)
                else:
                    # p_box 是 [xc, yc, w, h] 归一化
                    px, py, pw, ph = p_box
                    px1 = px - pw / 2
                    py1 = py - ph / 2
                    px2 = px + pw / 2
                    py2 = py + ph / 2

                    gx, gy, gw, gh = g_box
                    gx1 = gx - gw / 2
                    gy1 = gy - gh / 2
                    gx2 = gx + gw / 2
                    gy2 = gy + gh / 2

                    ix1 = max(px1, gx1)
                    iy1 = max(py1, gy1)
                    ix2 = min(px2, gx2)
                    iy2 = min(py2, gy2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    union = pw * ph + gw * gh - inter
                    iou = inter / union if union > 0 else 0.0

                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_j = j

            if best_j >= 0:
                tp[i] = 1.0
                gt_matched[p_name].add(best_j)
            else:
                fp[i] = 1.0

        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)

        recalls = tp_cumsum / num_gt if num_gt > 0 else np.zeros_like(tp_cumsum)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)

        # 11-point interpolation
        ap = 0.0
        for t_recall in np.linspace(0, 1, 11):
            mask = recalls >= t_recall
            if mask.any():
                ap += np.max(precisions[mask]) / 11.0
        aps.append(ap)

    return float(np.mean(aps)) if aps else 0.0


# ── Benchmark Runner ───────────────────────────────────────────────

class BenchmarkRunner:
    """四策略对比实验运行器"""

    def __init__(
        self,
        model_path: str,
        val_images_dir: str,
        val_labels_dir: str,
        output_dir: str = "runs/dynamic_tiling_benchmark",
        task: str = "detect",
        resize_size: int = 640,
        use_half: bool = False,
    ):
        """
        Args:
            model_path: YOLO 模型权重路径
            val_images_dir: 验证集图片目录
            val_labels_dir: 验证集标签目录
            output_dir: 输出目录
            task: "detect" (水平框) 或 "obb" (旋转框)
            resize_size: RESIZE 策略的目标尺寸 (detect=640, obb=1024)
            use_half: 是否使用 FP16 半精度推理
        """
        self.model_path = model_path
        self.val_images_dir = Path(val_images_dir)
        self.val_labels_dir = Path(val_labels_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.resize_size = resize_size
        self.use_half = use_half

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # 第1层：显存探针（用 pynvml 获取真实显存占用）
        self.vram_monitor = VRAMMonitor(gpu_index=0)

        # 收集图片路径
        self.image_paths = sorted(
            list(self.val_images_dir.glob("*.jpg")) +
            list(self.val_images_dir.glob("*.png"))
        )

    # ── 各策略实现 ──────────────────────────────────────────────

    def _run_strategy(
        self,
        strategy: Strategy,
        output_subdir: str,
    ) -> dict:
        """运行单个策略，返回 {peak_vram_mb, total_infer_time_s, num_frames}"""
        logger.info("=" * 60)
        logger.info("Running strategy: %s (task=%s)", strategy.value, self.task)
        logger.info("=" * 60)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        out_dir = self.output_dir / output_subdir
        out_dir.mkdir(parents=True, exist_ok=True)

        model = YOLO(self.model_path)
        is_engine = self.model_path.endswith(".engine")
        if not is_engine:
            model.to(self.device)

        if self.use_half and not is_engine:
            model.model.half()
            logger.info("FP16 mode enabled for strategy %s", strategy.value)
        elif is_engine:
            logger.info("TensorRT engine mode for strategy %s", strategy.value)

        engine = TileInferenceEngine(model=model, device=self.device, task=self.task)
        peak_vram_mb = 0.0
        total_infer_time_s = 0.0
        num_frames = 0
        num_cols = 10 if self.task == "obb" else 6

        for img_path in tqdm(self.image_paths, desc=strategy.value):
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            H, W = image.shape[:2]
            num_frames += 1

            t0 = time.perf_counter()

            if strategy == Strategy.FULL_IMAGE:
                try:
                    with torch.no_grad():
                        results = model(image, conf=0.25, iou=0.45, verbose=False, task=self.task)
                except torch.cuda.OutOfMemoryError:
                    logger.error("FULL_IMAGE OOM on %s", img_path.name)
                    return {"peak_vram_mb": float("inf"), "total_infer_time_s": 0, "num_frames": num_frames, "oom": True}
                result = results[0]
                if self.task == "obb":
                    if result.obb is not None and len(result.obb) > 0:
                        corners = result.obb.xyxyxyxy.cpu().numpy().reshape(-1, 8)
                        conf = result.obb.conf.cpu().numpy().reshape(-1, 1)
                        cls = result.obb.cls.cpu().numpy().reshape(-1, 1)
                        dets = np.concatenate([corners, conf, cls], axis=1)
                    else:
                        dets = np.empty((0, num_cols), dtype=np.float32)
                else:
                    if result.boxes is not None and len(result.boxes) > 0:
                        dets = result.boxes.data.cpu().numpy().copy()
                    else:
                        dets = np.empty((0, num_cols), dtype=np.float32)

            elif strategy == Strategy.RESIZE_640:
                rs = self.resize_size
                resized = cv2.resize(image, (rs, rs))
                with torch.no_grad():
                    results = model(resized, conf=0.25, iou=0.45, verbose=False, task=self.task)
                result = results[0]
                if self.task == "obb":
                    if result.obb is not None and len(result.obb) > 0:
                        corners = result.obb.xyxyxyxy.cpu().numpy().reshape(-1, 8)
                        conf = result.obb.conf.cpu().numpy().reshape(-1, 1)
                        cls = result.obb.cls.cpu().numpy().reshape(-1, 1)
                        dets_raw = np.concatenate([corners, conf, cls], axis=1)
                        scale_x = W / rs
                        scale_y = H / rs
                        dets = dets_raw.copy()
                        # OBB: 缩放全部 8 个坐标值
                        for col in range(8):
                            dets[:, col] *= scale_x if col % 2 == 0 else scale_y
                    else:
                        dets = np.empty((0, num_cols), dtype=np.float32)
                else:
                    if result.boxes is not None and len(result.boxes) > 0:
                        dets_raw = result.boxes.data.cpu().numpy().copy()
                        scale_x = W / rs
                        scale_y = H / rs
                        dets = np.empty_like(dets_raw)
                        dets[:, :] = dets_raw[:, :]
                        dets[:, 0] *= scale_x
                        dets[:, 2] *= scale_x
                        dets[:, 1] *= scale_y
                        dets[:, 3] *= scale_y
                    else:
                        dets = np.empty((0, num_cols), dtype=np.float32)

            elif strategy == Strategy.FIXED_TILE_1024:
                tiles = slice_image(image, tile_size=1024, overlap_ratio=0.10)
                tile_dets = engine.run(tiles)
                dets = merge_tiles(tile_dets, task=self.task)

            elif strategy == Strategy.DYNAMIC_TILE:
                raise NotImplementedError(
                    "Use _run_dynamic_tile_strategy() for Dynamic Tile"
                )

            t1 = time.perf_counter()
            total_infer_time_s += (t1 - t0)

            # 用 pynvml 读取真实 GPU 显存占用
            peak = self.vram_monitor.probe().used_mb
            if peak > peak_vram_mb:
                peak_vram_mb = peak

            # 写 YOLO 格式 txt
            txt_path = out_dir / f"{img_path.stem}.txt"
            with open(txt_path, "w") as f:
                if self.task == "obb":
                    for det in dets:
                        cls_id = int(det[9])
                        x1, y1 = det[0] / W, det[1] / H
                        x2, y2 = det[2] / W, det[3] / H
                        x3, y3 = det[4] / W, det[5] / H
                        x4, y4 = det[6] / W, det[7] / H
                        conf = det[8]
                        f.write(
                            f"{cls_id} "
                            f"{x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f} "
                            f"{x3:.6f} {y3:.6f} {x4:.6f} {y4:.6f} "
                            f"{conf:.6f}\n"
                        )
                else:
                    for det in dets:
                        x1, y1, x2, y2, conf, cls_id = det
                        x_center = ((x1 + x2) / 2.0) / W
                        y_center = ((y1 + y2) / 2.0) / H
                        w_norm = (x2 - x1) / W
                        h_norm = (y2 - y1) / H
                        f.write(f"{int(cls_id)} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f} {conf:.6f}\n")

        return {
            "peak_vram_mb": peak_vram_mb,
            "total_infer_time_s": total_infer_time_s,
            "num_frames": num_frames,
            "oom": False,
        }

    def _run_dynamic_tile_strategy(self) -> dict:
        """单独运行 DYNAMIC_TILE 策略"""
        logger.info("=" * 60)
        logger.info("Running strategy: %s (task=%s)", Strategy.DYNAMIC_TILE.value, self.task)
        logger.info("=" * 60)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        out_dir = self.output_dir / "dynamic_tile"
        out_dir.mkdir(parents=True, exist_ok=True)

        predictor = DynamicTilePredictor(model_path=self.model_path, task=self.task, use_half=self.use_half)
        predictor.predict_batch(
            image_dir=str(self.val_images_dir),
            output_txt_dir=str(out_dir),
            limit=-1,
        )

        # 从 metrics 中提取 peak_vram 和总时间
        if predictor.metrics:
            peak_vram_mb = max(m["peak_vram_mb"] for m in predictor.metrics)
            total_time_s = sum(m["total_time_ms"] for m in predictor.metrics) / 1000.0
            num_frames = len(predictor.metrics)
        else:
            peak_vram_mb = 0.0
            total_time_s = 0.0
            num_frames = 0

        return {
            "peak_vram_mb": peak_vram_mb,
            "total_infer_time_s": total_time_s,
            "num_frames": num_frames,
            "oom": False,
        }

    # ── 主入口 ──────────────────────────────────────────────────

    def run_all(self) -> dict:
        """运行全部 4 种策略，返回结果字典"""
        results: dict[str, dict] = {}

        # 策略 1: Full Image
        stats = self._run_strategy(Strategy.FULL_IMAGE, "full_image")
        if stats.get("oom"):
            results["Full Image"] = {"peak_vram_mb": "OOM", "fps": "N/A", "map50": "N/A", "map50_95": "N/A"}
        else:
            map50 = _compute_ap_per_class_from_txts(
                str(self.output_dir / "full_image"),
                str(self.val_labels_dir),
                iou_threshold=0.5,
                task=self.task,
            )
            fps = stats["num_frames"] / stats["total_infer_time_s"] if stats["total_infer_time_s"] > 0 else 0
            results["Full Image"] = {
                "peak_vram_mb": round(stats["peak_vram_mb"], 1),
                "fps": round(fps, 2),
                "map50": round(map50, 4),
                "map50_95": "N/A",
            }

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 策略 2: Resize
        resize_label = f"Resize {self.resize_size}"
        stats = self._run_strategy(Strategy.RESIZE_640, "resize")
        map50 = _compute_ap_per_class_from_txts(
            str(self.output_dir / "resize"),
            str(self.val_labels_dir),
            iou_threshold=0.5,
            task=self.task,
        )
        fps = stats["num_frames"] / stats["total_infer_time_s"] if stats["total_infer_time_s"] > 0 else 0
        results[resize_label] = {
            "peak_vram_mb": round(stats["peak_vram_mb"], 1),
            "fps": round(fps, 2),
            "map50": round(map50, 4),
            "map50_95": "N/A",
        }

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 策略 3: Fixed Tile 1024
        stats = self._run_strategy(Strategy.FIXED_TILE_1024, "fixed_tile_1024")
        map50 = _compute_ap_per_class_from_txts(
            str(self.output_dir / "fixed_tile_1024"),
            str(self.val_labels_dir),
            iou_threshold=0.5,
            task=self.task,
        )
        fps = stats["num_frames"] / stats["total_infer_time_s"] if stats["total_infer_time_s"] > 0 else 0
        results["Fixed Tile 1024"] = {
            "peak_vram_mb": round(stats["peak_vram_mb"], 1),
            "fps": round(fps, 2),
            "map50": round(map50, 4),
            "map50_95": "N/A",
        }

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 策略 4: Dynamic Tile
        stats = self._run_dynamic_tile_strategy()
        map50 = _compute_ap_per_class_from_txts(
            str(self.output_dir / "dynamic_tile"),
            str(self.val_labels_dir),
            iou_threshold=0.5,
            task=self.task,
        )
        fps = stats["num_frames"] / stats["total_infer_time_s"] if stats["total_infer_time_s"] > 0 else 0
        results["Dynamic Tile (Ours)"] = {
            "peak_vram_mb": round(stats["peak_vram_mb"], 1),
            "fps": round(fps, 2),
            "map50": round(map50, 4),
            "map50_95": "N/A",
        }

        return results

    # ── 表格生成 ──────────────────────────────────────────────────

    def generate_table(self, results: dict) -> str:
        """用 tabulate 生成 Markdown 对比表格"""
        try:
            from tabulate import tabulate
        except ImportError:
            logger.warning("tabulate not installed, using plain text")
            return self._plain_table(results)

        headers = ["策略", "Peak VRAM(MB)", "FPS", "mAP@0.5", "mAP@0.5:0.95"]
        rows = []
        for strategy_name, metrics in results.items():
            rows.append([
                strategy_name,
                metrics["peak_vram_mb"],
                metrics["fps"],
                metrics["map50"],
                metrics["map50_95"],
            ])

        table = tabulate(rows, headers=headers, tablefmt="github")
        logger.info("\n%s", table)

        # 保存到文件
        table_path = self.output_dir / "benchmark_table.md"
        with open(table_path, "w", encoding="utf-8") as f:
            f.write(table)
        logger.info("Table saved to %s", table_path)

        return table

    def _plain_table(self, results: dict) -> str:
        """无 tabulate 时的简单文本表格"""
        lines = ["| 策略 | Peak VRAM(MB) | FPS | mAP@0.5 | mAP@0.5:0.95 |",
                 "|------|--------------|-----|---------|----------------|"]
        for name, m in results.items():
            lines.append(f"| {name} | {m['peak_vram_mb']} | {m['fps']} | {m['map50']} | {m['map50_95']} |")
        table = "\n".join(lines)
        logger.info("\n%s", table)
        table_path = self.output_dir / "benchmark_table.md"
        with open(table_path, "w", encoding="utf-8") as f:
            f.write(table)
        return table

    # ── 双轴曲线图 ──────────────────────────────────────────────

    def generate_dual_axis_plot(
        self,
        metrics_json_path: str,
        output_path: str,
    ):
        """
        读取 metrics JSON，绘制双轴曲线图：
        左轴（蓝色）：available_budget_mb, peak_vram_mb
        右轴（红色阶梯）：decided_tile_size
        并对整图直推帧额外标记实际执行尺寸。
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except Exception:
            try:
                plt.style.use("seaborn-whitegrid")
            except Exception:
                plt.style.use("ggplot")

        try:
            plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
        except Exception:
            logger.warning("SimHei font not available, falling back to sans-serif")

        with open(metrics_json_path) as f:
            metrics = json.load(f)

        frame_ids = [m["frame_id"] for m in metrics]
        budgets = [m["available_budget_mb"] for m in metrics]
        peaks = [m["peak_vram_mb"] for m in metrics]

        # 新版 metrics 优先使用 decided_tile_size；旧版回退到 tile_size。
        decided_tile_sizes = [m.get("decided_tile_size", m["tile_size"]) for m in metrics]
        direct_frame_ids = []
        direct_executed_sizes = []
        for m in metrics:
            if m.get("inference_mode") == "full_image":
                direct_frame_ids.append(m["frame_id"])
                direct_executed_sizes.append(m.get("executed_tile_size", m["tile_size"]))

        fig, ax1 = plt.subplots(figsize=(14, 6))

        # 左轴
        ax1.plot(frame_ids, budgets, "b-", linewidth=1.0, label="Available Budget (MB)", alpha=0.7)
        ax1.plot(frame_ids, peaks, "b--", linewidth=1.2, label="Peak VRAM (MB)")
        ax1.set_xlabel("Frame ID")
        ax1.set_ylabel("VRAM (MB)", color="blue")
        ax1.tick_params(axis="y", labelcolor="blue")
        ax1.set_ylim(bottom=0)

        # 右轴
        ax2 = ax1.twinx()
        ax2.plot(
            frame_ids,
            decided_tile_sizes,
            "r-",
            linewidth=1.5,
            drawstyle="steps-post",
            label="Decided Tile Size",
        )
        if direct_frame_ids:
            ax2.scatter(
                direct_frame_ids,
                direct_executed_sizes,
                color="darkorange",
                s=16,
                alpha=0.8,
                label="Executed Full-Image Size",
            )
        ax2.set_ylabel("Tile Size", color="red")
        ax2.tick_params(axis="y", labelcolor="red")
        ax2.set_ylim(bottom=0)

        # 标题和图例
        plt.title("Dynamic VRAM-Aware Tiling — 4070 Ti Super")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Dual-axis plot saved to %s", output_path)

    def generate_overlap_plot(
        self,
        metrics_json_path: str,
        output_path: str,
    ):
        """绘制 overlap_ratio 随 frame_id 变化的阶梯曲线"""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except Exception:
            try:
                plt.style.use("seaborn-whitegrid")
            except Exception:
                plt.style.use("ggplot")

        try:
            plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
        except Exception:
            logger.warning("SimHei font not available, falling back to sans-serif")

        with open(metrics_json_path) as f:
            metrics = json.load(f)

        frame_ids = [m["frame_id"] for m in metrics]
        overlaps = [m["overlap_ratio"] for m in metrics]

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(frame_ids, overlaps, "g-", linewidth=1.5, drawstyle="steps-post")
        ax.set_xlabel("Frame ID")
        ax.set_ylabel("Overlap Ratio")
        ax.set_title("Overlap Ratio per Frame")
        ax.set_ylim(0, 0.25)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Overlap ratio plot saved to %s", output_path)


# ── 直接运行入口 ──────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(description="四策略 Benchmark 对比实验")
    parser.add_argument("--dataset", type=str, choices=["visdrone", "dotav1"],
                        default="visdrone",
                        help="选择数据集，自动切换模型/图片/标签默认路径及检测模式")
    parser.add_argument("--model", type=str, default=None,
                        help="YOLO 模型权重路径 (覆盖 --dataset 默认值)")
    parser.add_argument("--images", type=str, default=None,
                        help="验证集图片目录 (覆盖 --dataset 默认值)")
    parser.add_argument("--labels", type=str, default=None,
                        help="验证集标签目录 (覆盖 --dataset 默认值)")
    parser.add_argument("--output", type=str,
                        default="../runs/dynamic_tiling_benchmark",
                        help="输出目录")
    parser.add_argument("--plots-only", action="store_true",
                        help="仅生成图表不跑 benchmark")
    parser.add_argument("--half", action="store_true",
                        help="使用 FP16 半精度推理")
    parser.add_argument("--engine", action="store_true",
                        help="使用 TensorRT engine 推理（需先 export 生成 .engine 文件）")
    parser.add_argument("--metrics-json", type=str,
                        default="../runs/dynamic_tiling_benchmark/dynamic_tile/tiling_metrics.json",
                        help="用于生成图表的 metrics JSON 路径")

    args = parser.parse_args()

    # 根据 dataset 设置默认值
    if args.dataset == "dotav1":
        task = "obb"
        default_model = "yolov8s-obb.pt"
        default_images = "D:/dataset_DOTAv1/DOTAv1/images/val"
        default_labels = "D:/dataset_DOTAv1/DOTAv1/labels/val"
        resize_size = 1024
    else:
        task = "detect"
        default_model = "../runs/detect_yolov8m/train-4/weights/best.pt"
        default_images = "D:/dataset_VisDrone2019/images/val"
        default_labels = "D:/dataset_VisDrone2019/labels/val"
        resize_size = 640

    model_path = args.model if args.model else default_model
    if args.engine:
        # 用 .engine 替换 .pt 后缀
        if model_path.endswith(".pt"):
            model_path = model_path[:-3] + ".engine"
        elif not model_path.endswith(".engine"):
            model_path = model_path + ".engine"
    images_dir = args.images if args.images else default_images
    labels_dir = args.labels if args.labels else default_labels

    logger.info("Dataset: %s | Task: %s | Resize: %d", args.dataset, task, resize_size)
    logger.info("Model: %s", model_path)
    logger.info("Images: %s", images_dir)
    logger.info("Labels: %s", labels_dir)

    if args.plots_only:
        runner = BenchmarkRunner(model_path, images_dir, labels_dir, args.output,
                                 task=task, resize_size=resize_size, use_half=args.half)
        runner.generate_dual_axis_plot(
            args.metrics_json,
            str(Path(args.output) / "dual_axis.png"),
        )
        runner.generate_overlap_plot(
            args.metrics_json,
            str(Path(args.output) / "overlap_ratio_curve.png"),
        )
        print("Plots generated.")
    else:
        runner = BenchmarkRunner(model_path, images_dir, labels_dir, args.output,
                                 task=task, resize_size=resize_size, use_half=args.half)
        results = runner.run_all()
        runner.generate_table(results)
        metrics_path = str(Path(args.output) / "dynamic_tile" / "tiling_metrics.json")
        if Path(metrics_path).exists():
            runner.generate_dual_axis_plot(
                metrics_path,
                str(Path(args.output) / "dual_axis.png"),
            )
            runner.generate_overlap_plot(
                metrics_path,
                str(Path(args.output) / "overlap_ratio_curve.png"),
            )
        print("Benchmark complete.")
