"""
第6层：帧级编排器（主入口）
串联第1~5层：探测显存 → 计算分块参数 → 切片 → 推理 → NMS → 记录指标。
支持 detect (水平框) 和 obb (旋转框) 两种检测模式。
"""

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

if not __package__:
    from vram_monitor import VRAMMonitor
    from tile_size_calculator import TileSizeDecider, calibrate, load_calibration_table, CALIBRATION_PATH, get_calibration_path
    from image_slicer import slice_image
    from tile_inference import TileInferenceEngine, TilingOOMError
    from tile_nms import merge_tiles
else:
    from .vram_monitor import VRAMMonitor
    from .tile_size_calculator import TileSizeDecider, calibrate, load_calibration_table, CALIBRATION_PATH, get_calibration_path
    from .image_slicer import slice_image
    from .tile_inference import TileInferenceEngine, TilingOOMError
    from .tile_nms import merge_tiles

logger = logging.getLogger(__name__)


class DynamicTilePredictor:
    """帧级动态显存感知分块推理预测器"""

    def __init__(
        self,
        model_path: str,
        gpu_index: int = 0,
        conf: float = 0.25,
        iou: float = 0.45,
        safety_margin_mb: float | None = None,
        task: str = "detect",
        use_half: bool = False,
    ):
        """
        Args:
            model_path: YOLO 模型权重路径
            gpu_index: GPU 索引
            conf: 置信度阈值
            iou: IoU 阈值
            safety_margin_mb: 显存安全余量 (MB)，None 则按总显存 6% 自动计算
            task: "detect" (水平框) 或 "obb" (旋转框)
            use_half: 是否使用 FP16 半精度推理
        """
        self.task = task
        self.device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
        self.gpu_index = gpu_index

        # 加载 YOLO 模型
        is_engine = model_path.endswith(".engine")
        logger.info("Loading model from %s (task=%s, half=%s, tensorrt=%s)",
                     model_path, task, use_half, is_engine)
        self.model = YOLO(model_path)
        if not is_engine:
            self.model.to(self.device)

        if use_half and not is_engine:
            self.model.model.half()
            logger.info("FP16 mode enabled")
        elif is_engine:
            logger.info("TensorRT engine loaded (FP16 already baked in)")

        # 第1层：显存探针
        self.vram_monitor = VRAMMonitor(
            gpu_index=gpu_index,
            safety_margin_mb=safety_margin_mb,
        )

        # 第2层：加载或触发校准表 (按 task 隔离) → 创建带滞后的决策器
        calib_path = get_calibration_path(task)
        self.calibration_table = load_calibration_table(calib_path)
        if self.calibration_table is None:
            if is_engine:
                raise RuntimeError(
                    f"Calibration table not found at {calib_path}. "
                    "TensorRT engine mode requires a precomputed calibration table."
                )
            logger.info("Calibration table not found at %s, running calibration...", calib_path)
            self.calibration_table = calibrate(self.model, calibration_path=calib_path)
        else:
            logger.info("Loaded calibration table from %s: %s", calib_path, self.calibration_table)

        self.tile_decider = TileSizeDecider(
            calibration_table=self.calibration_table,
        )

        # 第4层：推理引擎
        self.tile_engine = TileInferenceEngine(
            model=self.model,
            device=self.device,
            conf_threshold=conf,
            iou_threshold=iou,
            task=task,
        )

        # 指标记录
        self.metrics: list[dict] = []

    # ── 单帧推理 ──────────────────────────────────────────────────

    def predict(self, image: np.ndarray, frame_id: int = 0) -> np.ndarray:
        """
        对单帧执行动态分块推理。

        Args:
            image: BGR numpy 数组 (H, W, 3)
            frame_id: 帧序号

        Returns:
            np.ndarray:
                detect 模式: shape (K, 6)，列 [x1,y1,x2,y2,conf,cls]
                obb 模式:    shape (K, 10)，列 [x1,y1,x2,y2,x3,y3,x4,y4,conf,cls]
        """
        t_start = time.perf_counter()
        H, W = image.shape[:2]

        # ── Step 1: 探测显存 ──
        budget = self.vram_monitor.get_available_budget_mb()

        # ── Step 2: 计算分块参数（带滞后防震荡）──
        tile_size, overlap_ratio = self.tile_decider.decide(budget)
        decided_tile_size = tile_size
        decided_overlap_ratio = overlap_ratio
        image_max_side = max(H, W)

        # 如果 tile_size >= 原图最大边，整图直推（不分块）
        if tile_size >= image_max_side:
            logger.debug("Frame %d: tile_size >= image, direct inference", frame_id)
            with torch.no_grad():
                results = self.model(
                    image,
                    imgsz=image_max_side,
                    conf=self.tile_engine.conf_threshold,
                    iou=self.tile_engine.iou_threshold,
                    verbose=False,
                    task=self.task,
                )
            result = results[0]

            if self.task == "obb":
                if result.obb is not None and len(result.obb) > 0:
                    corners = result.obb.xyxyxyxy.cpu().numpy().reshape(-1, 8)
                    conf = result.obb.conf.cpu().numpy().reshape(-1, 1)
                    cls = result.obb.cls.cpu().numpy().reshape(-1, 1)
                    dets = np.concatenate([corners, conf, cls], axis=1)
                else:
                    dets = np.empty((0, 10), dtype=np.float32)
            else:
                if result.boxes is not None and len(result.boxes) > 0:
                    dets = result.boxes.data.cpu().numpy().copy()
                else:
                    dets = np.empty((0, 6), dtype=np.float32)

            peak_vram = self.vram_monitor.probe().used_mb
            t_end = time.perf_counter()
            inference_time = (t_end - t_start) * 1000

            self.metrics.append({
                "frame_id": frame_id,
                # `tile_size` 保持兼容旧版 metrics，表示本帧最终执行尺寸。
                "tile_size": image_max_side,
                "decided_tile_size": decided_tile_size,
                "executed_tile_size": image_max_side,
                "image_max_side": image_max_side,
                "inference_mode": "full_image",
                "decided_overlap_ratio": round(decided_overlap_ratio, 3),
                "overlap_ratio": 0.0,
                "available_budget_mb": round(budget, 2),
                "peak_vram_mb": round(peak_vram, 2),
                "num_tiles": 1,
                "inference_time_ms": round(inference_time, 2),
                "total_time_ms": round(inference_time, 2),
            })
            return dets

        # ── Step 3: 切片 ──
        tiles = slice_image(image, tile_size, overlap_ratio)

        # ── Step 4 & 5: 推理 + NMS（带 OOM 重试） ──
        retries = 0
        max_retries = 2

        while retries <= max_retries:
            try:
                t_infer_start = time.perf_counter()
                detections = self.tile_engine.run(tiles)
                t_infer_end = time.perf_counter()
                break
            except TilingOOMError as e:
                detections = e.completed_detections
                retries += 1
                if retries > max_retries:
                    raise RuntimeError(
                        f"OOM persists after {max_retries} retries, giving up"
                    )
                # 缩小 tile_size 为 0.75 倍
                old_tile_size = tile_size
                tile_size = int(tile_size * 0.75) // 32 * 32
                tile_size = max(320, tile_size)
                overlap_ratio = 0.20  # 小 tile 用较大 overlap
                logger.warning(
                    "OOM retry %d/%d: tile_size %d -> %d",
                    retries, max_retries, old_tile_size, tile_size,
                )
                tiles = slice_image(image, tile_size, overlap_ratio)
                # 重置 decider 状态，避免下一帧基于旧值误判升级
                self.tile_decider.reset()

        # ── Step 6: NMS 融合 ──
        final_dets = merge_tiles(detections, task=self.task)

        # ── Step 7: 记录指标 ──
        peak_vram = self.vram_monitor.probe().used_mb
        t_end = time.perf_counter()
        inference_time = (t_infer_end - t_infer_start) * 1000
        total_time = (t_end - t_start) * 1000

        self.metrics.append({
            "frame_id": frame_id,
            # `tile_size` 保持兼容旧版 metrics，表示本帧最终执行尺寸。
            "tile_size": tile_size,
            "decided_tile_size": decided_tile_size,
            "executed_tile_size": tile_size,
            "image_max_side": image_max_side,
            "inference_mode": "tiled",
            "decided_overlap_ratio": round(decided_overlap_ratio, 3),
            "overlap_ratio": round(overlap_ratio, 3),
            "available_budget_mb": round(budget, 2),
            "peak_vram_mb": round(peak_vram, 2),
            "num_tiles": len(tiles),
            "inference_time_ms": round(inference_time, 2),
            "total_time_ms": round(total_time, 2),
        })

        return final_dets

    # ── 批量推理 ──────────────────────────────────────────────────

    def predict_batch(
        self,
        image_dir: str,
        output_txt_dir: str,
        limit: int = -1,
    ):
        """
        遍历图像目录批量推理，输出 YOLO 格式 txt。

        Args:
            image_dir: 图像根目录
            output_txt_dir: 输出 txt 目录
            limit: 最多处理张数，-1 表示全部
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_txt_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(
            list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
        )
        if limit > 0:
            image_paths = image_paths[:limit]

        logger.info("Processing %d images from %s (task=%s)", len(image_paths), image_dir, self.task)

        for idx, img_path in enumerate(tqdm(image_paths, desc="DynamicTile")):
            image = cv2.imread(str(img_path))
            if image is None:
                logger.warning("Failed to read %s, skipping", img_path)
                continue

            H, W = image.shape[:2]
            dets = self.predict(image, frame_id=idx)

            txt_path = output_dir / f"{img_path.stem}.txt"
            with open(txt_path, "w") as f:
                if self.task == "obb":
                    # OBB 格式: cls x1 y1 x2 y2 x3 y3 x4 y4 conf (归一化)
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
                    # detect 格式: cls x_center y_center w h conf (归一化)
                    for det in dets:
                        x1, y1, x2, y2, conf, cls_id = det
                        x_center = ((x1 + x2) / 2.0) / W
                        y_center = ((y1 + y2) / 2.0) / H
                        w_norm = (x2 - x1) / W
                        h_norm = (y2 - y1) / H
                        f.write(f"{int(cls_id)} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f} {conf:.6f}\n")

            # 每 50 帧清理一次缓存
            if (idx + 1) % 50 == 0:
                torch.cuda.empty_cache()

        # 保存指标
        self.save_metrics(str(output_dir / "tiling_metrics.json"))
        logger.info("Batch inference complete, results saved to %s", output_dir)

    # ── 指标保存 ──────────────────────────────────────────────────

    def save_metrics(self, metrics_path: str):
        """将指标写入 JSON 文件"""
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
        logger.info("Metrics saved to %s (%d frames)", metrics_path, len(self.metrics))
