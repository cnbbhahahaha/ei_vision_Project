"""
第4层：分块推理引擎
对一批分块执行 YOLO 推理，将检测结果坐标映射回全图坐标系，处理 OOM。
支持 detect (horizontal bbox) 和 obb (oriented bbox) 两种检测模式。

当 tiles > 1 时，自动将多个 crop 拼接为 batch tensor 一次前向，
OOM 时自动回退到逐个串行推理。

修改记录：
  - v1.1: 新增 _batch_inference 批处理前向，性能提升 3-5x
  - v1.0: 原始串行推理
"""

import logging

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

MAX_BATCH_TILES = 8  # 单 batch 最大 tile 数，超出回退串行，防止显存碎片


class TilingOOMError(Exception):
    """分块推理时发生 OOM 的自定义异常"""

    def __init__(self, completed_detections: list, failed_tile_index: int):
        super().__init__(
            f"OOM at tile index {failed_tile_index}, "
            f"{len(completed_detections)} tiles completed"
        )
        self.completed_detections = completed_detections
        self.failed_tile_index = failed_tile_index


class TileInferenceEngine:
    """分块推理引擎 —— 对 tiles 执行 YOLO 推理并映射坐标"""

    def __init__(
        self,
        model,
        device: torch.device,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        task: str = "detect",
    ):
        """
        Args:
            model: YOLO 模型实例
            device: torch device
            conf_threshold: 置信度阈值
            iou_threshold: IoU 阈值
            task: "detect" (水平框) 或 "obb" (旋转框)
        """
        self.model = model
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.task = task

    def _resolve_tile_imgsz(self, tile: dict) -> int:
        """运行时将网络输入尺寸固定为当前 tile 尺寸。"""
        crop = tile["crop"]
        return max(crop.shape[:2])

    # ── 公开接口 ──────────────────────────────────────────────────

    def run(self, tiles: list[dict]) -> list[np.ndarray]:
        """
        对分块列表执行推理，返回全图坐标的检测结果。
        当 tiles > 1 时优先使用 batch 前向，OOM 时回退串行。

        Args:
            tiles: image_slicer 输出的 tiles 列表

        Returns:
            list[np.ndarray]:
                detect 模式: 每个元素 shape (N, 6)，列 [x1,y1,x2,y2,conf,cls]
                obb 模式:    每个元素 shape (N, 10)，列 [x1,y1,x2,y2,x3,y3,x4,y4,conf,cls]
        """
        if not tiles:
            return []

        # 单 tile 无 batch 收益，直接串行
        if len(tiles) == 1:
            return self._serial_inference(tiles)

        # TensorRT engine 使用静态 batch=1，不允许 batch 推理
        if isinstance(self.model.model, str) and self.model.model.endswith(".engine"):
            return self._serial_inference(tiles)

        if len(tiles) > MAX_BATCH_TILES:
            return self._chunked_batch_inference(tiles)

        return self._run_batched_or_serial(tiles)

    def _run_batched_or_serial(self, tiles: list[dict]) -> list[np.ndarray]:
        """优先 batch，单次 batch OOM 时仅对当前 tiles 回退串行。"""
        try:
            return self._batch_inference(tiles)
        except torch.cuda.OutOfMemoryError:
            logger.warning(
                "Batch inference OOM (%d tiles, size=%d), falling back to serial",
                len(tiles),
                tiles[0]["crop"].shape[0] if tiles else 0,
            )
            torch.cuda.empty_cache()
            return self._serial_inference(tiles)

    def _chunked_batch_inference(self, tiles: list[dict]) -> list[np.ndarray]:
        """
        将大于 MAX_BATCH_TILES 的 tiles 按固定 chunk 分段 batch，
        避免 9+ tiles 整帧退化为完全串行。
        """
        logger.debug(
            "%d tiles exceeds MAX_BATCH_TILES=%d, using chunked batch",
            len(tiles), MAX_BATCH_TILES,
        )
        detections_list: list[np.ndarray] = []

        for start in range(0, len(tiles), MAX_BATCH_TILES):
            chunk = tiles[start:start + MAX_BATCH_TILES]
            detections_list.extend(self._run_batched_or_serial(chunk))

        return detections_list

    # ── 批处理推理 (batch) ───────────────────────────────────────

    def _batch_inference(self, tiles: list[dict]) -> list[np.ndarray]:
        """
        将所有 tile 的 crop 缩放到模型 imgsz 后拼接为 (B, 3, imgsz, imgsz) tensor，
        一次前向。检测结果坐标从 imgsz 缩放回原始 tile 尺寸后加偏移。

        预处理路径与 ultralytics 内部一致：resize→BGR→RGB, uint8→float32/255, HWC→CHW。
        """
        # 将 batch/serial 路径统一绑定到当前 tile_size，避免与离线标定脱钩。
        imgsz = self._resolve_tile_imgsz(tiles[0])

        batch_images = np.empty((len(tiles), imgsz, imgsz, 3), dtype=np.uint8)
        scale_factors = []  # 每个 tile 从 imgsz 到原始尺寸的缩放比
        for i, tile in enumerate(tiles):
            crop = tile["crop"]  # (H, W, 3) uint8 BGR
            orig_h, orig_w = crop.shape[:2]
            tile_imgsz = self._resolve_tile_imgsz(tile)
            if tile_imgsz != imgsz:
                raise ValueError("All tiles in a batch must share the same tile size")

            if orig_h == imgsz and orig_w == imgsz:
                batch_images[i] = crop
            else:
                batch_images[i] = cv2.resize(
                    crop, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR
                )
            scale_factors.append((orig_w / imgsz, orig_h / imgsz))

        # 与模型 dtype 对齐（FP16 模式时自动转换；TensorRT engine 跳过）
        model_dtype = torch.float32
        try:
            model_dtype = next(self.model.model.parameters()).dtype
        except (AttributeError, StopIteration):
            pass  # TensorRT engine — 引擎内部处理 dtype 转换

        batch_rgb = np.ascontiguousarray(batch_images[..., ::-1].transpose(0, 3, 1, 2))
        batch = torch.from_numpy(batch_rgb).to(
            device=self.device,
            dtype=model_dtype,
            non_blocking=True,
        )
        batch = batch.div_(255.0)

        with torch.no_grad():
            results = self.model(
                batch,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
                task=self.task,
            )

        # 逐个解析结果 + 坐标缩放 + 偏移
        return self._parse_results(results, tiles, scale_factors)

    # ── 串行推理 (fallback) ──────────────────────────────────────

    def _serial_inference(self, tiles: list[dict]) -> list[np.ndarray]:
        """逐个 tile 推理，OOM 时抛出 TilingOOMError"""
        detections_list: list[np.ndarray] = []
        empty_cols = 10 if self.task == "obb" else 6

        for i, tile in enumerate(tiles):
            crop = tile["crop"]
            x_off = tile["x_offset"]
            y_off = tile["y_offset"]

            try:
                with torch.no_grad():
                    results = self.model(
                        crop,
                        imgsz=self._resolve_tile_imgsz(tile),
                        conf=self.conf_threshold,
                        iou=self.iou_threshold,
                        verbose=False,
                        task=self.task,
                    )
            except torch.cuda.OutOfMemoryError:
                logger.error("OOM at tile %d/%d", i, len(tiles))
                raise TilingOOMError(detections_list, i)

            result = results[0]
            detections_list.append(
                self._detection_to_array(result, x_off, y_off, empty_cols)
            )

        return detections_list

    # ── 解析辅助 ──────────────────────────────────────────────────

    def _parse_results(
        self,
        results: list,
        tiles: list[dict],
        scale_factors: list[tuple[float, float]] | None = None,
    ) -> list[np.ndarray]:
        """将 batch 推理的 results[i] 逐个解析为全图坐标数组"""
        detections_list: list[np.ndarray] = []
        empty_cols = 10 if self.task == "obb" else 6

        for i, tile in enumerate(tiles):
            result = results[i]
            x_off = tile["x_offset"]
            y_off = tile["y_offset"]
            scale_x, scale_y = scale_factors[i] if scale_factors else (1.0, 1.0)
            detections_list.append(
                self._detection_to_array(result, x_off, y_off, empty_cols, scale_x, scale_y)
            )

        return detections_list

    def _detection_to_array(
        self,
        result,
        x_off: int,
        y_off: int,
        empty_cols: int,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> np.ndarray:
        """将单个 result 解析为 numpy 数组，缩放后应用坐标偏移"""
        if self.task == "obb":
            if result.obb is not None and len(result.obb) > 0:
                corners = result.obb.xyxyxyxy.cpu().numpy()  # (M, 4, 2)
                flat_corners = corners.reshape(-1, 8)  # (M, 8)
                conf = result.obb.conf.cpu().numpy().reshape(-1, 1)  # (M, 1)
                cls = result.obb.cls.cpu().numpy().reshape(-1, 1)  # (M, 1)
                arr = np.concatenate([flat_corners, conf, cls], axis=1)
                # 缩放 + 8 个坐标值加 offset
                for col in range(8):
                    arr[:, col] *= scale_x if col % 2 == 0 else scale_y
                    arr[:, col] += x_off if col % 2 == 0 else y_off
                return arr
            else:
                return np.empty((0, empty_cols), dtype=np.float32)
        else:
            if result.boxes is not None and len(result.boxes) > 0:
                arr = result.boxes.data.cpu().numpy().copy()
                arr[:, 0] = arr[:, 0] * scale_x + x_off
                arr[:, 1] = arr[:, 1] * scale_y + y_off
                arr[:, 2] = arr[:, 2] * scale_x + x_off
                arr[:, 3] = arr[:, 3] * scale_y + y_off
                return arr
            else:
                return np.empty((0, empty_cols), dtype=np.float32)
