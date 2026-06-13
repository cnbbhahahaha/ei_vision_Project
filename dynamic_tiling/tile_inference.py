"""
第4层：分块推理引擎
对一批分块执行 YOLO 推理，将检测结果坐标映射回全图坐标系，处理 OOM。
支持 detect (horizontal bbox) 和 obb (oriented bbox) 两种检测模式。
"""

import logging
import torch
import numpy as np

logger = logging.getLogger(__name__)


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

    def run(self, tiles: list[dict]) -> list[np.ndarray]:
        """
        对分块列表执行推理，返回全图坐标的检测结果。

        Args:
            tiles: image_slicer 输出的 tiles 列表

        Returns:
            list[np.ndarray]:
                detect 模式: 每个元素 shape (N, 6)，列 [x1,y1,x2,y2,conf,cls]
                obb 模式:    每个元素 shape (N, 10)，列 [x1,y1,x2,y2,x3,y3,x4,y4,conf,cls]
        """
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
                        conf=self.conf_threshold,
                        iou=self.iou_threshold,
                        verbose=False,
                        task=self.task,
                    )
            except torch.cuda.OutOfMemoryError:
                logger.error("OOM at tile %d/%d", i, len(tiles))
                raise TilingOOMError(detections_list, i)

            result = results[0]

            if self.task == "obb":
                if result.obb is not None and len(result.obb) > 0:
                    # 用 xyxyxyxy + conf + cls 构建 (M, 10) 数组
                    corners = result.obb.xyxyxyxy.cpu().numpy()  # (M, 4, 2)
                    flat_corners = corners.reshape(-1, 8)  # (M, 8)
                    conf = result.obb.conf.cpu().numpy().reshape(-1, 1)  # (M, 1)
                    cls = result.obb.cls.cpu().numpy().reshape(-1, 1)  # (M, 1)
                    arr = np.concatenate([flat_corners, conf, cls], axis=1)
                    # OBB 模式: 对全部 8 个坐标值 (列 0~7) 加 offset
                    for col in range(8):
                        arr[:, col] += x_off if col % 2 == 0 else y_off
                    detections_list.append(arr)
                else:
                    detections_list.append(np.empty((0, empty_cols), dtype=np.float32))
            else:
                # detect 模式
                if result.boxes is not None and len(result.boxes) > 0:
                    # shape (M, 6): [x1,y1,x2,y2,conf,cls]
                    arr = result.boxes.data.cpu().numpy().copy()
                    arr[:, 0] += x_off  # x1
                    arr[:, 1] += y_off  # y1
                    arr[:, 2] += x_off  # x2
                    arr[:, 3] += y_off  # y2
                    detections_list.append(arr)
                else:
                    detections_list.append(np.empty((0, empty_cols), dtype=np.float32))

        return detections_list
