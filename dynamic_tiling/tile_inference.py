"""
第4层：分块推理引擎
对一批分块执行 YOLO 推理，将检测结果坐标映射回全图坐标系，处理 OOM。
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
    ):
        self.model = model
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def run(self, tiles: list[dict]) -> list[np.ndarray]:
        """
        对分块列表执行推理，返回全图坐标的检测结果。

        Args:
            tiles: image_slicer 输出的 tiles 列表

        Returns:
            list[np.ndarray]: 每个元素 shape (N, 6)，列 [x1,y1,x2,y2,conf,cls]
        """
        detections_list: list[np.ndarray] = []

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
                    )
            except torch.cuda.OutOfMemoryError:
                logger.error("OOM at tile %d/%d", i, len(tiles))
                raise TilingOOMError(detections_list, i)

            result = results[0]
            if result.boxes is not None and len(result.boxes) > 0:
                boxes_data = result.boxes.data  # shape (M, 6): [x1,y1,x2,y2,conf,cls]
                arr = boxes_data.cpu().numpy().copy()

                # 映射坐标到全图
                arr[:, 0] += x_off  # x1
                arr[:, 1] += y_off  # y1
                arr[:, 2] += x_off  # x2
                arr[:, 3] += y_off  # y2

                detections_list.append(arr)
            else:
                detections_list.append(np.empty((0, 6), dtype=np.float32))

        return detections_list
