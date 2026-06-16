"""
第3层：图像切片器
给定一张 numpy 图像、tile_size、overlap_ratio，生成所有分块及其在全图中的坐标偏移。
"""

import cv2
import numpy as np

PAD_COLOR = (114, 114, 114)  # YOLO 标准灰度填充


def slice_image(image: np.ndarray, tile_size: int, overlap_ratio: float) -> list[dict]:
    """
    将图像切分为重叠的正方形分块。

    Args:
        image: np.ndarray, shape (H, W, 3), dtype uint8, BGR
        tile_size: 正方形分块的边长
        overlap_ratio: 相邻块重叠比例，如 0.10 表示 10%

    Returns:
        list[dict]: 每个 dict 包含 crop, x_offset, y_offset, is_edge
    """
    H, W = image.shape[:2]
    stride = int(tile_size * (1.0 - overlap_ratio))

    # ── 双边都小于 tile 时，填充后返回单块 ──
    # 如果只有一边小于 tile，仍应进入常规切片逻辑，确保输出保持 square tile。
    if H < tile_size and W < tile_size:
        pad_h = max(0, tile_size - H)
        pad_w = max(0, tile_size - W)
        padded = cv2.copyMakeBorder(
            image, 0, pad_h, 0, pad_w,
            cv2.BORDER_CONSTANT, value=PAD_COLOR,
        )
        return [{
            "crop": padded.copy(),
            "x_offset": 0,
            "y_offset": 0,
            "is_edge": True,
        }]

    tiles = []

    # 生成 y 方向起始坐标
    y_starts = []
    y = 0
    while y + tile_size <= H:
        y_starts.append(y)
        y += stride
    # 最后一块向右上对齐（确保覆盖边界）
    last_y = max(0, H - tile_size)
    if last_y != y_starts[-1] if y_starts else True:
        y_starts.append(last_y)

    # 去重 + 排序
    y_starts = sorted(set(y_starts))

    # 生成 x 方向起始坐标
    x_starts = []
    x = 0
    while x + tile_size <= W:
        x_starts.append(x)
        x += stride
    last_x = max(0, W - tile_size)
    if last_x != x_starts[-1] if x_starts else True:
        x_starts.append(last_x)
    x_starts = sorted(set(x_starts))

    for y0 in y_starts:
        for x0 in x_starts:
            # 计算合法裁剪区域
            y1 = min(y0 + tile_size, H)
            x1 = min(x0 + tile_size, W)
            crop_roi = image[y0:y1, x0:x1]

            is_edge = (y1 - y0 < tile_size) or (x1 - x0 < tile_size)

            if is_edge:
                # 填充到 tile_size
                pad_bottom = tile_size - (y1 - y0)
                pad_right = tile_size - (x1 - x0)
                crop = cv2.copyMakeBorder(
                    crop_roi, 0, pad_bottom, 0, pad_right,
                    cv2.BORDER_CONSTANT, value=PAD_COLOR,
                )
            else:
                crop = crop_roi.copy()

            tiles.append({
                "crop": crop,
                "x_offset": x0,
                "y_offset": y0,
                "is_edge": is_edge,
            })

    return tiles
