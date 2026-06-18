"""
第5层：跨块 WBF 融合器
对来自多个分块的全图坐标检测结果进行去重融合，输出最终检测结果。
使用按类别的 Weighted Box Fusion，避免块边缘目标被传统 NMS 截断。
支持 detect (水平框) 和 obb (旋转框) 两种模式。

OBB IoU 使用 cv2.rotatedRectangleIntersection (C++ 实现) 替代手写几何算法，
性能提升 100-1000 倍。
"""

import cv2
import numpy as np
import torch

TOP_K = 5000  # NMS 前置信度截断上限


# ── 旋转框 IoU (OpenCV 加速) ────────────────────────────────────

def _obb_to_rotated_rect(box: np.ndarray):
    """将 8 值 OBB 角点 [x1,y1,x2,y2,x3,y3,x4,y4] 转为 cv2 旋转矩形"""
    points = box.reshape(4, 2).astype(np.float32)
    return cv2.minAreaRect(points)


def _iou_obb(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    计算两个 OBB 旋转框的 IoU，使用 cv2.rotatedRectangleIntersection。
    每个 box 是 8 个值的数组: [x1,y1,x2,y2,x3,y3,x4,y4]
    """
    rect1 = _obb_to_rotated_rect(box1)
    rect2 = _obb_to_rotated_rect(box2)

    ret, intersection = cv2.rotatedRectangleIntersection(rect1, rect2)
    if ret == cv2.INTERSECT_NONE:
        return 0.0

    inter_area = cv2.contourArea(intersection)

    # 用 cv2.boxPoints + contourArea 求旋转矩形面积
    area1 = cv2.contourArea(cv2.boxPoints(rect1))
    area2 = cv2.contourArea(cv2.boxPoints(rect2))

    union_area = area1 + area2 - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


# ── 水平框 IoU ──────────────────────────────────────────────────

def _iou_xyxy(box1: np.ndarray, box2: np.ndarray) -> float:
    """计算两个 xyxy 水平框的 IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def _iou_single(box1: np.ndarray, box2: np.ndarray, task: str = "detect") -> float:
    """计算两个框的 IoU，按 task 分派。"""
    if task == "obb":
        return _iou_obb(box1, box2)
    else:
        return _iou_xyxy(box1, box2)


# ── 向量化 IoU (detect 模式) ─────────────────────────────────────

def _iou_xyxy_vectorized(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """
    向量化计算一个框与多个框的 IoU (detect 模式)。
    box: (4,) xyxy
    others: (M, 4) xyxy
    返回: (M,) IoU 数组
    """
    ix1 = np.maximum(box[0], others[:, 0])
    iy1 = np.maximum(box[1], others[:, 1])
    ix2 = np.minimum(box[2], others[:, 2])
    iy2 = np.minimum(box[3], others[:, 3])

    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    union = area + areas - inter
    union = np.where(union <= 0, 1e-10, union)
    return inter / union


# ── WBF ──────────────────────────────────────────────────────────

def wbf_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    task: str = "detect",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Weighted Box Fusion。

    Args:
        boxes: detect 模式 (N, 4) xyxy 格式；obb 模式 (N, 8) 四角点格式
        scores: (N,) 置信度
        iou_threshold: IoU 聚类阈值
        task: "detect" 或 "obb"

    Returns:
        tuple[np.ndarray, np.ndarray]:
            融合后的 boxes 和 scores
    """
    box_dim = 8 if task == "obb" else 4
    if boxes.shape[0] == 0:
        return (
            np.empty((0, box_dim), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    boxes = boxes.astype(np.float32, copy=False)
    scores = scores.astype(np.float32, copy=False)

    active_indices = list(range(len(scores)))
    fused_boxes = []
    fused_scores = []

    while active_indices:
        active_array = np.asarray(active_indices, dtype=np.int64)
        max_pos = int(np.argmax(scores[active_array]))
        i = active_indices[max_pos]

        if task == "obb":
            ious = np.array(
                [_iou_obb(boxes[i], boxes[j]) for j in active_indices],
                dtype=np.float32,
            )
        else:
            ious = _iou_xyxy_vectorized(boxes[i], boxes[active_array])

        cluster_mask = ious > iou_threshold
        cluster_indices = active_array[cluster_mask]
        cluster_boxes = boxes[cluster_indices]
        cluster_scores = scores[cluster_indices]

        new_box = np.average(cluster_boxes, axis=0, weights=cluster_scores)
        cluster_size = len(cluster_scores)
        new_score = min(
            1.0,
            (float(np.sum(cluster_scores)) / cluster_size)
            * (1.0 + (cluster_size - 1) / cluster_size),
        )

        fused_boxes.append(new_box.astype(np.float32, copy=False))
        fused_scores.append(np.float32(new_score))

        clustered = set(cluster_indices.tolist())
        active_indices = [idx for idx in active_indices if idx not in clustered]

    return np.vstack(fused_boxes), np.asarray(fused_scores, dtype=np.float32)


# ── NMS（保留兼容性） ─────────────────────────────────────────────

def nms_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    task: str = "detect",
) -> np.ndarray:
    """
    NMS，返回保留的索引数组。

    Args:
        boxes: detect 模式 (N, 4) xyxy 格式；obb 模式 (N, 8) 四角点格式
        scores: (N,) 置信度
        iou_threshold: IoU 抑制阈值
        task: "detect" 或 "obb"

    Returns:
        np.ndarray: 保留的索引 (dtype int)
    """
    n = boxes.shape[0]
    if n == 0:
        return np.array([], dtype=np.int64)
    if n == 1:
        return np.array([0], dtype=np.int64)

    order = np.argsort(scores)[::-1]

    if task == "obb":
        # 预计算所有 OBB rect + 面积 + AABB (用于快速拒绝)
        rects = []
        rect_areas = np.zeros(n, dtype=np.float32)
        aabbs = np.zeros((n, 4), dtype=np.float32)  # [x1, y1, x2, y2]
        for i in range(n):
            r = _obb_to_rotated_rect(boxes[i])
            rects.append(r)
            rect_areas[i] = cv2.contourArea(cv2.boxPoints(r))
            aabbs[i] = [boxes[i, 0::2].min(), boxes[i, 1::2].min(),
                        boxes[i, 0::2].max(), boxes[i, 1::2].max()]

        keep = []
        suppressed = np.zeros(n, dtype=bool)

        for idx in range(n):
            i = order[idx]
            if suppressed[i]:
                continue
            keep.append(i)

            remaining = order[idx + 1:]
            if len(remaining) == 0:
                break

            a_i = aabbs[i]
            for j in remaining:
                if suppressed[j]:
                    continue
                # AABB 快速拒绝
                a_j = aabbs[j]
                if a_i[2] <= a_j[0] or a_j[2] <= a_i[0] or a_i[3] <= a_j[1] or a_j[3] <= a_i[1]:
                    continue
                ret, intersection = cv2.rotatedRectangleIntersection(rects[i], rects[j])
                if ret == cv2.INTERSECT_NONE:
                    continue
                inter_area = cv2.contourArea(intersection)
                union = rect_areas[i] + rect_areas[j] - inter_area
                if union > 0 and inter_area / union > iou_threshold:
                    suppressed[j] = True

        return np.array(keep, dtype=np.int64)

    else:
        # detect 模式：向量化 IoU
        keep = []
        suppressed = np.zeros(n, dtype=bool)

        for idx in range(n):
            i = order[idx]
            if suppressed[i]:
                continue
            keep.append(i)

            remaining = order[idx + 1:]
            if len(remaining) == 0:
                break

            # 过滤掉已抑制的
            active = remaining[~suppressed[remaining]]
            if len(active) == 0:
                break

            ious = _iou_xyxy_vectorized(boxes[i], boxes[active])
            to_suppress = active[ious > iou_threshold]
            suppressed[to_suppress] = True

        return np.array(keep, dtype=np.int64)


# ── merge_tiles ──────────────────────────────────────────────────

def merge_tiles(
    detections_list: list[np.ndarray],
    overlap_iou_threshold: float = 0.7,
    final_iou_threshold: float = 0.5,
    task: str = "detect",
) -> np.ndarray:
    """
    跨块 WBF 融合：按类别执行全局 Weighted Box Fusion。

    Args:
        detections_list: list of (N_i, 6) 或 (N_i, 10)
            detect: [x1,y1,x2,y2,conf,cls]  (conf=col4, cls=col5)
            obb:    [x1,y1,x2,y2,x3,y3,x4,y4,conf,cls]  (conf=col8, cls=col9)
        overlap_iou_threshold: WBF 聚类 IoU 阈值
        final_iou_threshold: 为兼容旧接口保留，当前未使用
        task: "detect" 或 "obb"

    Returns:
        np.ndarray: 融合后检测结果，shape 与输入列数一致
    """
    if not detections_list:
        cols = 10 if task == "obb" else 6
        return np.empty((0, cols), dtype=np.float32)

    num_cols = detections_list[0].shape[1]
    conf_idx = 8 if task == "obb" else 4
    cls_idx = 9 if task == "obb" else 5

    # 过滤空块
    non_empty = [d for d in detections_list if d.shape[0] > 0]
    if not non_empty:
        return np.empty((0, num_cols), dtype=np.float32)

    # 合并所有 tile 的检测
    all_dets = np.vstack(non_empty)

    # 置信度截断
    if all_dets.shape[0] > TOP_K:
        top_indices = np.argsort(all_dets[:, conf_idx])[::-1][:TOP_K]
        all_dets = all_dets[top_indices]

    # 全局 WBF（按类别独立执行以避免跨类融合）
    classes = np.unique(all_dets[:, cls_idx])
    fused_results = []
    for cls_id in classes:
        cls_mask = all_dets[:, cls_idx] == cls_id
        cls_dets = all_dets[cls_mask]
        cls_scores = cls_dets[:, conf_idx]

        if task == "obb":
            cls_boxes = cls_dets[:, :8]
        else:
            cls_boxes = cls_dets[:, :4]
        fused_boxes, fused_scores = wbf_numpy(
            cls_boxes,
            cls_scores,
            overlap_iou_threshold,
            task,
        )

        if fused_boxes.shape[0] == 0:
            continue

        cls_column = np.full(
            (fused_boxes.shape[0], 1),
            cls_id,
            dtype=np.float32,
        )
        fused_cls = np.hstack(
            [
                fused_boxes.astype(np.float32, copy=False),
                fused_scores[:, None].astype(np.float32, copy=False),
                cls_column,
            ]
        )
        fused_results.append(fused_cls)

    if not fused_results:
        return np.empty((0, num_cols), dtype=np.float32)

    result = np.vstack(fused_results).astype(np.float32, copy=False)
    # 按置信度降序
    result = result[np.argsort(result[:, conf_idx])[::-1]]
    return result


def _nms_detect_fast(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """detect 模式优先走 torch NMS，失败时回退 numpy 实现。"""
    if boxes.shape[0] == 0:
        return np.array([], dtype=np.int64)
    if boxes.shape[0] == 1:
        return np.array([0], dtype=np.int64)

    try:
        keep = torch.ops.torchvision.nms(
            torch.from_numpy(boxes.astype(np.float32, copy=False)),
            torch.from_numpy(scores.astype(np.float32, copy=False)),
            iou_threshold,
        )
        return keep.cpu().numpy().astype(np.int64, copy=False)
    except (AttributeError, RuntimeError):
        return nms_numpy(boxes, scores, iou_threshold, task="detect")
