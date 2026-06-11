"""
第5层：跨块 NMS 融合器
对来自多个分块的全图坐标检测结果进行去重融合，输出最终检测结果。
两阶段 NMS：块内预处理 + 跨块去重。
"""

import numpy as np

TOP_K = 5000  # NMS 前置信度截断上限


def _iou_single(box1: np.ndarray, box2: np.ndarray) -> float:
    """计算两个 xyxy 框的 IoU"""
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


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """
    手写 numpy NMS，返回保留的索引数组。

    Args:
        boxes: (N, 4) xyxy 格式
        scores: (N,) 置信度
        iou_threshold: IoU 抑制阈值

    Returns:
        np.ndarray: 保留的索引 (dtype int)
    """
    if boxes.shape[0] == 0:
        return np.array([], dtype=np.int64)

    # 按 score 降序排列
    order = np.argsort(scores)[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        # 计算当前框与剩余框的 IoU
        ious = np.array([_iou_single(boxes[i], boxes[j]) for j in order[1:]])
        mask = ious <= iou_threshold
        order = order[1:][mask]

    return np.array(keep, dtype=np.int64)


def merge_tiles(
    detections_list: list[np.ndarray],
    overlap_iou_threshold: float = 0.7,
    final_iou_threshold: float = 0.5,
) -> np.ndarray:
    """
    跨块 NMS 融合：块内预处理 + 全局 NMS。

    Args:
        detections_list: list of (N_i, 6) xyxy+conf+cls
        overlap_iou_threshold: 重叠区跨块去重 IoU 阈值（暂保留，阶段2使用 final_iou）
        final_iou_threshold: 最终全局 NMS IoU 阈值

    Returns:
        np.ndarray: shape (K, 6)，融合后检测结果
    """
    if not detections_list:
        return np.empty((0, 6), dtype=np.float32)

    # ── 阶段1：块内 NMS ──
    after_intra = []
    for dets in detections_list:
        if dets.shape[0] == 0:
            after_intra.append(dets)
            continue

        # 按类别分组做 NMS
        classes = np.unique(dets[:, 5])
        keep_indices = []
        for cls_id in classes:
            cls_mask = dets[:, 5] == cls_id
            cls_dets = dets[cls_mask]
            cls_boxes = cls_dets[:, :4]
            cls_scores = cls_dets[:, 4]
            keep = nms_numpy(cls_boxes, cls_scores, final_iou_threshold)
            orig_indices = np.where(cls_mask)[0][keep]
            keep_indices.extend(orig_indices.tolist())

        if keep_indices:
            after_intra.append(dets[sorted(keep_indices)])
        else:
            after_intra.append(np.empty((0, 6), dtype=np.float32))

    # ── 阶段2：跨块全局 NMS ──
    all_dets = np.vstack([d for d in after_intra if d.shape[0] > 0])
    if all_dets.shape[0] == 0:
        return np.empty((0, 6), dtype=np.float32)

    # 置信度截断
    if all_dets.shape[0] > TOP_K:
        top_indices = np.argsort(all_dets[:, 4])[::-1][:TOP_K]
        all_dets = all_dets[top_indices]

    # 按置信度降序
    order = np.argsort(all_dets[:, 4])[::-1]
    all_dets = all_dets[order]

    # 全局 NMS
    boxes = all_dets[:, :4]
    scores = all_dets[:, 4]
    keep = nms_numpy(boxes, scores, final_iou_threshold)

    return all_dets[keep]
