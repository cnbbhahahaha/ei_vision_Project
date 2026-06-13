"""
第2层：分块尺寸决策器
根据可用显存预算，计算最优 tile_size 和 overlap_ratio。
支持离线标定 + 在线查表两种模式。
"""

import json
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

CALIBRATION_PATH = Path(__file__).parent / "tile_vram_calibration.json"
CALIBRATION_PATH_OBB = Path(__file__).parent / "tile_vram_calibration_obb.json"

DEFAULT_CALIBRATION_SIZES = [320, 416, 512, 640, 768, 960, 1024, 1280, 1536]


def get_calibration_path(task: str = "detect") -> Path:
    """根据 task 返回对应的校准文件路径"""
    if task == "obb":
        return CALIBRATION_PATH_OBB
    return CALIBRATION_PATH


# ── 离线标定 ──────────────────────────────────────────────────────

def calibrate(model, calibration_sizes=None, calibration_path=None) -> dict:
    """离线标定：对每个 tile_size 测量峰值显存"""
    if calibration_sizes is None:
        calibration_sizes = DEFAULT_CALIBRATION_SIZES
    if calibration_path is None:
        calibration_path = CALIBRATION_PATH

    device = next(model.model.parameters()).device
    table: dict[int, float] = {}

    logger.info("Starting VRAM calibration for tile sizes: %s", calibration_sizes)

    for size in calibration_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        dummy = torch.randn(1, 3, size, size, device=device)

        with torch.no_grad():
            _ = model(dummy, verbose=False)

        peak_bytes = torch.cuda.max_memory_allocated(device)
        peak_mb = peak_bytes / (1024 * 1024)

        # 扣除 dummy 本身的显存
        dummy_mb = dummy.element_size() * dummy.numel() / (1024 * 1024)
        net_peak_mb = max(0.0, peak_mb - dummy_mb)

        table[size] = round(net_peak_mb, 2)
        logger.info("  tile_size=%d  ->  peak_vram=%.1f MB", size, net_peak_mb)

    # 保存 JSON
    with open(calibration_path, "w") as f:
        json.dump({str(k): v for k, v in table.items()}, f, indent=2)

    logger.info("Calibration saved to %s", calibration_path)
    return table


def load_calibration_table(calibration_path=None) -> dict | None:
    """加载校准表，文件不存在返回 None"""
    if calibration_path is None:
        calibration_path = CALIBRATION_PATH
    if calibration_path.exists():
        with open(calibration_path) as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}
    return None


# ── overlap_ratio 计算 ────────────────────────────────────────────

def _overlap_for_tile(tile_size: int) -> float:
    """根据 tile_size 返回推荐的 overlap_ratio"""
    if tile_size >= 1280:
        return 0.05
    elif tile_size >= 1024:
        return 0.10
    elif tile_size >= 640:
        return 0.15
    else:
        return 0.20


# ── 在线查表决策 ──────────────────────────────────────────────────

def calculate_tile_params(
    available_budget_mb: float,
    calibration_table: dict,
    model_const_vram_mb: float = 200.0,
    min_tile_size: int = 320,
    max_tile_size: int = 1600,
    tile_size_step: int = 32,
) -> tuple:
    """
    根据可用显存预算计算最优 (tile_size, overlap_ratio)。

    Returns:
        (tile_size: int, overlap_ratio: float)
    """
    # 校准表中的峰值显存需加上模型常量占用
    effective_budget = available_budget_mb - model_const_vram_mb

    if effective_budget <= 0:
        logger.warning(
            "Effective budget <= 0 (%.1f MB), using minimum tile", effective_budget
        )
        return (min_tile_size, _overlap_for_tile(min_tile_size))

    # 按 tile_size 升序排序校准点
    sizes = sorted(calibration_table.keys())
    peaks = [calibration_table[s] for s in sizes]

    # 找最大满足预算的 tile_size
    candidates = [s for s, p in zip(sizes, peaks) if p <= effective_budget]

    if not candidates:
        logger.warning(
            "budget too low (%.1f MB), using minimum tile and max overlap, "
            "consider fallback to resize",
            effective_budget,
        )
        return (min_tile_size, _overlap_for_tile(min_tile_size))

    chosen = candidates[-1]

    # 线性插值：如果可用预算在两个校准点之间，尝试向上插值
    if chosen < max(sizes):
        idx = sizes.index(chosen)
        if idx + 1 < len(sizes):
            next_size = sizes[idx + 1]
            chosen_peak = peaks[idx]
            next_peak = peaks[idx + 1]
            if chosen_peak < next_peak:
                # 线性插值
                ratio = (effective_budget - chosen_peak) / (next_peak - chosen_peak)
                interpolated = chosen + ratio * (next_size - chosen)
                # 向下取整到 step 倍数
                tile_size = int(interpolated) // tile_size_step * tile_size_step
                chosen = max(chosen, min(tile_size, next_size))

    # 确保是 step 的倍数
    tile_size = chosen // tile_size_step * tile_size_step

    # 限制范围
    tile_size = max(min_tile_size, min(tile_size, max_tile_size))

    overlap_ratio = _overlap_for_tile(tile_size)

    logger.debug(
        "calculate_tile_params: budget=%.1f MB -> tile_size=%d, overlap=%.2f",
        available_budget_mb,
        tile_size,
        overlap_ratio,
    )

    return (tile_size, overlap_ratio)
