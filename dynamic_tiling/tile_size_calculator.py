"""
第2层：分块尺寸决策器
根据可用显存预算，计算最优 tile_size 和 overlap_ratio。
支持离线标定 + 在线查表两种模式。
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

CALIBRATION_PATH = Path(__file__).parent / "tile_vram_calibration.json"
CALIBRATION_PATH_OBB = Path(__file__).parent / "tile_vram_calibration_obb.json"

DEFAULT_CALIBRATION_SIZES = [320, 416, 512, 640, 768, 960, 1024, 1280, 1536, 1920, 2048, 2560]


def get_calibration_path(task: str = "detect") -> Path:
    """根据 task 返回对应的校准文件路径"""
    if task == "obb":
        return CALIBRATION_PATH_OBB
    return CALIBRATION_PATH


def sanitize_calibration_table(calibration_table: dict) -> dict[int, float]:
    """
    将校准表规范化为按 tile_size 递增、峰值显存单调不下降的形式。

    标定过程会受到 CUDA allocator 预热和瞬时波动影响，原始测量值可能出现
    `tile_size` 增大但峰值显存变小的噪声点。决策器的查表逻辑要求表项近似单调，
    因此这里用累计最大值构造单调包络，避免预算决策被异常点提前截断。
    """
    normalized = {
        int(size): round(float(peak_mb), 2)
        for size, peak_mb in calibration_table.items()
    }
    items = sorted(normalized.items())
    sanitized: dict[int, float] = {}
    running_peak = 0.0

    for size, peak_mb in items:
        running_peak = max(running_peak, peak_mb)
        if running_peak > peak_mb:
            logger.warning(
                "Calibration peak adjusted for monotonicity: tile_size=%d %.2fMB -> %.2fMB",
                size,
                peak_mb,
                running_peak,
            )
        sanitized[size] = round(running_peak, 2)

    return sanitized


# ── 离线标定 ──────────────────────────────────────────────────────

def calibrate(model, calibration_sizes=None, calibration_path=None) -> dict:
    """离线标定：按真实推理路径对每个 tile_size 测量峰值显存"""
    if calibration_sizes is None:
        calibration_sizes = DEFAULT_CALIBRATION_SIZES
    if calibration_path is None:
        calibration_path = CALIBRATION_PATH

    if not torch.cuda.is_available():
        raise RuntimeError("VRAM calibration requires CUDA")

    table: dict[int, float] = {}

    logger.info("Starting VRAM calibration for tile sizes: %s", calibration_sizes)

    for size in calibration_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 使用 uint8 numpy 图像并显式传入 imgsz，确保走与运行时一致的预处理路径。
        dummy = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)

        with torch.no_grad():
            _ = model(dummy, imgsz=size, verbose=False)

        peak_bytes = torch.cuda.max_memory_allocated()
        peak_mb = peak_bytes / (1024 * 1024)

        table[size] = round(peak_mb, 2)
        logger.info("  tile_size=%d  ->  peak_vram=%.1f MB", size, peak_mb)

    table = sanitize_calibration_table(table)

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
        return sanitize_calibration_table(raw)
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


# ── 带滞后的有状态决策器 ────────────────────────────────────────

class TileSizeDecider:
    """
    带滞后的分块尺寸决策器。

    v1.3 改进（解决 tile_size 随小 budget 波动放大的问题）：
      - 仅使用离散校准点（禁用线性插值），消除 budget→tile 的放大器效应
      - 最小 budget 变化阈值：budget 变化不够大就不重新评估
      - 确认帧数：新 tile_size 需连续 N 帧一致才切换
      - 逐级升降：单帧最多变化 1 个校准档位
    """

    def __init__(
        self,
        calibration_table: dict,
        model_const_vram_mb: float = 200.0,
        min_tile_size: int = 320,
        max_tile_size: int = 2560,
        tile_size_step: int = 32,
        budget_smoothing_alpha: float = 0.3,
        min_budget_delta_mb: float = 500.0,
        confirm_frames: int = 5,
        hysteresis_ratio: float = 0.20,
    ):
        """
        Args:
            calibration_table: {tile_size: peak_vram_mb} 校准表
            model_const_vram_mb: 模型常量显存占用 (MB)
            min_tile_size: 最小 tile 尺寸
            max_tile_size: 最大 tile 尺寸
            tile_size_step: tile 尺寸步长（取整对齐）
            budget_smoothing_alpha: budget EWMA 平滑系数 (0~1)，越小越平滑
            min_budget_delta_mb: 触发重评估的最小 budget 变化量 (MB)
            confirm_frames: 新 tile_size 需连续出现的帧数才生效
            hysteresis_ratio: 升级/降级的滞回 margin 比例
        """
        self._calib_table = sanitize_calibration_table(calibration_table)
        self._model_const_vram_mb = model_const_vram_mb
        self._min_tile_size = min_tile_size
        self._max_tile_size = max_tile_size
        self._tile_size_step = tile_size_step
        self._min_budget_delta_mb = min_budget_delta_mb
        self._confirm_frames = max(1, confirm_frames)
        self._hysteresis_ratio = max(0.0, min(0.5, hysteresis_ratio))
        self._budget_alpha = max(0.0, min(1.0, budget_smoothing_alpha))

        # 校准表排序索引
        self._calib_sizes = sorted(self._calib_table.keys())
        self._calib_peaks = [self._calib_table[s] for s in self._calib_sizes]

        # 持久状态
        self._current_tile_size: int | None = None
        self._smoothed_budget: float | None = None
        self._budget_at_last_decision: float | None = None

        # 确认机制状态
        self._pending_direction: str | None = None  # 'up' or 'down'
        self._pending_count: int = 0

    # ── 公开接口 ──────────────────────────────────────────────────

    def decide(self, available_budget_mb: float) -> tuple[int, float]:
        """
        根据当前可用显存预算，返回带滞后的 (tile_size, overlap_ratio)。

        流程:
          1. EWMA 平滑 budget
          2. 检查 budget 变化是否足够大（min_budget_delta_mb）
          3. 从离散校准点计算理想 tile_size（无插值）
          4. 新 tile 需连续 confirm_frames 帧一致才切换
          5. 切换时限 ±1 校准档位
        """
        # ── Step 1: budget EWMA 平滑 ──
        if self._smoothed_budget is None:
            self._smoothed_budget = available_budget_mb
            self._budget_at_last_decision = available_budget_mb
        else:
            self._smoothed_budget = (
                self._budget_alpha * available_budget_mb
                + (1 - self._budget_alpha) * self._smoothed_budget
            )

        smooth_budget = self._smoothed_budget

        # ── 首帧直接决策 ──
        if self._current_tile_size is None:
            ideal = self._compute_ideal_tile(smooth_budget)
            self._current_tile_size = ideal
            self._budget_at_last_decision = smooth_budget
            self._pending_direction = None
            self._pending_count = 0
            overlap = _overlap_for_tile(self._current_tile_size)
            logger.debug(
                "TileSizeDecider[init]: budget=%.1f → tile=%d overlap=%.2f",
                smooth_budget, self._current_tile_size, overlap,
            )
            return (self._current_tile_size, overlap)

        # ── Step 2: budget 变化不足 → 跳过 ──
        budget_delta = abs(smooth_budget - self._budget_at_last_decision)
        if budget_delta < self._min_budget_delta_mb:
            overlap = _overlap_for_tile(self._current_tile_size)
            return (self._current_tile_size, overlap)

        # ── Step 3: 计算理想 tile_size（仅离散校准点）──
        ideal = self._compute_ideal_tile(smooth_budget)

        # ── Step 4: 理想值 = 当前值 → 重置确认 ──
        if ideal == self._current_tile_size:
            self._pending_direction = None
            self._pending_count = 0
            # 更新基线（budget 已经漂移但 tile 不需要变）
            self._budget_at_last_decision = smooth_budget
            overlap = _overlap_for_tile(self._current_tile_size)
            return (self._current_tile_size, overlap)

        # ── Step 5: 方向确认计数 ──
        # 只要 ideal 与 current 的相对方向一致就不重置，容忍 budget 漂移时 ideal 的连续变化
        new_dir = "up" if ideal > self._current_tile_size else "down"
        if new_dir == self._pending_direction:
            self._pending_count += 1
        else:
            self._pending_direction = new_dir
            self._pending_count = 1

        # ── Step 6: 确认帧数不足 → 等待 ──
        if self._pending_count < self._confirm_frames:
            overlap = _overlap_for_tile(self._current_tile_size)
            logger.debug(
                "TileSizeDecider[pending]: ideal=%d pending=%d/%d current=%d",
                ideal, self._pending_count, self._confirm_frames,
                self._current_tile_size,
            )
            return (self._current_tile_size, overlap)

        # ── Step 7: 确认通过 → 逐级切换 + 滞回 ──
        new_tile = self._apply_hysteresis(
            self._current_tile_size, self._pending_direction, smooth_budget
        )

        if new_tile != self._current_tile_size:
            logger.debug(
                "TileSizeDecider[switch]: %d → %d (budget=%.1f, confirmed %d frames dir=%s)",
                self._current_tile_size, new_tile, smooth_budget, self._pending_count,
                self._pending_direction,
            )

        self._current_tile_size = new_tile
        self._budget_at_last_decision = smooth_budget
        self._pending_direction = None
        self._pending_count = 0

        overlap = _overlap_for_tile(self._current_tile_size)
        return (self._current_tile_size, overlap)

    def reset(self):
        """重置所有状态（模型切换 / 场景切换后调用）"""
        self._current_tile_size = None
        self._smoothed_budget = None
        self._budget_at_last_decision = None
        self._pending_direction = None
        self._pending_count = 0

    # ── 内部方法 ──────────────────────────────────────────────────

    def _compute_ideal_tile(self, budget: float) -> int:
        """
        从平滑 budget 计算理想 tile_size。
        
        v1.3: 仅使用离散校准点，不做线性插值。
        原因：插值将 ~10MB budget 波动放大为 ~100px tile_size 变化（放大器效应），
        是震荡的根本推手。
        """
        effective = budget - self._model_const_vram_mb

        if effective <= 0:
            return self._min_tile_size

        # 找峰值 ≤ effective_budget 的最大校准点
        best = self._min_tile_size
        for s, p in zip(self._calib_sizes, self._calib_peaks):
            if p <= effective:
                best = s
            else:
                break

        return max(self._min_tile_size, min(best, self._max_tile_size))

    def _apply_hysteresis(
        self, current: int, direction: str, smooth_budget: float
    ) -> int:
        """
        应用滞回规则 + 逐级限制。

        Args:
            current: 当前 tile_size
            direction: 'up' 或 'down'，指示预算变化方向
            smooth_budget: EWMA 平滑后的预算

        规则：
          - 'up': 最多升 1 档，且需预算「舒服地」支持目标档
          - 'down': 最多降 1 档，且需预算「不舒服地」低于当前档
        """
        if direction == "up":
            next_step = self._next_calib_step(current, "up")
            if next_step is None:
                return current
            next_peak = self._calib_table[next_step]
            required = next_peak * (1 + self._hysteresis_ratio) + self._model_const_vram_mb
            if smooth_budget >= required:
                return next_step
            else:
                logger.debug(
                    "Upsize blocked: %d -> %d (budget %.1f < required %.1f)",
                    current, next_step, smooth_budget, required,
                )
                return current
        else:  # down
            next_step = self._next_calib_step(current, "down")
            if next_step is None:
                return current
            current_peak = self._calib_table[current]
            unsafe = current_peak * (1 - self._hysteresis_ratio) + self._model_const_vram_mb
            if smooth_budget < unsafe:
                return next_step
            else:
                logger.debug(
                    "Downsize blocked: %d -> %d (budget %.1f >= unsafe %.1f)",
                    current, next_step, smooth_budget, unsafe,
                )
                return current

    def _next_calib_step(self, current: int, direction: str) -> int | None:
        """
        返回 current 在校准表中向上/向下的下一档，不存在则返回 None。
        """
        if not self._calib_sizes:
            return None

        if current in self._calib_sizes:
            idx = self._calib_sizes.index(current)
        else:
            idx = -1
            for i, s in enumerate(self._calib_sizes):
                if s <= current:
                    idx = i
                else:
                    break

        if direction == "up":
            if idx + 1 < len(self._calib_sizes):
                return self._calib_sizes[idx + 1]
        else:
            if idx > 0:
                return self._calib_sizes[idx - 1]
            elif idx == -1 and self._calib_sizes:
                return None

        return None


# ── 在线查表决策（无状态）───────────────────────────────────────

def calculate_tile_params(
    available_budget_mb: float,
    calibration_table: dict,
    model_const_vram_mb: float = 200.0,
    min_tile_size: int = 320,
    max_tile_size: int = 2560,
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
