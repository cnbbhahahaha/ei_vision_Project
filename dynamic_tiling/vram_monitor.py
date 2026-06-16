"""
第1层：显存探针
使用 pynvml + torch.cuda 双源读取 GPU 显存信息，
计算当前可用于分块推理的安全显存预算。

v1.1 修复：
  - budget 公式改用 pynvml.free 直接计算，消除 cache_reclaimable 二次计数
  - 新增 EWMA 抗抖动平滑（smoothing_alpha）
  - safety_margin 改为总显存的百分比（自适应不同 GPU）
  - 新增 probe_light() 轻量接口
  - 新增异常值拒绝（used > total、突变检测）
  - TensorRT 模式下 torch 统计为 0 时自动适配
"""

import logging
import torch

logger = logging.getLogger(__name__)

# ── pynvml 惰性导入 ──────────────────────────────────────────────
try:
    import pynvml
    _HAS_PYNVML = True
except ImportError:
    _HAS_PYNVML = False


class VRAMBudget:
    """显存预算快照"""

    __slots__ = (
        "total_mb", "used_mb", "free_mb",
        "torch_allocated_mb", "torch_reserved_mb",
        "cache_reclaimable_mb", "available_budget_mb",
        "used_smoothed_mb",        # EWMA 平滑后的 used
    )

    def __init__(
        self,
        total_mb: float,
        used_mb: float,
        free_mb: float,
        torch_allocated_mb: float,
        torch_reserved_mb: float,
        cache_reclaimable_mb: float,
        available_budget_mb: float,
        used_smoothed_mb: float = 0.0,
    ):
        self.total_mb = total_mb
        self.used_mb = used_mb
        self.free_mb = free_mb
        self.torch_allocated_mb = torch_allocated_mb
        self.torch_reserved_mb = torch_reserved_mb
        self.cache_reclaimable_mb = cache_reclaimable_mb
        self.available_budget_mb = available_budget_mb
        self.used_smoothed_mb = used_smoothed_mb

    def __repr__(self) -> str:
        return (
            f"VRAMBudget(total={self.total_mb:.0f}MB, used={self.used_mb:.0f}MB, "
            f"free={self.free_mb:.0f}MB, "
            f"torch_alloc={self.torch_allocated_mb:.0f}MB, "
            f"torch_reserved={self.torch_reserved_mb:.0f}MB, "
            f"available={self.available_budget_mb:.0f}MB)"
        )


class VRAMMonitor:
    """
    显存探针 —— 双源读取 GPU 显存信息。

    预算公式 (v1.1):
        available = pynvml.free - safety_margin - os_reserve

    为什么不用 torch 缓存？
        pynvml.used 已经包含 torch.reserved，因此无需 (也不应) 再加回
        cache_reclaimable —— 这会造成二次计数，系统性地高估预算。

    EWMA 平滑:
        对 pynvml.used 做指数移动平均，抑制单帧噪声传导到 tile_size 决策。
    """

    _BYTES_PER_MB = 1024 * 1024
    _SAFETY_RATIO = 0.06       # safety_margin 占总显存的比例
    _SAFETY_MIN_MB = 400.0     # safety_margin 下限
    _SAFETY_MAX_MB = 1500.0    # safety_margin 上限
    _MAX_USED_JUMP_RATIO = 0.20  # 单帧 used 突变阈值（超过总显存 20% 视为异常）

    def __init__(
        self,
        gpu_index: int = 0,
        safety_margin_mb: float | None = None,  # None = 自动按比例计算
        os_reserve_mb: float = 200.0,
        smoothing_alpha: float = 0.3,            # EWMA 平滑系数 (0=不平滑, 1=只用当前值)
    ):
        """
        Args:
            gpu_index: GPU 索引
            safety_margin_mb: 显存安全余量 (MB)，None 则按总显存 6% 自动计算
            os_reserve_mb: 为 OS/显示 预留的显存 (MB)
            smoothing_alpha: EWMA 平滑系数，越大越灵敏，越小越平滑
        """
        self.gpu_index = gpu_index
        self.os_reserve_mb = os_reserve_mb
        self.smoothing_alpha = max(0.0, min(1.0, smoothing_alpha))

        # ── NVML 初始化 ──
        self._nvml_available = False
        if _HAS_PYNVML:
            try:
                pynvml.nvmlInit()
                self._nvml_available = True
            except Exception:
                logger.warning(
                    "pynvml initialization failed, fallback to torch.cuda only"
                )
        else:
            logger.warning("pynvml not installed, fallback to torch.cuda only")

        # ── 确定 safety_margin ──
        if safety_margin_mb is not None:
            self.safety_margin_mb = safety_margin_mb
        else:
            total_mb = self._get_total_mb()
            self.safety_margin_mb = max(
                self._SAFETY_MIN_MB,
                min(self._SAFETY_MAX_MB, total_mb * self._SAFETY_RATIO),
            )
            logger.info(
                "Auto safety_margin: %.0f MB (%.1f%% of %.0f MB total)",
                self.safety_margin_mb,
                self._SAFETY_RATIO * 100,
                total_mb,
            )

        # ── EWMA 状态 ──
        self._smoothed_used_mb: float | None = None
        self._smoothed_free_mb: float | None = None

        # ── 诊断计数 ──
        self._probe_count: int = 0
        self._rejected_count: int = 0

    def __del__(self):
        if self._nvml_available and _HAS_PYNVML:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    # ── 内部读取方法 ──────────────────────────────────────────────

    def _get_total_mb(self) -> float:
        """只获取总显存，不产生 NVML handle 开销"""
        if self._nvml_available:
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.total / self._BYTES_PER_MB
        else:
            return (
                torch.cuda.get_device_properties(self.gpu_index).total_memory
                / self._BYTES_PER_MB
            )

    def _read_nvml(self) -> tuple[float, float, float]:
        """从 NVML 读取 (total_mb, used_mb, free_mb)"""
        handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total_mb = info.total / self._BYTES_PER_MB
        used_mb = info.used / self._BYTES_PER_MB
        free_mb = info.free / self._BYTES_PER_MB
        return total_mb, used_mb, free_mb

    def _read_fallback(self) -> tuple[float, float, float]:
        """无 NVML 时的近似回退"""
        total_mb = (
            torch.cuda.get_device_properties(self.gpu_index).total_memory
            / self._BYTES_PER_MB
        )
        used_mb = torch.cuda.memory_allocated(self.gpu_index) / self._BYTES_PER_MB
        free_mb = total_mb - used_mb
        return total_mb, used_mb, free_mb

    def _validate_reading(self, raw_used: float, raw_total: float) -> bool:
        """
        验证 pynvml 读数是否合理。拒绝条件:
          1. used > total (物理不可能)
          2. 已有平滑值且本次突变 > 总显存 20% (可能是瞬时噪声)
        """
        # 条件 1: used > total
        if raw_used > raw_total:
            logger.warning(
                "Rejected probe: used (%.1f) > total (%.1f)", raw_used, raw_total
            )
            return False

        # 条件 2: 突变检测（只在有历史值时）
        if self._smoothed_used_mb is not None and raw_total > 0:
            jump = abs(raw_used - self._smoothed_used_mb)
            if jump > raw_total * self._MAX_USED_JUMP_RATIO:
                logger.debug(
                    "Rejected probe: used jump %.1f MB > %.0f%% total (from %.1f to %.1f)",
                    jump,
                    self._MAX_USED_JUMP_RATIO * 100,
                    self._smoothed_used_mb,
                    raw_used,
                )
                return False

        return True

    # ── 公开接口 ──────────────────────────────────────────────────

    def probe(self) -> VRAMBudget:
        """
        执行一次完整探测，返回 VRAMBudget。

        使用 EWMA 平滑 pynvml 读数，过滤单帧噪声。
        预算公式: available = pynvml_free_smoothed - safety_margin - os_reserve
        """
        self._probe_count += 1

        if self._nvml_available:
            total_mb, used_mb, free_mb = self._read_nvml()
        else:
            total_mb, used_mb, free_mb = self._read_fallback()

        torch_allocated_mb = (
            torch.cuda.memory_allocated(self.gpu_index) / self._BYTES_PER_MB
        )
        torch_reserved_mb = (
            torch.cuda.memory_reserved(self.gpu_index) / self._BYTES_PER_MB
        )
        cache_reclaimable_mb = max(0.0, torch_reserved_mb - torch_allocated_mb)

        # ── 异常值拒绝 ──
        reading_valid = self._validate_reading(used_mb, total_mb)
        if not reading_valid:
            self._rejected_count += 1
            # 使用上一次平滑值作为回退
            if self._smoothed_used_mb is not None:
                used_sm = self._smoothed_used_mb
                free_sm = max(0.0, total_mb - used_sm)
            else:
                # 第一次就读到异常值，只能用原始值
                used_sm = used_mb
                free_sm = free_mb
        else:
            # ── EWMA 平滑 ──
            if self._smoothed_used_mb is None:
                self._smoothed_used_mb = used_mb
                self._smoothed_free_mb = free_mb
            else:
                alpha = self.smoothing_alpha
                self._smoothed_used_mb = (
                    alpha * used_mb + (1 - alpha) * self._smoothed_used_mb
                )
                self._smoothed_free_mb = (
                    alpha * free_mb + (1 - alpha) * self._smoothed_free_mb
                )

            used_sm = self._smoothed_used_mb
            free_sm = self._smoothed_free_mb

        # ── v1.1 修正后的预算公式 ──
        # 直接使用 pynvml.free，不再加 cache_reclaimable
        # （pynvml.used 已经包含 torch.reserved，加回 cache 是二次计数）
        available_budget_mb = free_sm - self.safety_margin_mb - self.os_reserve_mb

        if available_budget_mb < 0:
            logger.warning(
                "VRAM budget negative (%.1f MB), clamping to 0 "
                "(free=%.1f, safety=%.1f, os=%.1f)",
                available_budget_mb, free_sm, self.safety_margin_mb, self.os_reserve_mb,
            )
            available_budget_mb = 0.0

        return VRAMBudget(
            total_mb=total_mb,
            used_mb=used_mb,
            free_mb=free_mb,
            torch_allocated_mb=torch_allocated_mb,
            torch_reserved_mb=torch_reserved_mb,
            cache_reclaimable_mb=cache_reclaimable_mb,
            available_budget_mb=available_budget_mb,
            used_smoothed_mb=used_sm,
        )

    def probe_light(self) -> float:
        """
        轻量探测：只返回 available_budget_mb (float)。
        跳过 VRAMBudget 对象构造，适合高频调用。
        """
        self._probe_count += 1

        if self._nvml_available:
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_mb = info.used / self._BYTES_PER_MB
            free_mb = info.free / self._BYTES_PER_MB
            total_mb = info.total / self._BYTES_PER_MB
        else:
            total_mb = (
                torch.cuda.get_device_properties(self.gpu_index).total_memory
                / self._BYTES_PER_MB
            )
            used_mb = torch.cuda.memory_allocated(self.gpu_index) / self._BYTES_PER_MB
            free_mb = total_mb - used_mb

        # 异常值拒绝
        if not self._validate_reading(used_mb, total_mb):
            self._rejected_count += 1
            if self._smoothed_used_mb is not None:
                used_sm = self._smoothed_used_mb
            else:
                used_sm = used_mb
            if self._smoothed_free_mb is not None:
                free_sm = self._smoothed_free_mb
            else:
                free_sm = free_mb
        else:
            alpha = self.smoothing_alpha
            if self._smoothed_used_mb is None:
                self._smoothed_used_mb = used_mb
                self._smoothed_free_mb = free_mb
            else:
                self._smoothed_used_mb = (
                    alpha * used_mb + (1 - alpha) * self._smoothed_used_mb
                )
                self._smoothed_free_mb = (
                    alpha * free_mb + (1 - alpha) * self._smoothed_free_mb
                )
            used_sm = self._smoothed_used_mb
            if self._smoothed_free_mb is None:
                self._smoothed_free_mb = free_mb
            free_sm = self._smoothed_free_mb

        budget = free_sm - self.safety_margin_mb - self.os_reserve_mb
        return max(0.0, budget)

    def get_available_budget_mb(self) -> float:
        """快捷方法：只返回 smoothed available_budget_mb"""
        return self.probe_light()

    def reset_smoothing(self):
        """重置 EWMA 状态（例如模型切换后调用）"""
        self._smoothed_used_mb = None
        self._smoothed_free_mb = None

    @property
    def stats(self) -> dict:
        """返回探针运行统计"""
        return {
            "probe_count": self._probe_count,
            "rejected_count": self._rejected_count,
            "smoothed_used_mb": self._smoothed_used_mb,
            "safety_margin_mb": self.safety_margin_mb,
            "smoothing_alpha": self.smoothing_alpha,
        }
