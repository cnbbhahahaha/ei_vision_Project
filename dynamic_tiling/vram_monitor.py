"""
第1层：显存探针
使用 pynvml + torch.cuda 双源读取 GPU 显存信息，
计算当前可用于分块推理的安全显存预算。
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
        "total_mb", "used_mb",
        "torch_allocated_mb", "torch_reserved_mb",
        "cache_reclaimable_mb", "available_budget_mb",
    )

    def __init__(
        self,
        total_mb: float,
        used_mb: float,
        torch_allocated_mb: float,
        torch_reserved_mb: float,
        cache_reclaimable_mb: float,
        available_budget_mb: float,
    ):
        self.total_mb = total_mb
        self.used_mb = used_mb
        self.torch_allocated_mb = torch_allocated_mb
        self.torch_reserved_mb = torch_reserved_mb
        self.cache_reclaimable_mb = cache_reclaimable_mb
        self.available_budget_mb = available_budget_mb

    def __repr__(self) -> str:
        return (
            f"VRAMBudget(total={self.total_mb:.0f}MB, used={self.used_mb:.0f}MB, "
            f"torch_alloc={self.torch_allocated_mb:.0f}MB, "
            f"torch_reserved={self.torch_reserved_mb:.0f}MB, "
            f"cache_reclaimable={self.cache_reclaimable_mb:.0f}MB, "
            f"available={self.available_budget_mb:.0f}MB)"
        )


class VRAMMonitor:
    """显存探针 —— 双源读取 GPU 显存信息"""

    _BYTES_PER_MB = 1024 * 1024

    def __init__(
        self,
        gpu_index: int = 0,
        safety_margin_mb: float = 800.0,
        os_reserve_mb: float = 200.0,
    ):
        self.gpu_index = gpu_index
        self.safety_margin_mb = safety_margin_mb
        self.os_reserve_mb = os_reserve_mb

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

    def __del__(self):
        if self._nvml_available and _HAS_PYNVML:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    # ── 内部读取方法 ──────────────────────────────────────────────

    def _read_nvml(self):
        """从 NVML 读取 total / used"""
        handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total_mb = info.total / self._BYTES_PER_MB
        used_mb = info.used / self._BYTES_PER_MB
        return total_mb, used_mb

    def _read_fallback(self):
        """无 NVML 时的近似回退"""
        total_mb = (
            torch.cuda.get_device_properties(self.gpu_index).total_memory
            / self._BYTES_PER_MB
        )
        used_mb = torch.cuda.memory_allocated(self.gpu_index) / self._BYTES_PER_MB
        return total_mb, used_mb

    # ── 公开接口 ──────────────────────────────────────────────────

    def probe(self) -> VRAMBudget:
        """执行一次完整探测，返回 VRAMBudget"""
        if self._nvml_available:
            total_mb, used_mb = self._read_nvml()
        else:
            total_mb, used_mb = self._read_fallback()

        torch_allocated_mb = (
            torch.cuda.memory_allocated(self.gpu_index) / self._BYTES_PER_MB
        )
        torch_reserved_mb = (
            torch.cuda.memory_reserved(self.gpu_index) / self._BYTES_PER_MB
        )

        cache_reclaimable_mb = max(0.0, torch_reserved_mb - torch_allocated_mb)

        available_budget_mb = (
            total_mb
            - used_mb
            + cache_reclaimable_mb
            - self.safety_margin_mb
            - self.os_reserve_mb
        )

        if available_budget_mb < 0:
            logger.warning(
                "VRAM budget is negative (%.1f MB), clamping to 0", available_budget_mb
            )
            available_budget_mb = 0.0

        return VRAMBudget(
            total_mb=total_mb,
            used_mb=used_mb,
            torch_allocated_mb=torch_allocated_mb,
            torch_reserved_mb=torch_reserved_mb,
            cache_reclaimable_mb=cache_reclaimable_mb,
            available_budget_mb=available_budget_mb,
        )

    def get_available_budget_mb(self) -> float:
        """快捷方法：只返回 available_budget_mb"""
        return self.probe().available_budget_mb
