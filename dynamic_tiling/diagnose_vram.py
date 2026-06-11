"""
诊断脚本：验证 torch.cuda 内存统计 API 在 RTX 4070 Ti Super 上的实际行为。
不修改任何业务代码，独立运行。
"""
import torch
import sys

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    print("CUDA not available, exiting.")
    sys.exit(1)

device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(device)
print(f"GPU: {props.name}")
print(f"Total VRAM: {props.total_memory / (1024**2):.0f} MB")
print(f"CUDA version: {torch.version.cuda}")

# ── 测试 1: 基础 API 行为 ──
print("\n" + "=" * 60)
print("TEST 1: 基础 alloc vs reserved vs max_reserved 行为")
print("=" * 60)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

print(f"After reset:  allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB")
print(f"After reset:  reserved ={torch.cuda.memory_reserved(device)/1024**2:.1f}MB")
print(f"After reset:  max_allocated={torch.cuda.max_memory_allocated(device)/1024**2:.1f}MB")
print(f"After reset:  max_reserved ={torch.cuda.max_memory_reserved(device)/1024**2:.1f}MB")

# 分配一个大张量
x = torch.randn(1, 3, 2000, 2000, device=device)  # ~48MB fp32
print(f"\nAfter alloc 2000x2000 tensor:")
print(f"  allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB")
print(f"  reserved ={torch.cuda.memory_reserved(device)/1024**2:.1f}MB")
print(f"  max_allocated={torch.cuda.max_memory_allocated(device)/1024**2:.1f}MB")
print(f"  max_reserved ={torch.cuda.max_memory_reserved(device)/1024**2:.1f}MB")

del x
torch.cuda.empty_cache()
print(f"\nAfter del + empty_cache:")
print(f"  allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB")
print(f"  reserved ={torch.cuda.memory_reserved(device)/1024**2:.1f}MB")
print(f"  max_allocated={torch.cuda.max_memory_allocated(device)/1024**2:.1f}MB")
print(f"  max_reserved ={torch.cuda.max_memory_reserved(device)/1024**2:.1f}MB")

# ── 测试 2: 加载 YOLO 模型后的显存 ──
print("\n" + "=" * 60)
print("TEST 2: 加载 YOLOv8s 模型后的显存变化")
print("=" * 60)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

print(f"Before YOLO load: allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB, "
      f"reserved={torch.cuda.memory_reserved(device)/1024**2:.1f}MB")

from ultralytics import YOLO

model = YOLO(r"dynamic_tiling\runs\detect\train\weights\best.pt")
print(f"After YOLO() constructor: allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB, "
      f"reserved={torch.cuda.memory_reserved(device)/1024**2:.1f}MB")

model.to(device)
print(f"After model.to(device): allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB, "
      f"reserved={torch.cuda.memory_reserved(device)/1024**2:.1f}MB")

# ── 测试 3: 一次推理后的峰值 ──
print("\n" + "=" * 60)
print("TEST 3: 推理 640x640 和 2000x1500 后的峰值显存")
print("=" * 60)

import cv2
import numpy as np

# 640x640
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

img640 = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
with torch.no_grad():
    _ = model(img640, conf=0.25, iou=0.45, verbose=False)

print(f"640x640: allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB, "
      f"reserved={torch.cuda.memory_reserved(device)/1024**2:.1f}MB, "
      f"max_allocated={torch.cuda.max_memory_allocated(device)/1024**2:.1f}MB, "
      f"max_reserved={torch.cuda.max_memory_reserved(device)/1024**2:.1f}MB")

# 2000x1500
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

img2k = np.random.randint(0, 255, (2000, 1500, 3), dtype=np.uint8)
with torch.no_grad():
    _ = model(img2k, conf=0.25, iou=0.45, verbose=False)

print(f"2000x1500: allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB, "
      f"reserved={torch.cuda.memory_reserved(device)/1024**2:.1f}MB, "
      f"max_allocated={torch.cuda.max_memory_allocated(device)/1024**2:.1f}MB, "
      f"max_reserved={torch.cuda.max_memory_reserved(device)/1024**2:.1f}MB")

# ── 测试 4: 不 reset 直接跑多帧后的累积峰值 ──
print("\n" + "=" * 60)
print("TEST 4: 模拟 benchmark 逻辑 — 加载模型后不 reset，跑多帧")
print("=" * 60)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# 模拟 benchmark_runner._run_strategy 的流程
model2 = YOLO(r"dynamic_tiling\runs\detect\train\weights\best.pt")
model2.to(device)

peak_vram = 0.0
for i in range(5):
    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    with torch.no_grad():
        _ = model2(img, verbose=False)
    peak = torch.cuda.max_memory_reserved(device) / (1024**2)
    if peak > peak_vram:
        peak_vram = peak

print(f"After 5 frames (no reset between): peak_reserved={peak_vram:.1f}MB")
print(f"  current allocated={torch.cuda.memory_allocated(device)/1024**2:.1f}MB")
print(f"  current reserved ={torch.cuda.memory_reserved(device)/1024**2:.1f}MB")

# ── 测试 5: pynvml 交叉验证 ──
print("\n" + "=" * 60)
print("TEST 5: pynvml 交叉验证")
print("=" * 60)

del model, model2
torch.cuda.empty_cache()

try:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    print(f"pynvml total: {info.total/1024**2:.0f} MB")
    print(f"pynvml used:  {info.used/1024**2:.0f} MB")
    print(f"pynvml free:  {info.free/1024**2:.0f} MB")
except Exception as e:
    print(f"pynvml error: {e}")

print("\n" + "=" * 60)
print("诊断完成")
print("=" * 60)
