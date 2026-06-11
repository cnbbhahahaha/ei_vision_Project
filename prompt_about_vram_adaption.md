## 整体文件树（创建在 `d:\ei_vision_Project\` 下）

```
d:\ei_vision_Project\
├── dynamic_tiling\
│   ├── __init__.py
│   ├── vram_monitor.py          # 第1层：显存探针
│   ├── tile_size_calculator.py  # 第2层：分块尺寸决策器
│   ├── image_slicer.py          # 第3层：图像切片器
│   ├── tile_inference.py        # 第4层：分块推理引擎
│   ├── tile_nms.py              # 第5层：跨块NMS融合
│   ├── dynamic_tile_predictor.py# 第6层：帧级编排器(主入口)
│   └── benchmark_runner.py      # 第7层：四策略对比实验+出图
```

---

## 第1层：`vram_monitor.py` — 显存探针

**功能定义：**
使用 `pynvml` + `torch.cuda` 双源读取 GPU 显存信息，计算当前可用于分块推理的安全显存预算（单位：字节）。

**输入：**
- `gpu_index`: int，默认0，指定读取哪张 GPU。
- `safety_margin_mb`: float，默认800.0，安全预留显存（MB）。
- `os_reserve_mb`: float，默认200.0，给驱动/桌面合成的预留（MB）。

**输出类 `VRAMBudget`：**
- `total_mb`: float, nvml 返回的显存总量。
- `used_mb`: float, nvml 返回的已用显存。
- `torch_allocated_mb`: float, torch.cuda 实际已分配的 tensor 显存。
- `torch_reserved_mb`: float, torch.cuda 缓存池预留的显存。
- `cache_reclaimable_mb`: float, 计算公式 `torch_reserved_mb - torch_allocated_mb`。
- `available_budget_mb`: float, 最终可用预算，计算公式：
  `total_mb - used_mb + cache_reclaimable_mb - safety_margin_mb - os_reserve_mb`。
  （注意：`cache_reclaimable_mb` 这一项是乐观的——PyTorch 可以不释放 cache 直接用；如果最终预算为负，返回0并打WARNING日志。）

**核心方法：**
- `probe() -> VRAMBudget`：执行一次完整探测并返回结果对象。
- `get_available_budget_mb() -> float`：快捷方法，只返回 `available_budget_mb`。

**硬性约束：**
- 初始化时调用 `pynvml.nvmlInit()`，类销毁时（`__del__`）调用 `pynvml.nvmlShutdown()`。
- 如果 `pynvml` 未安装或没有 NVIDIA 驱动，捕获异常并通过日志输出 "pynvml initialization failed, fallback to torch.cuda only"，此时 `total_mb` 和 `used_mb` 用 `torch.cuda.get_device_properties(gpu_index).total_memory` 和 `torch.cuda.memory_allocated()` 来近似。
- 所有显存值转换为 MB 时使用 `bytes / (1024 * 1024)`。

---

## 第2层：`tile_size_calculator.py` — 分块尺寸决策器

**功能定义：**
根据可用显存预算，计算当前帧的最优分块尺寸（tile_size）和重叠比例（overlap_ratio）。支持两种模式：在线查表模式、离线标定模式。

**离线标定模式（`calibrate` 函数）：**
- 输入：`model`（已加载的 YOLO 模型）、`calibration_sizes`（默认 `[320, 416, 512, 640, 768, 960, 1024, 1280, 1536]` 的列表）。
- 对每个 `size`，构造 `torch.randn(1,3,size,size)` 在 GPU 上跑一次前向推理，记录峰值显存（`torch.cuda.max_memory_allocated()` 的增量）。
- 输出一个 `dict[int, float]`：`{size: peak_vram_mb}`，并序列化为 JSON 文件 `tile_vram_calibration.json` 保存到当前目录。

**在线查表模式（`calculate_tile_params` 函数）：**
- 输入：`available_budget_mb`（float）、`calibration_table`（dict）、`model_const_vram_mb`（float，默认200.0，模型权重+固定buffer的显存占用）、`min_tile_size`（int，默认320）、`max_tile_size`（int，默认1600）、`tile_size_step`（int，默认32，必须能被32整除以保证和YOLO stride对齐）。
- 决策逻辑：
  1. 从校准表中查找所有 `peak_vram_mb <= available_budget_mb` 的 tile_size 候选项。
  2. 如果没有候选项（预算太低）：返回 `(min_tile_size, 0.20)` 并 WARNING "budget too low, using minimum tile and max overlap, consider fallback to resize"。
  3. 如果有候选项：选最大的那个 tile_size。
  4. 根据 tile_size 计算 overlap_ratio：
     - `tile_size >= 1280` → `overlap=0.05`
     - `1024 <= tile_size < 1280` → `overlap=0.10`
     - `640 <= tile_size < 1024` → `overlap=0.15`
     - `tile_size < 640` → `overlap=0.20`
  5. 如果校准表中没有恰好命中但可用预算落在两个校准点之间，进行线性插值估算对应 tile_size（向下取整到 32 的倍数）。
- 返回：`(tile_size: int, overlap_ratio: float)`。

**硬性约束：**
- `tile_size` 必须是 32 的整数倍；如果不是，向下取整。
- 如果 `tile_size` 超过原图的宽或高，直接返回原图尺寸作为 tile_size（即不分块，直推）。
- 校准表 JSON 的路径作为模块级常量 `CALIBRATION_PATH = Path(__file__).parent / "tile_vram_calibration.json"`。

---

## 第3层：`image_slicer.py` — 图像切片器

**功能定义：**
给定一张 numpy 图像（H,W,C, BGR格式）、tile_size、overlap_ratio，生成所有分块及其在全图中的坐标偏移。

**核心函数 `slice_image(image, tile_size, overlap_ratio) -> list[dict]`：**

- 输入：
  - `image`: np.ndarray, shape (H, W, 3), dtype uint8, BGR。
  - `tile_size`: int, 正方形分块的边长。
  - `overlap_ratio`: float, 如 0.10 表示相邻块重叠 10%。
- 输出：`list[dict]`，每个 dict 包含：
  - `"crop"`: np.ndarray, 裁剪出的图像块 (tile_size, tile_size, 3)。
  - `"x_offset"`: int, 该块左上角在全图中的 x 坐标。
  - `"y_offset"`: int, 该块左上角在全图中的 y 坐标。
  - `"is_edge"`: bool, 该块是否经过边缘填充（True 表示有 padding）。

**分块滑窗逻辑：**
1. `stride = int(tile_size * (1 - overlap_ratio))`。
2. 从 `y=0` 开始，每次增加 `stride`，直到覆盖全图高度。最后一块如果超出，向右上对齐（即最后一块的 `y_offset = max(0, H - tile_size)`），避免出现极小残留块。
3. 对每个 y 行，同样处理 x 方向。
4. 如果 `tile_size > H` 或 `tile_size > W`，对图像进行 `cv2.copyMakeBorder` 填充到至少 tile_size 大小，填充值为 (114,114,114)（YOLO 标准灰度填充），并返回单个分块。
5. 每个 crop 如果超出原图边界，在切片时用同样的 (114,114,114) 填充。

**硬性约束：**
- 切片深拷贝，不修改原图。
- 所有坐标计算使用 int 类型。
- 使用 `cv2.copyMakeBorder` 处理边界不足的情况，不使用 numpy pad。

---

## 第4层：`tile_inference.py` — 分块推理引擎

**功能定义：**
对一批分块执行 YOLO 模型推理，将每个分块的检测结果坐标映射回全图坐标系，并处理单块 OOM 异常。

**核心类 `TileInferenceEngine`：**

**`__init__(model, device, conf_threshold, iou_threshold)`：**
- `model`: 已加载并 eval 的 YOLO Ultralytics model 对象。
- `device`: torch.device。
- `conf_threshold`: float，默认0.25，置信度阈值。
- `iou_threshold`: float，默认0.45，块内 NMS 的 IoU 阈值。

**方法 `run(tiles: list[dict]) -> list[np.ndarray]`：**
- 输入：image_slicer 输出的 tiles 列表。
- 处理流程：
  1. 遍历每个 tile。
  2. 对每个 tile 的 crop 执行模型推理（调用 `model(crop, conf=conf_threshold, iou=iou_threshold, verbose=False)`）。
  3. 对每个 tile 的检测结果（`result.boxes`），将 `xyxy` 坐标中的 `xmin, xmax` 加上 `tile["x_offset"]`，`ymin, ymax` 加上 `tile["y_offset"]`，映射到全图坐标系。
  4. 将映射后的检测框收集为 `[x1, y1, x2, y2, confidence, class_id]` 格式的 np.ndarray。
  5. **异常处理**：如果某块推理时发生 `torch.cuda.OutOfMemoryError`：
     - 捕获异常，将该块标记为 OOM。
     - 把所有已完成的块的检测结果暂存。
     - 抛出自定义异常 `TilingOOMError(self, completed_detections, failed_tile_index)`，携带已完成的结果和失败的块索引。
- 返回：`list[np.ndarray]`，每个元素是一个 tile 的全图坐标检测结果，shape (N, 6)，N 为该 tile 检测到的目标数。

**硬性约束：**
- 推理时使用 `torch.no_grad()` 上下文。
- 不在此层做任何 NMS（只在第5层做）。
- 每个 tile 的推理结果在迁移到 CPU 后再收集（避免 GPU 显存累积）。
- `TilingOOMError` 定义在同一个文件中。

---

## 第5层：`tile_nms.py` — 跨块 NMS 融合器

**功能定义：**
对来自多个分块的全图坐标检测结果进行去重融合，输出最终检测结果。

**核心函数 `merge_tiles(detections_list: list[np.ndarray], overlap_iou_threshold: float, final_iou_threshold: float) -> np.ndarray`：**

- 输入：
  - `detections_list`: list of np.ndarray, 每个 shape (N, 6), 列顺序 `[x1, y1, x2, y2, conf, cls]`。
  - `overlap_iou_threshold`: float，默认0.7，重叠区跨块去重的 IoU 阈值。
  - `final_iou_threshold`: float，默认0.5，最终全局 NMS 的 IoU 阈值。
- 处理流程（两阶段 NMS）：
  1. **阶段1 — 块内预处理**：对每个 tile 的检测结果单独做 NMS（IoU=final_iou_threshold），消除单块内部的重复框。
  2. **阶段2 — 跨块去重**：将所有块的检测结果拼接为一个大数组 (M, 6)，按置信度降序排列。执行标准 NMS（IoU=final_iou_threshold），但使用 `overlap_iou_threshold` 作为最高阈值——即同一个目标在重叠区被两块检出时，只有高置信度的那个保留。
  3. 返回：np.ndarray, shape (K, 6)，K 为融合后的目标数。

**辅助函数 `nms_numpy(boxes, scores, iou_threshold) -> np.ndarray`：**
- 手写 numpy 版 NMS（不依赖 torchvision，避免 GPU→CPU 反复迁移）。
- 输入：boxes (N,4) xyxy 格式，scores (N,)，iou_threshold。
- 输出：保留的索引数组。
- 算法：标准贪婪 NMS，按 scores 降序排列，逐一计算 IoU，抑制 IoU > threshold 的框。

**硬性约束：**
- 所有运算在 CPU（numpy）上完成。
- `nms_numpy` 的时间复杂度控制在 O(N²) 最坏情况；如果 N > 5000，先按置信度取 top 5000 再 NMS。
- 如果 `detections_list` 为空列表，返回空的 shape (0,6) 的 np.ndarray。

---

## 第6层：`dynamic_tile_predictor.py` — 帧级编排器（主入口）

**功能定义：**
帧级动态分块推理的完整流水线编排，串联第1~5层。每帧执行：探测显存 → 计算分块参数 → 切片 → 推理 → NMS 融合 → 记录指标。

**核心类 `DynamicTilePredictor`：**

**`__init__(model_path, gpu_index, conf, iou, safety_margin_mb)`：**
- 加载 YOLO 模型到指定 GPU。
- 初始化 `VRAMMonitor`（第1层）。
- 加载或触发 `tile_size_calculator` 的校准表（第2层）：如果 `tile_vram_calibration.json` 不存在，自动跑一次 `calibrate` 并保存。
- 初始化 `TileInferenceEngine`（第4层）。
- 初始化指标记录列表：`self.metrics: list[dict]`，每个元素为 `{"frame_id": int, "tile_size": int, "overlap_ratio": float, "available_budget_mb": float, "peak_vram_mb": float, "num_tiles": int, "inference_time_ms": float, "total_time_ms": float}`。

**方法 `predict(image: np.ndarray, frame_id: int = 0) -> np.ndarray`：**
- 输入：`image`（BGR numpy 数组）、`frame_id`（帧序号，用于日志/指标记录）。
- 流水线：
  1. `budget = self.vram_monitor.get_available_budget_mb()`。
  2. `tile_size, overlap_ratio = calculate_tile_params(budget, self.calibration_table)`。
  3. 如果 `tile_size >= max(image.shape[0], image.shape[1])`：整图直推（不分块），走 `self.model(image, ...)` 标准推理，直接返回结果。
  4. `tiles = slice_image(image, tile_size, overlap_ratio)`（第3层）。
  5. 记录 pre-infer 时间戳，执行 `detections = self.tile_engine.run(tiles)`（第4层）。
  6. 捕获 `TilingOOMError`：如果发生 OOM，将 `tile_size` 缩小为当前的 0.75（向下取整到32倍数），重新切片、重新推理整帧（最多重试2次，超过则 raise RuntimeError）。
  7. `final_dets = merge_tiles(detections, ...)`（第5层）。
  8. 记录 post-infer 时间戳，计算 `inference_time_ms` 和 `total_time_ms`。
  9. 记录本帧 peak VRAM（通过 `torch.cuda.max_memory_allocated()` 获取并重置 `torch.cuda.reset_peak_memory_stats()`）。
  10. 将本帧指标 append 到 `self.metrics`。
- 返回：`np.ndarray`，shape (K, 6)，全图坐标的最终检测结果。

**方法 `predict_batch(image_dir: str, output_txt_dir: str, limit: int = -1)`：**
- 遍历 `image_dir` 下所有 `.jpg/.png` 图像（按文件名排序）。
- 对每张图调用 `predict()`，将检测结果写入 YOLO 格式 txt（`class_id x_center y_center w h`，归一化坐标）。
- 打印进度条（使用 tqdm）。
- 所有帧处理完后，调用 `save_metrics()` 保存指标 JSON。
- `limit > 0` 时只处理前 N 张图。

**方法 `save_metrics(metrics_path: str)`：**
- 将 `self.metrics` 列表写入 JSON 文件。

**硬性约束：**
- 每帧推理前调用 `torch.cuda.reset_peak_memory_stats()` 重置峰值统计。
- `predict_batch` 中每处理 50 帧调用一次 `torch.cuda.empty_cache()` 释放 PyTorch 缓存碎片。
- 日志使用 Python `logging` 模块，格式 `"%(asctime)s [%(levelname)s] %(message)s"`。

---

## 第7层：`benchmark_runner.py` — 四策略对比实验 + 出图

**功能定义：**
在 VisDrone2019 验证集上跑 4 种策略的完整对比实验，记录指标，生成对比表格和双轴曲线图。

**策略枚举 `Strategy(Enum)`：**
- `FULL_IMAGE`：原图直推。
- `RESIZE_640`：Resize 到 640×640 推理。
- `FIXED_TILE_1024`：固定分块 1024×1024，overlap=0.10。
- `DYNAMIC_TILE`：本文方法（帧级动态显存感知分块）。

**核心类 `BenchmarkRunner`：**

**`__init__(model_path, val_images_dir, val_labels_dir, output_dir)`：**
- `model_path`: 权重路径（你的 `ultralytics\runs\detect\train-4\weights\best.pt`）。
- `val_images_dir`: `D:\dataset_VisDrone2019\images\val`。
- `val_labels_dir`: `D:\dataset_VisDrone2019\labels\val`。
- `output_dir`: 结果输出目录，默认 `runs/dynamic_tiling_benchmark`。

**方法 `run_all() -> dict`：**
- 对 4 个策略分别执行：
  1. `FULL_IMAGE`：直接加载模型对全图推理，逐图记录 peak VRAM 和时间。
  2. `RESIZE_640`：用 OpenCV resize 到 640×640 后推理。
  3. `FIXED_TILE_1024`：用第3层 `slice_image`（tile_size=1024, overlap=0.10）+ 第4层推理 + 第5层NMS。
  4. `DYNAMIC_TILE`：用第6层 `DynamicTilePredictor.predict_batch()`。
- 每个策略跑完后：
  - 记录 `peak_vram_mb`（取所有帧中的最大值）。
  - 记录 `fps`（总帧数 / 总推理耗时）。
  - 调用 Ultralytics 的 val 模式计算 `mAP@0.5` 和 `mAP@0.5:0.95`（需要先将推理结果写入 txt，再跑 `model.val(data=..., split='val')`——或者直接用 `ultralytics.utils.metrics` 中的 `ap_per_class` 手算）。
- 返回 `dict[str, dict]`：`{strategy_name: {peak_vram_mb, fps, map50, map50_95}}`。

**方法 `generate_table(results: dict) -> str`：**
- 用 `tabulate` 库生成 Markdown 格式的对比表格，列名为：`| 策略 | Peak VRAM(MB) | FPS | mAP@0.5 | mAP@0.5:0.95 |`，每行一个策略。

**方法 `generate_dual_axis_plot(metrics_json_path: str, output_path: str)`：**
- 读取 `DynamicTilePredictor.save_metrics()` 保存的 JSON。
- 用 `matplotlib` 绘制双轴曲线图：
  - **横轴**：frame_id（时间帧）。
  - **左轴（蓝色）**：`available_budget_mb` 和 `peak_vram_mb`，画两条折线，分别标注 "Available Budget" 和 "Peak VRAM"，单位 MB。
  - **右轴（红色阶梯线）**：`tile_size`，用 `drawstyle='steps-post'` 绘制阶梯状折线，标注 "Tile Size"。
  - 标题：`"Dynamic VRAM-Aware Tiling — 4070 Ti Super"`
  - 图例放置在右上角。
  - 保存为 300 DPI 的 PNG 文件到 `output_path`。
- 额外绘制一张 `overlap_ratio` 随 frame_id 变化的阶梯曲线（单独一张图），保存为 `overlap_ratio_curve.png`。

**硬性约束：**
- `run_all()` 中每个策略之间调用 `torch.cuda.empty_cache()` 和 `torch.cuda.reset_peak_memory_stats()` 确保不串扰。
- `FULL_IMAGE` 策略如果 OOM，在表格中 VRAM 列标记 "OOM"，mAP 列标记 "N/A"。
- matplotlib 使用 `seaborn-v0_8-whitegrid` 风格。
- 中文字体问题：如果 `SimHei` 不可用，回退到 `sans-serif`，并在日志中 WARNING。

---

## `__init__.py` — 包初始化

```python
from .vram_monitor import VRAMMonitor, VRAMBudget
from .tile_size_calculator import calculate_tile_params, calibrate, CALIBRATION_PATH
from .image_slicer import slice_image
from .tile_inference import TileInferenceEngine, TilingOOMError
from .tile_nms import merge_tiles, nms_numpy
from .dynamic_tile_predictor import DynamicTilePredictor
from .benchmark_runner import BenchmarkRunner, Strategy
```

---

## 依赖清单（`requirements_tiling.txt`）

```
torch>=2.0.0
ultralytics>=8.0.0
numpy>=1.24.0
opencv-python>=4.8.0
pynvml>=11.5.0
matplotlib>=3.7.0
tabulate>=0.9.0
tqdm>=4.65.0
```

---
