## 针对 dynamic_tiling 模块的 YOLO-OBB / DOTAv1 兼容性改造

### 一、背景

当前 `dynamic_tiling` 模块只支持 YOLO-Detect 模型在 VisDrone2019 验证集上的 benchmark 对比实验。现需扩展以支持 YOLO-OBB 模型在 DOTAv1 验证集上的 benchmark，同时保留 VisDrone 的原有功能。

---

### 二、核心需求：添加 `--dataset` 参数，由用户选择切换

在 `benchmark_runner.py` 的 argparser 中添加 `--dataset` 参数：

```
choices=["visdrone", "dotav1"]
```

选择不同 dataset 时，自动切换以下默认配置：

| 配置项 | `--dataset visdrone` | `--dataset dotav1` |
|---|---|---|
| 模型默认路径 | `../runs/detect_yolov8m/train-4/weights/best.pt` | `yolov8n-obb.pt` |
| 图片默认目录 | `D:/dataset_VisDrone2019/images/val` | `D:/dataset_DOTAv1/DOTAv1/images/val` |
| 标签默认目录 | `D:/dataset_VisDrone2019/labels/val` | `D:/dataset_DOTAv1/DOTAv1/labels/val` |
| 检测模式 | detect（horizonal bounding box） | obb（oriented bounding box） |
| Resize 策略 imgsz | 640 | 1024 |
| mAP IoU 计算 | 轴对齐 IoU | **旋转框 IoU** |
| NMS 方式 | 轴对齐 IoU | **旋转框 IoU** |
| 校准文件名 | `tile_vram_calibration.json` | `tile_vram_calibration_obb.json` |

> 说明：`--model`、`--images`、`--labels` 参数仍然保留，用户可通过 CLI 显式覆盖。`--dataset` 只影响三个路径参数和模型路径的 **默认值**，同时决定内部使用 detect 还是 obb 推理管线。

---

### 三、逐文件兼容性修改清单

#### 3.1 `tile_inference.py`（第 4 层：分块推理引擎）— P0 必须改

- **`result.boxes` → `result.obb`**：根据检测模式（detect / obb）选择 `result.boxes` 或 `result.obb`。
  - detect: `result.boxes.data` → shape `(N, 6)` 列 `[x1,y1,x2,y2,conf,cls]`
  - obb: `result.obb.data` → shape `(N, 10)` 列 `[x1,y1,x2,y2,x3,y3,x4,y4,conf,cls]`（4 角点 + conf + cls，共 10 列）

- **坐标偏移映射**：当前只对 `[x1,y1,x2,y2]` 加 offset。OBB 模式下需对全部 8 个坐标值（列 0~7）加 offset。

- **空检测返回 shape 统一**：OBB 模式下空数组返回 `np.empty((0, 10))`。

- **模型推理调用**：`self.model(crop, ...)` 在 OBB 模式下建议显式加 `task="obb"`。

- **建议实现方式**：`TileInferenceEngine.__init__` 新增 `task: str = "detect"` 参数，`run()` 中根据 `self.task` 走不同分支。

---

#### 3.2 `tile_nms.py`（第 5 层：跨块 NMS 融合器）— P0 必须改

- **`_iou_single()`**：当前实现为轴对齐 IoU。OBB 模式需要旋转框 IoU。
  - 建议接入 `cv2.rotatedRectangleIntersection` 或 `shapely` 进行多边形面积交并比计算。
  - 不考虑 shapely 可手动实现：将 4 个角点转为多边形，用 shoelace 公式求面积，用 Sutherland–Hodgman 求交集。

- **`nms_numpy()`**：本身与 IoU 类型无关（它只调用 `_iou_single`），但需要确保能处理 OBB 的 boxes shape `(N, 8)`。

- **`merge_tiles()`**：
  - 内部假设 `dets[:, :4]` 是 xyxy 坐标、`dets[:, 4]` 是 conf、`dets[:, 5]` 是 cls。OBB 模式下 conf 在列 8、cls 在列 9，需根据模式适配。
  - 建议新增 `task` 参数或 box_type 参数区分。

---

#### 3.3 `dynamic_tile_predictor.py`（第 6 层：帧级编排器）— P0 必须改

- **模型加载**：`YOLO(model_path)` 对 OBB 模型文件应能自动识别 task，但 `calibrate()` 调用 `model(dummy, verbose=False)` 时需确认 OBB 也能正常工作。建议 `__init__` 新增 `task="detect"` 参数，下传给 `TileInferenceEngine`。

- **`predict()` 直推路径**（tile_size >= 原图最大边时）：
  - 当前用 `result.boxes`，OBB 模式下需改为 `result.obb`。

- **`predict_batch()` 输出 txt 格式**：
  - detect: `cls x_center y_center w h conf`（5 值 + cls=6 列）
  - obb: `cls x1 y1 x2 y2 x3 y3 x4 y4 conf`（8 角点 + cls + conf？在 ultralytics obb label 格式中通常是 `cls x1 y1 x2 y2 x3 y3 x4 y4`，共 9 个值，不含 conf）
  - 需要确认 OBB label 的 YOLO 格式规范，按规范输出

- **OOM 重试链路**：当前 `except TilingOOMError` 中修改 tile_size 后重试的逻辑保持不变即可，因为 `TilingOOMError` 不关心 detection 数据结构。

---

#### 3.4 `benchmark_runner.py`（第 7 层：对比实验 + 出图）— P0 必须改，改动量最大

- **`--dataset` 参数**：新增 argparse 参数，choices=["visdrone", "dotav1"]，根据选择自动设置 `--model`、`--images`、`--labels` 的默认值。

- **`Strategy` 枚举**：`RESIZE_640` 在 dotav1 模式下应自动变为 `RESIZE_1024`（OBB 标准推理尺寸），或将其重命名为可配置参数（如通过 `self.resize_size` 实例属性控制）。

- **`_run_strategy()` 中 4 个策略分支**：
  - FULL_IMAGE：`result.boxes` → obb 模式用 `result.obb`
  - RESIZE_640：resize 尺寸根据 dataset 自动切换（640 vs 1024），坐标回放逻辑不变（都是线性 scale）
  - FIXED_TILE_1024：通过 `engine.run()` 和 `merge_tiles()`，这两个方法本身需要支持 obb，此处调用的上层逻辑不变
  - DYNAMIC_TILE：通过 `_run_dynamic_tile_strategy()` → `DynamicTilePredictor`，链路同上

- **输出 txt 格式**：根据 dataset 写不同格式——detect 写 `cls xc yc w h conf`，obb 写 `cls x1 y1 x2 y2 x3 y3 x4 y4 conf`（或 OBB 标准 label 格式）

- **`_compute_ap_per_class_from_txts()`**：当前使用轴对齐 IoU 计算 mAP。obb 模式下需实现旋转框 IoU 评估。或者如果 DOTAv1 labels 也采用 YOLO OBB 格式可以复用同逻辑，但 IoU 计算必须用旋转框。

---

#### 3.5 `tile_size_calculator.py`（第 2 层：分块尺寸决策器）— P1 建议改

- **校准文件隔离**：`CALIBRATION_PATH` 当前固定为 `tile_vram_calibration.json`。OBB 模型显存占用更大，需用独立校准文件（如 `tile_vram_calibration_obb.json`）。
  - 可以将 `CALIBRATION_PATH` 函数化：`def get_calibration_path(task="detect") -> Path`。

- **`calibrate()` 调用**：确认 `model(dummy, verbose=False)` 在 OBB 模型上能正常推理。如有问题，需加 `task` 参数。

---

#### 3.6 `__init__.py` — P2 轻微改动

- 导出目前够用，但如果有新增 OBB 专用类/函数（如 `get_calibration_path`），需补充导出。

---

### 四、无需修改的文件

| 文件 | 原因 |
|---|---|
| `vram_monitor.py` | 纯显存探针，与模型类型无关 |
| `image_slicer.py` | 纯图像几何切片，与模型类型无关 |
| `diagnose_vram.py` | 独立诊断脚本，后续可单独适配 |

---

### 五、总结

| 优先级 | 文件 | 核心改动 |
|---|---|---|
| **P0** | `benchmark_runner.py` | `--dataset` 参数 + 4 策略 OBB 化 + mAP + 输出格式 |
| **P0** | `tile_inference.py` | `result.boxes`→OBJ 按 task 分支 + 坐标 offset 从 4→8 值 |
| **P0** | `tile_nms.py` | 轴对齐 IoU→旋转框 IoU + 列索引按 task 适配 |
| **P0** | `dynamic_tile_predictor.py` | 直推路径 + 输出 txt 格式 + task 参数透传 |
| **P1** | `tile_size_calculator.py` | 校准文件按 task 隔离 |
| **P2** | `__init__.py` | 补充导出 |
| **无需改** | `vram_monitor.py`, `image_slicer.py` | 模型无关 |
