# Debug Session: vram-underreporting-bug

**Status:** [OPEN]
**Created:** 2026-06-11
**Symptom:** Peak VRAM 显示 ~130MB，远低于预期（YOLOv8s 应为 1500-4000MB）
**Applies to:** benchmark_runner.py, dynamic_tile_predictor.py

## Current Fix Status
- [x] `max_memory_allocated` → `max_memory_reserved` (benchmark_runner.py L271, dynamic_tile_predictor.py L113, L163)
- [x] 删除 dynamic_tile_predictor.py predict() 内的 `reset_peak_memory_stats()` (L92)
- [x] 删除 benchmark_runner.py for 循环内的 `reset_peak_memory_stats()` (L219)
- [x] `reset_peak_memory_stats()` 保留在 _run_strategy 模型加载前 (L204)
