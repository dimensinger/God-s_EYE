# `test` 分类规则

`test/` 与 `core/` 使用同一组模块名，以便从生产入口直接定位对应的回归、开发版和历史版：

```text
test/
├── pipeline/
├── module_a_detection/
├── module_b_segmentation/
├── module_c_pose/
├── module_d_state/
├── temporal/
└── shared/
```

各模块内使用 `production/`、`integration/`、`development/`、`history/` 等层级表示用途。`development/solver_lab/` 是姿态研发隔离区：模拟平台、亚毫秒 native polish、全根和盲对应共处一处，但不得被 `run.py` 默认导入。
