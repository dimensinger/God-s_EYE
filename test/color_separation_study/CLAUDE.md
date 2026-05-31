# CLAUDE.md — color_separation_study

## 约束

- **不修改本目录外的任何文件**。这是独立研究区，只读外部数据。
- **单文件自包含**。分析脚本只依赖 `numpy`, `cv2`（仅颜色转换），不 import 项目内部模块。
- **最终产物 `classifier.py` 只依赖 `numpy`**，可被 pipeline 直接 import。

## 脚本规范

- 每个脚本跑到底出结果，不允许半成品提交。
- 所有参数在脚本顶部常量区声明，不接命令行参数（保持简单）。
- 输出图写入 `outputs/`，定量指标写入 `outputs/report.json`。

## 日志规范

- 脚本运行开头打印：数据量、特征空间、参数。
- 每个关键步骤打印一行结果（如：`LOOCV accuracy: 0.932 (R: 0.91, O: 0.95)`）。
- 不要无意义的进度条或噪音日志。

## Git 规范

- 每次实验前后各 commit 一次，message 格式：
  - 实验前：`exp: <描述> (before)`
  - 实验后：`exp: <描述> — acc=0.xxx`
- `outputs/` 目录 gitignore（图不提交），但 `report.json` 提交。
- 回退时用 `git revert`，不用 `git reset --hard`。

## 数据

- 标注文件：`../label_color.merged_annotations.json`（只读）
- R=4 (color_id), O=5, GLARE=-1

## 诚实原则

- 评价用 LOOCV（leave-one-out cross-validation），不报告 train/test split 的结果。
- 打不到 95% 就如实汇报最优解，不造数据不调参到过拟合。
