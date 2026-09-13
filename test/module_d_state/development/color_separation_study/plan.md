# 红/橙颜色分离研究计划

## 背景

当前管线在 CIELAB 3D 用 Mahalanobis 距离做 6 色分类，Red/Orange 椭球重叠严重。在 `bitboard_synthesizer.py` 中 R/O 被标记为 `_NON_ANCHOR_COLORS`，需额外几何约束才能勉强区分。单像素级 R/O 分类在中心点颜色识别等场景仍有需求。

## 目标

找到一个 ≥95% LOOCV 准确率的红/橙二分类方法。514 条标注（R=83, O=95），9 个视频源，覆盖多种光照。

## 研究步骤

### Step 1: 多空间特征提取

对每条 R/O 标注从 BGR 计算：
- OpenCV Lab (L,a,b) — 已有
- 标准 CIELAB (L*,a*,b*) — 当前管线用
- LCh (L*, C*, h°) — Lab 极坐标，hue 角最可能干净区分
- HSV (H, S, V) — RGB 派生的 hue
- 归一化 RGB (r,g) — r=R/(R+G+B), g=G/(R+G+B)，去光照
- 派生特征：a*−b*, a*/b*

### Step 2: 定量评估

每个空间/维度计算：
- Bhattacharyya 距离（高斯重叠度）
- 线性阈值 LOOCV 准确率
- 可视化 2D 散点图

### Step 3: 选出最佳方案

1. 若单维度 ≥95%，直接采用
2. 若需二维，用 LDA / 线性 SVM
3. 全量 LOOCV 验证

### Step 4: 输出

- `classifier.py` — 最终分类器，只依赖 numpy
- `outputs/report.json` — 所有定量指标
- `outputs/` — 散点图、直方图、对比图

## 退出条件

若所有空间最优 LOOCV < 90%，如实汇报，不强行上线。

## 产出物

```
test/color_separation_study/
├── CLAUDE.md
├── plan.md
├── study_red_orange.py     # 主分析脚本
├── classifier.py           # 最终分类器
├── outputs/                # 图 + report.json
└── README.md               # 结论摘要
```
