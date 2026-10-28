# 颜色提取管线总结（Red/Orange 专项）

## Module C：`identify_centers_by_color` — 中心点颜色识别

**仅处理 YOLO 检出的中心点**（≤3 个），用于破对称性 → 位姿解算。

1. 圆形 RoI 采样 → ∩ cube_mask → 内缩 1px → k-means k=2 → 取大簇 Lab 中位数
2. **蓝/白 Logo 修正**：大簇为 Blue 且小簇为白（L*>60, |a*|<12, |b*|<12）且白色远离中心 → 取白色簇
3. Mahalanobis 椭球距离：6 个椭球最近者 → 判定面身份
4. **对 R/O 无特殊处理** — 就是 6 色 Mahalanobis 最近邻

**Module C 输出**：`centers_dict = {physical_id: (x, y)}`，直接喂给 PnP + LM 解位姿。

---

## Module D：`BitboardSynthesizer` — 全 54 面元颜色

### Stage 1 — 逐面元采样

54 个面元投影 → 圆形 RoI → ∩ cube_mask → 内缩 1px → k-means k=2 → 最大簇中位数 → 得到 54 个 Lab 值

### Stage 2a — 跨面元聚类 (`cluster_facelet_colors`)

可见面元的 Lab → k-means k=6（WCA 标准色为初始中心，L* 权重 0.5）→ 学到 6 个簇中心 `learned_centers` → 6×6 Hungarian 把簇映射到 WCA 颜色 → `cluster_to_color_id`

### Stage 2b — 面→色 布局推断

锚点策略：只用 W/Y/G/B（排除 R/O），≥2 个锚点 → 24 旋转中唯一匹配 → 直接确定 R/O 归属。锚点不足时回退到 Lab 距离最小化枚举 24 旋转。

### Stage 2c — 6×9 Hungarian 全局分配

每面元到 6 个簇的加权 Lab 距离 + face-bias（同面倾向该面中心色）+ Mahalanobis 硬锁（唯一命中 r90 的直接定色）→ 扩展代价矩阵 → Hungarian 分配 54 面元

**R/O 在这里容易互换**：Red 和 Orange 的 Lab 簇中心接近，6×6 Hungarian 可能把两者合并（都映射到 Red 或都映射到 Orange）。

### Stage 2d — R/O 精修 (`_refine_red_orange`)

只针对已被分配为 R/O 的面元：

1. **少数派弃权**：n_R ≤ 1 或 n_O ≤ 1 → 少数方全标 UNKNOWN
2. **椭球远距离弃权**：到 R 和 O 两个 Mahalanobis 椭球都 > 8.0 → UNKNOWN
3. **逐像素投票**：采样像素 BGR → `RedOrangeClassifier.classify()` → a*-b* 判据：
   - `a*-b* > 4.5` → Red
   - `a*-b* < -3.5` → Orange
   - **`a*-b* ∈ [-3.5, 4.5]`** → **返回 None（弃权，不投票）**
4. **翻转条件**：`classifier_label != hungarian_label` 且 `classifier_label is not None` 且多数派 > 60%

### 后续过滤

- cos(视角) < 0.5 的 R/O 面元 → UNKNOWN
- 无角点约束层 → 该层所有面元 → UNKNOWN

---

## 关键问题

如果 Stage 2a 聚类就把 R/O 合并了（`cluster_to_color_id` 里没有 Orange 簇），那么 Hungarian 分配时 R/O 面元只能抢 Red 的 9 个槽位，少数派弃权会丢掉本该是 Orange 的面元。逐像素分类器只能在 Hungarian 已经分错的情况下纠正，但模糊区间的像素弃权后无法提供有效的纠正信号。
