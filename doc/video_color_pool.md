# 视频级颜色池化

实现按 C1–C7 顺序提交；旧模式默认保持不变，视频模式需显式启用。

## C1：公共采样

`sample_observation(obs, K)` 提供主色 Lab、原始均值、主色像素、
投影四边形、视角余弦、有效性和主色占比。无颜色统计参数时不依赖旧分类模型。
旧 D 传入原马氏参数，继续使用既有分类与过滤。

测试：`python -m unittest discover -s test/module_d_state/pooling -v`。

## C2：几何缓存

内部 `process_video(..., geometry_only=True)` 只运行 A/B/C，保存到运行目录的
`geometry/`。`GeometryCache` 核对完整状态、视频 SHA256、相机 K，并在重读时核对
帧序号、时间戳、像素摘要。缓存包含全部成功解码帧（包括几何拒绝帧）；解码失败
仍写入运行诊断，不伪造图像缓存。掩码采用压缩 NPZ，几何字段采用 JSON。

## C3：标定池

候选只依赖几何与真实掩码：可靠姿态、≥2中心、≥4角点、层角距90°倍数≤5°、
角点RMS<25px。按时间顺序分40段，每段随机选一帧，种子42；不足时取全部。
贴纸只用几何门控和主色占比，额外要求视角余弦≥0.5，不使用旧颜色预测。
`selection.json` 保存选帧与拒绝原因，`samples.json` 和 `patches/` 提供可追溯样本。

## C4：色板

六类加权Lab中位数聚类（30次、收敛0.5），参考色仅用于初始化与一对一命名。
每类≥10贴纸、≥3帧；中心间距须大于两类P90半径之和；P90/P95下限为3。
失败写 `calibration.json`；成功另写 `palette.json`、簇成员编号与六张原始贴纸检查图。
这些门限为初始工程参数，不能替代人工准确率验证。

## C5：启用与复用

```sh
python run.py /path/video.MOV --color-mode video-pool --output-dir output/pool_run --skip-beam-search --skip-visualize
python run.py /path/video.MOV --color-mode video-pool --reuse-geometry output/pool_run/geometry_stage/geometry --output-dir output/pool_rerun --skip-beam-search --skip-visualize
```

`--color-calibration-frames 40 --color-seed 42 --color-cube-angle-tol 5` 为默认值。
复用必须保持原来的 `--start-seconds` / `--max-frames`；旧最终PKL不是几何缓存。
默认 `--color-mode legacy` 仍走旧逐帧主管线。显式复用缓存也可运行 legacy。
视频色板有效时固定使用；失败整次回退，`timing_summary.json` 记录 requested/effective
模式、原因和缓存路径。`color_predictions.jsonl` 保存所有缓存帧的预测与拒绝原因。
新模式不运行旧马氏锁色、红橙翻转/少数派弃权或白色色度阈值。
P90唯一命中锁色、P95门控和独立UNKNOWN槽位保证不强迫填色；每色最多9块。
`facelet_mahal_dist`/`facelet_r90_mask` 在新模式为None，避免将欧氏统计误称马氏统计。

## C6：独立人工标注

```sh
python -m core.module_d_state.color_validation prepare --video /path/video.MOV --geometry output/pool_run/geometry_stage/geometry --selection output/pool_run/color_pool/selection.json --output output/color_validation
python -m core.module_d_state.color_validation annotate output/color_validation
```

默认从未参与标定的可靠姿态帧分段抽20帧（种子43），不要求正方体。
原图、贴纸编号与放大图不显示算法预测。`w/y/g/b/r/o` 六色、`u` 看不清、
`e` 投影错误、`z` 撤销、`n/p` 翻页、`q` 保存退出。每次编辑自动保存，可续标。
`labels.json` 是独立人工真值，不修改色板或预测；整个目录放在忽略的output中。
这是人工里程碑M1，需要用户判断真实颜色，不能由算法自动代填。

## C7：同缓存对照评估

完成人工标注M1后运行：

```sh
python -m core.module_d_state.color_evaluation --video /path/video.MOV --geometry output/pool_run/geometry_stage/geometry --pool-directory output/pool_run/color_pool --validation output/color_validation --legacy-stats test/module_d_state/development/color_analysis/mahal_params.json --output output/color_comparison
```

校验视频/几何指纹和标定/验证帧无交集，使用同一缓存分别运行两种D；不重跑模型。
`report.md/json` 给出已知准确率、覆盖率、正确/全部、红橙混淆、投影错误、帧拒绝率、耗时；
`*_confusion.csv/png` 包括 UNKNOWN 列，`samples.csv` 包括所有验证条目，`differences_*.jpg`
显示新旧不一致的贴纸。D原始输出与质量检查后可交付输出分别统计；缺失输出算UNKNOWN，
不只比较共同通过帧。未标注数量会披露；没有任何人工颜色真值时拒绝生成准确率报告。

色板有效性不等于准确率提升。人工标注不能由预测代填；当前默认模式不会自动切换。
如按这20帧调参，应将它们视为开发集并新增独立验证帧。原始视频、缓存、图片、标注
保留在忽略的 `output/` 中，只提交代码、测试与文档。

## 验证记录（2026-10-12）

- 旧D重构前后10组完整处理比较：颜色数组、位板与采样Lab一致。
- 主管线结构/容错测试43项，池化/缓存/标注/评估测试18项通过。
- 合成魔方通过实际投影、掩码采样、候选筛选、六类标定与检查图生成。
- 可控夹具通过同缓存双D评估和报告生成；它不是人工验证集，不能用于准确率结论。
- 真实视频开头与中段共6帧已调用现有A/B/C，均被C拒绝；中段缓存重读的帧号、时间戳与像素摘要核对通过，验证了空池整次回退与失败记录。
  当前环境OpenVINO CPU编译在沙箱内失败，沙箱外模型可运行。
- 人工里程碑M1及真实精度对照M2仍需实际标注，不会自动以算法预测替代真值。
