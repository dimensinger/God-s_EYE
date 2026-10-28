# 无身份、有噪声散点的魔方姿态解算：实现核查与文献比较

核查日期：2026-10-22。代码基点：`aa9e2e8f7b8408dfabb4513a87c06018dd811bb7`；核查期间主进程已将通过两个视频的版本推送到 `ytc_color_identfy1022`。本报告不修改运行代码、不重新测量推理性能。

**本项目的难点有文献依据：输入只知道“中心/角点”类型，不知道具体身份，同时存在漏检、误检、遮挡、模糊、对称性和层转形变，需要联合处理对应关系、连续姿态与解的歧义，而且要限制在线耗时。它比“给定可靠对应的刚体PnP”要求更多，但并不是此前无人研究的问题。** SoftPOSIT、全局无对应配准、BPnPNet等已经直接研究无身份点；工业系统也有无身份模板/表面匹配。当前方案应定位为利用魔方几何先验的专用工程折中，不能仅凭两段视频宣称通用最优或学术首创。

## 1. 当前实际管线：先分组检索，再匹配、学习修正和精化

不能用旧版AGENTS中的“中心颜色PnP → 三轴LM”描述当前执行路径。当前入口是 `run.py → extensions/latest/cli.py`，经独立姿态进程加载冻结family runtime。两视频通过的颜色实验没有替换这一姿态后端。

| 环节 | 已核验事实 | 主要源码证据 |
|---|---|---|
| 检测与输入 | L192定位、neck_mild 320关键点；观测含中心/角点类型和置信度，无具体3D点身份。转为规范相机、320方形ROI坐标 | [README](../../extensions/latest/README.md)、[make_query](../../extensions/latest/tools/new_runtime.py) |
| 有效点筛选 | `confidence50`：只有置信度≥0.5的点至少有4个且确有低分点时才过滤；否则保留原点集。并非所有<0.5点永远删除 | [query_policy.py](../../extensions/latest/tools/query_policy.py) |
| 离线几何库 | 完整8,695,003个成员、317,404个family；外部数组及权重有身份哈希，整体资源约2.34GB，不能把这个大小全归给模板参数 | [README](../../extensions/latest/README.md)、[资源清单](../../extensions/latest/asset_manifest.json) |
| family路由 | 按点类型查询膨胀5px的支持凸包；空间索引/scanline实现加速包含判断及单射可行性筛选 | [fast_dilated_lookup.py](../../extensions/latest/frozen_runtime/project/artifacts/pose_family_v1/pointcloud_support_lookup/hull_dilated5/fast_dilated_lookup.py)、[new_runtime.py](../../extensions/latest/tools/new_runtime.py) |
| 成员匹配 | family中的真实代表成员先做类型约束的一对一指派；未匹配观测加罚，未观测到的模型点不自动罚；短名单经bbox/视线约束映射到实际物理姿态 | [retrieval_candidates.py](../../extensions/latest/frozen_runtime/project/artifacts/learned_refinement_20261012/evaluation/retrieval_candidates.py)、[adapter.py](../../extensions/latest/frozen_runtime/diagnostics/failure_causes_20261013/compensation_full1024/adapter.py) |
| 补充召回 | compact/spare、三角形描述子索引、family多样性约束；补充索引20,991,215条记录。有显式池大小、拟合次数预算；零种子且观测≥6时可触发两点排除的补救 | [experiment.py](../../extensions/latest/frozen_runtime/plans/baseline_top1_recall_gap_20261014/family_fusedprep_batchlift706_clean1024_20261014/experiment.py)、[two-dummy](../../extensions/latest/frozen_runtime/plans/family_seed_recovery_20261014/zero_seed_two_dummy_20261014/install.py) |
| 学习修正 | 最多16个种子，一次批量near32网络前向；输出8维姿态增量，不是直接输出family类别；增量仍需物理有效且改善匹配代价 | [model.py](../../extensions/latest/frozen_runtime/project/artifacts/learned_refinement_20261012/model.py)、[pipeline_visible.py](../../extensions/latest/frozen_runtime/project/artifacts/learned_refinement_20261012/pose_speedup_20261013/pipeline_visible.py) |
| 连续精化 | 每个种子3步短LM，重新投影、可见性及类型匹配；保留合法父候选/修正候选，排序去重后最多16个 | 同上 |
| 实际接纳 | 只检查rank1对全部**有效**输入点能否满足ROI 5px匹配及物理约束。不是每个原始检测点；不是全局唯一性检验 | [full5_policy.py](../../extensions/latest/tools/full5_policy.py) |

因此，用户的“先分类、再匹配”概括抓住了分层缩小搜索空间的思想；技术表达建议改为：**离线几何家族组织与在线索引检索 → 类型约束匹配和补救召回 → 小规模学习修正与几何精化**。本次核查没有找到前置学习分类器将所有散点直接分类到317,404个family的证据；已读网络明确是候选条件化的8维修正器。

补充检索中可见16个三角形、每个K=4、固定池至多4096、精确假设至多64、补充拟合至多16等预算。代码明确写有 `selection_certified_within_admitted_fixed_transform_pool=False`。有限库、有限检索预算和top16输出共同带来速度，也意味着未返回的候选不能据此证明不存在。

**关键限制：`full5_policy.RULE` 明确设置 `cost_or_ambiguity_rejection=False`。** 老的歧义评估仍保存在 `prior_old_rule` 诊断中，但当前可靠性布尔值被full5/physical覆盖。它验证的是“当前第一候选解释了有效点”，而非“所有可行姿态只有这一个”。候选生成曾排除点也不代表最终接纳时可不解释它们：最终门控重新用全部有效点检验。

## 2. 为什么问题不能简化成一次PnP

可把任务写成一个示意优化问题：

\[
\min_{R,t,\theta_1,\theta_2,\pi,\mathcal I}
\sum_{i\in\mathcal I}\rho\!\left(\|u_i-\operatorname{proj}_K(RX_{\pi(i)}(\theta_1,\theta_2)+t)\|\right)
+\lambda\,\operatorname{penalty}(\mathcal I).
\]

其中 `π` 是类型相容的单射对应，`I` 是保留观测集合，投影点还要满足可见性/物理约束。这是解释问题结构的数学表示，**不是声称源码恰好最小化这个统一目标**。当前多阶段评分及full5政策有各自口径。

1. **对应关系与姿态互相依赖。** 有对应时能估姿态，有姿态时能投影匹配；二者同时未知会带来多个局部极值。SoftPOSIT已将其作为核心问题，而非机器人应用中顺手的一次PnP。[SoftPOSIT作者原文](https://www.cs.umd.edu/~hjs/pubs/davideccv02.pdf)
2. **类别不是身份。** 若看到2个中心和5个角点，忽略可见性、对称性及几何剪枝，指派数量是 `P(6,2)×P(8,5)=30×6720=201,600`。这是未剪枝排列数，**不是实际PnP调用数或复杂度下界**；最小点集、对称约简和检索能大幅削减。它仍说明“只有十来个点”不等于没有组合搜索。
3. **层转使模型点随参数改变。** 当前 `q` 为整体旋转3维、平移3维、上下层角2维，局部活动轴规范为z。普通固定刚体PnP并不同时估计这两个形变参数。观测点缺少某一层的有效约束时，该层角度可能弱可观测或不可观测；加快优化器不能补出缺失信息。
4. **必须区分两种歧义。** 无颜色正方体的24个整体旋转可构成几何等价类/坐标规范，应按对称等价评估，并由后续颜色及状态确定物理面；不应都计为姿态错误。遮挡、近仿射投影或层角不可观测又可能产生**非等价**多解。层转后的具体等价关系依赖几何状态，不能机械地把所有帧都按静态立方体群处理。
5. **小残差不证明唯一，也不证明是真实解。** 即便点身份已知，P3P可有多解；平面近仿射场景IPPE返回两个候选，噪声下重投影残差可能分不出真实解。[OpenCV PnP说明](https://docs.opencv.org/4.7.0/d5/d1f/calib3d_solvePnP.html)、[IPPE作者实现说明](https://raw.githubusercontent.com/tobycollins/IPPE/master/README.md)

也有有利条件：已知相机、固定尺寸和几何、只有两个点类型、单个目标ROI、受限关节结构、视频连续性，以及后续颜色和离散魔方状态。这些先验正适合离线预计算、类型路由、多假设时序筛选。不能把本题与任意大型无结构场景配准直接等同。

## 3. 相关路线与适用边界

下表中“适用判断”是结合本项目输入条件所作推断，尚未在同一基准上复现这些方法。

| 路线与一次来源 | 输入和处理方式 | 对漏点/杂点/对称性及多解的意义 | 对本项目的判断 |
|---|---|---|---|
| **SoftPOSIT**，David等，ECCV2002 / IJCV2004：[作者论文](https://www.cs.umd.edu/~hjs/pubs/davideccv02.pdf)、[期刊DOI](https://doi.org/10.1023/B:VISI.0000025800.10423.1f) | 无对应2D点和固定刚体3D点；软指派、退火与POSIT交替优化 | 研究了杂点、遮挡及噪声；局部优化需要好的初始化/多次启动，不是全解证书 | 可做检索种子后的软匹配对照；须扩展层角与可见性，不宜指望单次启动解决所有歧义 |
| **无对应全局2D–3D配准**，Brown等，ICCV2015：[原论文](https://openaccess.thecvf.com/content_iccv_2015/papers/Brown_Globally_Optimal_2D-3D_ICCV_2015_paper.pdf) | 已标定、无对应点或线；分支定界及退火加速 | 为特定配准目标给全局最优保证，可处理杂点；全局最优不等于真实姿态唯一 | 有价值的离线严格对照；直接扩展8维层转及实时预算有额外成本 |
| **GOPAC**，Campbell等，ICCV2017：[作者预印本](https://arxiv.org/pdf/1709.09384) | 无对应2D/3D点；6维姿态分支定界，最大化角度阈值内点数 | 可联合对应与pose；论文明确区分最大内点成功与真实姿态成功，遮挡对称CAD仍会多解 | 最适合支撑“找到最优也未必知道真解”的论点；可用于小样本离线歧义审计 |
| **GOSMA**，Campbell等：[作者论文](https://arxiv.org/abs/1812.01232) | 球面混合分布的2D–3D对齐；6维分支定界，可用语义标签和GPU边界计算 | 通过分布目标降低硬匹配依赖；仍需区分目标最优与可观测唯一 | 中心/角点类型可作为标签；密度估计和少量重复点是否合适必须验证 |
| **BPnPNet**，Campbell、Liu、Gould，ECCV2020：[原论文](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470239.pdf) | 无对应点坐标；学习点集特征、Sinkhorn软匹配、RANSAC初始化、加权可微PnP | 学习缩小对应空间并抗杂点；论文所说global是无需pose初值，不等于可认证全局最优或返回全部解 | 最接近“学习减少组合搜索”的替代；仍需为层转、极少点和对称轨道重新训练/设计，不能直接替换模型文件 |
| **MinCD-PnP / MinCD-Net**，An等，ICCV2025：[作者全文](https://arxiv.org/html/2507.15257v1)、[会议论文](https://openaccess.thecvf.com/content/ICCV2025/html/An_MinCD-PnP_Learning_2D-3D_Correspondences_with_Approximate_Blind_PnP_ICCV_2025_paper.html) | 用近似blind-PnP/Chamfer监督改进图像到点云对应学习；包含图像及点云特征 | 关注有噪声对应对可微PnP训练的影响；不是输入几个无纹理散点就保证全解的通用求解器 | 可借鉴训练目标；输入信息、规模和任务与本项目不同。Chamfer若不加单射约束可让多个观测依赖同一模型点，须另作审查 |
| **EPOS**，Hodaň、Baráth、Matas，CVPR2020：[论文](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hodan_EPOS_Estimating_6D_Pose_of_Objects_With_Symmetries_CVPR_2020_paper.pdf)、[作者项目页](https://cmp.felk.cvut.cz/epos/) | RGB图像+刚体CAD；表面fragment分类与坐标回归，允许像素对应多个3D位置，再鲁棒估姿态 | 对称对象不强迫一对一身份预测，保留多候选；针对刚体外观有专门训练 | 是“分类/局部回归+匹配”成熟先例；对本项目启示在保留身份歧义，代价是改变检测接口和增加标注/合成训练 |
| **GPU同伦**，Chien等，CVPR2022：[会议原文](https://openaccess.thecvf.com/content/CVPR2022/html/Chien_GPU-Based_Homotopy_Continuation_for_Minimal_Problems_in_Computer_Vision_CVPR_2022_paper.html)、[作者代码](https://github.com/Brown-LEMS/Homotopy-Continuation-Tracker-on-GPU) | 对固定形式多项式最小问题并行追踪根；不自动解决未知点身份 | 全根路线对发现有限多解有价值；路径数、奇异性、有限精度及物理筛选仍有成本 | 保留作离线oracle/短名单后全根求解。不能把我们某次实现的噪声敏感归结为同伦理论本身必然不稳定 |
| **LINEMOD工程实现**：[OpenCV Detector](https://docs.opencv.org/4.13.0/d7/d07/classcv_1_1linemod_1_1Detector.html)、[模态定义](https://docs.opencv.org/4.13.0/d7/d7a/linemod_8hpp.html) | 图像模板金字塔，低分辨率全局匹配后逐级局部精化；LINE用梯度，LINEMOD还用深度法线 | 通过外观/轮廓模板避免先提供角点身份，但需覆盖视角与遮挡 | 说明模板路线有工程先例；本项目是稀疏几何库，不能照搬RGB-D时延；双层角扩展会增加模板维度 |
| **HALCON 3D shape matching**：[厂商手册](https://www.mvtec.com/doc/halcon/2411/en/find_shape_model_3d.html) | 已知CAD及相机，图像中匹配3D模型；姿态范围、金字塔、贪心参数控制搜索 | 输出多个匹配及局部协方差；文档明确速度/漏检权衡，协方差只反映内部精度 | 无身份工业视觉并不罕见；但局部协方差不能代表所有远处分离的多解，刚体CAD也不覆盖未知层转 |
| **ArUco / PPF / ICP**：[OpenCV ArUco](https://docs.opencv.org/3.4.20/d5/dae/tutorial_aruco_detection.html)、[PPF](https://docs.opencv.org/4.12.0/d5/d52/ppf__match__3d_8hpp.html)、[ICP](https://docs.opencv.org/5.0/extra_modules/classcv_1_1ppf__match__3d_1_1ICP.html) | ArUco提供marker ID及有序角点；PPF/ICP处理3D模型和3D场景 | 有的工业方案靠身份，有的靠深度几何/法线；不是都要求点ID | 要比较输入信息：单目2D散点缺少深度，不能把3D–3D刚体配准的成功率/速度直接拿来比较 |

**证据最直接的一点来自GOPAC，而不是我们对失败经历的解释：** 论文第6节明确指出全局最优可能不等于真实变换，因为对称性可产生多个全局最优，噪声也可产生错误最优；其重复CAD实验在高遮挡下出现内点目标正确、姿态仍错的现象。这与本项目“穷举并选最小残差仍不足”的问题高度相关。[GOPAC第6节](https://arxiv.org/pdf/1709.09384)

## 4. 时间数字：只在各自条件下解释

| 来源 | 数字与口径 | 限制 |
|---|---|---|
| 本地旧串行成功trace | 姿态489次累计35.91秒，均值约73.44ms；既有汇报典型值约50ms。527帧端到端332.40秒，含读取、模型、分割、搜索等 | [历史报告](../../experiments/acceleration_20261022/REPORT.md)与[trace](../../experiments/acceleration_20261022/trace.json)。不能用50ms×帧数代替实测总耗时 |
| 本地新配置yyf7.5单次日志，本次重新统计 | pose489次：均值76.86ms、中位63.71ms、P95 132.64ms；完整视频195.03秒，54/54 | 计时来自调用`pose_solver.process`的主机墙钟，含调用边界开销和首帧冷启动；流水争用环境，不是纯数学内核 |
| 本地新配置IMG_2251单次日志，本次重新统计 | pose859次：均值76.16ms、中位64.70ms、P95 113.46ms；完整视频343.44秒，54/54 | 同上；不是对照论文benchmark。两视频CPU运行，主环境torch请求4线程、OpenCV记录12线程，无CPU亲和绑定 |
| BPnPNet原论文表1/2 | ModelNet40平均0.1秒，MegaDepth平均0.2秒；实现环境报告单Titan V GPU | 点数、数据分布与魔方不同；比较基线设30秒截断，不能把截断值当基线收敛时间或宣称固定倍数优势 |
| EPOS原论文Speed段 | 平均0.75秒/图；6核i7-8700K、64GB RAM、Nvidia P100 | 含RGB网络和物体pose估计，不是与本项目姿态子阶段同口径 |
| GOPAC、SoftPOSIT、GPU-HC、MinCD-PnP | 本次不填一个脱离实验配置的“通用每帧毫秒” | 未拿到与本项目输入、硬件及精度匹配的复现；GPU-HC不同版本摘要加速倍数亦不同，本报告不混用 |

本地统计源为 `output/yyf_color_recovery_regression_20261022/experimental/run/frame_timings.jsonl` 和 `output/img2251_test_20261022/fresh_blue_guard_cost2/frame_timings.jsonl`：取`pose>0`项，秒乘1000，中位数及线性插值95分位。两段视频总计数分别527/918，最终接纳296/689；pose调用次数、几何通过帧数、颜色最终接纳帧数必须分开。

论文速度来源：[BPnPNet表1/2与实现细节](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470239.pdf)、[EPOS Speed段](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hodan_EPOS_Estimating_6D_Pose_of_Objects_With_Symmetries_CVPR_2020_paper.pdf)。不能据此判断当前算法比这些方法快或慢；真正公平的比较需同一观测、同一硬件、相同精度/接纳条件。

## 5. 历史路线：经验与证据分开

| 用户报告的尝试 | 本次可核查的证据与解释 | 不应推导的结论 |
|---|---|---|
| 中心PnP再角点精化，可靠帧太少 | 作为用户报告经验保留。本次未重跑旧版本；中心数量不足、颜色身份不稳及遮挡确会使初始化受限，但需逐帧统计才能量化因果 | 不能声称所有中心引导PnP都无效 |
| 枚举角/中心对应，每个PnP，难判断不唯一 | 文献和多解API支持这个风险；枚举对应若求解器只返回一个根仍会漏多解，完整求根也不自动解决噪声下可辨识性 | 不能说PnP根本不能返回多解，OpenCV已有solvePnPGeneric/P3P等接口 |
| 无噪声到有噪声参数同伦，慢且敏感 | 本地[半解析加速验收记录](../cube_pnp_semianalytic_acceleration_acceptance.md)记载一例首系统21.84秒，复用96起始根仍1.51–3.76秒/系统且8–32条路径失败；本次只读记录，未复验 | 这是特定公式、实现与硬件记录，不是对同伦方法的普遍否定；GPU-HC提供了反例方向 |
| 构建模板库但库太大 | 当前869.5万成员、约2.34GB整体资源印证在线遍历负担；当前用family索引、代表成员、有限短名单降低成本 | 当前在线过程不是把全部869.5万逐一跑PnP，也不能称有限库覆盖所有连续物理解 |
| 最终分类后匹配 | 已核验为family几何路由+匹配+候选条件化神经修正+短LM | 不把family分组等同于已实现监督分类网络；不把“两视频解通”升级为可认证唯一解 |

同一份旧验收记录还报告：某三点theta代理在原20例上top8全召回，但新100例top16仅93/100、top64为97/100，需要256才全召回。这个**已存档、未在本次重跑**的结果，比泛称“参数很多所以难”更能说明候选召回、速度和泛化之间的真实取舍。

## 6. 接下来值得做的对照，不建议立即推翻当前实现

**先建立歧义与速度联合基准。** 两段视频54/54说明序列级任务可行；yyf7.5还与人工规范化序列相同，IMG_2251没有逐动作GT。它们不能衡量每帧pose精度、等价类召回、非等价歧义漏报，也不能证明对别的场景泛化。应固定检测输入，避免把检测器变化混进pose比较。

建议将合成数据按中心/角点数、跨层覆盖、遮挡、噪声/杂点、层角、视角、模糊分层，并加入已知非等价多解与近退化案例。报告：top1与topK的对称等价pose召回、非等价可行解覆盖、歧义误判率、接纳率及错误接纳率、层角/投影误差、P50/P95/P99、冷启动、RSS与库大小。绝不能只用被接纳帧的准确率；大量拒绝会掩盖失败。

| 优先级 | 对照方案 | 能回答什么 | 主要风险 |
|---|---|---|---|
| 1 | 保留当前库，记录检索/排序/精化前后的候选召回及分离解；用少量高预算离线多初值/全局或全根结果审计 | 失败是库覆盖、路由漏召回、精化、排序，还是本来不可辨识？ | 离线多初值本身也不是完备oracle，须标记证据等级 |
| 2 | 当前种子后比较硬匹配、SoftPOSIT式软匹配/退火及类型约束Sinkhorn | 是否能减少噪声错配而不损失速度？ | 重复点附近软平均可能产生不物理的折中；仍需单射、可见性和物理检查 |
| 3 | 多模态时序姿态候选，或在姿态歧义帧使用可靠颜色作为软证据 | 能否用相邻观测消除非等价多解，同时避免强门控丢帧？ | 红橙/蓝绿错色会污染几何；层转突变不能用简单平均平滑，需保留假设 |
| 4 | BPnPNet式学习匹配或EPOS式局部身份候选，用大量合成几何训练 | 能否用小网络替代一部分大库路由，并维持topK召回？ | 对称标签必须按等价类/多标签处理；合成噪声与真实检测误差有域差异 |
| 5 | 短名单后的专用代数/同伦全根求解 | 能否给困难帧更完整的有限解集合？ | 最小系统根完整不等于含杂点的全局组合完整；只适合作慢速回退/离线诊断后再决定在线化 |

局部Jacobian奇异值可提示弱可观测方向，候选间的姿态距离与代价差可提示多峰；**两者都不是全局唯一性证书**。建议先输出 `well_constrained / ambiguous / insufficient_evidence` 等诊断并校准，再决定是否改变接纳策略，避免重现“严格拒绝使可用帧太少”。这是方案建议，尚未实现或验收。

## 7. 可直接用于项目介绍的表述

> 本系统的姿态模块面对的是带类型但没有身份的二维关键点：不仅要估计魔方整体姿态，还要同时推断点的对应关系与转层角度。遮挡和检测噪声可能使多个不同状态都解释当前画面，而立方体本身又存在几何对称。已有研究表明，无对应2D–3D配准需要在局部优化、全局搜索和学习匹配之间权衡；即使优化达到全局最优，也不保证在对称或欠约束观测下恢复唯一真实姿态。我们因此采用离线几何家族索引缩小候选范围，结合类型约束匹配、学习修正和短程几何精化，以有限候选预算取得可用的速度与召回率。目前两个完整视频已通过序列还原验证；单帧歧义识别和跨场景泛化仍是需要独立测量的能力。

支持这段表述的优先阅读顺序：

1. [SoftPOSIT，IJCV2004](https://doi.org/10.1023/B:VISI.0000025800.10423.1f)：无对应联合pose/匹配这一问题已有明确研究传统。
2. [GOPAC，ICCV2017](https://arxiv.org/pdf/1709.09384)：全局最优、杂点和对称/多解边界；尤其第6节。
3. [BPnPNet，ECCV2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470239.pdf)：学习匹配+几何优化如何缩小搜索空间，及速度/实验条件。
4. [EPOS，CVPR2020](https://cmp.felk.cvut.cz/epos/)：显式保留多重对应来处理对称，提供分类/局部匹配工程方向。
5. [GPU-HC，CVPR2022](https://openaccess.thecvf.com/content/CVPR2022/html/Chien_GPU-Based_Homotopy_Continuation_for_Minimal_Problems_in_Computer_Vision_CVPR_2022_paper.html)：全根求解与速度的另一条路线，避免把一次同伦失败写成方法不可行。

检索范围为SoftPOSIT、blind/unlabeled PnP、correspondence-free 2D–3D registration、对称姿态、多项式同伦和工业模板/点云接口，采用作者论文、会议论文页、作者代码及官方文档。并非系统综述或新颖性穷尽检索。Brown2015的会议PDF直连本次返回403，方法信息由会议检索摘要和[作者机构存档元数据](https://repository.mdx.ac.uk/item/864v9)交叉核对；因此不引用其未核验的具体速度。MinCD使用可访问的作者全文与会议检索条目；会议页面直连也返回403，未据此填未经核验的运行速度。
