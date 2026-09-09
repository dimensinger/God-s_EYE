# Cube-PnP 研究原型：数学推导、算法与复现实录

## 1. 本文档的边界

本文记录 2026-09-09 完成的两阶段研究原型：

1. 已知四个二维—三维对应时，构造并求解 Cube-PnP 的全部有限复根，再筛选全部
   物理实根；
2. 中心点与角点身份未知时，生成离散对应假设，用四点全根和另外 1–3 个无身份
   点验证，检查最终候选集合是否包含真值。

这套代码位于 `test/positionSolve/`，是离线 oracle 和算法实验台，尚未接入生产
Module C。当前结论只覆盖相机内参已知、规范活动轴为 z、无畸变、无噪声、无
误检且中心/角点类型已知的合成数据。

“全部实根”只用于四点固定对应的零维多项式系统。覆盖角度初值的 SciPy
最小二乘版本只能称为数值根枚举器，不能证明没有漏根。

## 2. 几何模型与记号

相机内参为 \(K\)，相机外参为 \((R,t)\)。对模型点 \(X_i\)，透视投影为

\[
\hat u_i(q)=\pi\!\left(K\left(RX_i(\theta_1,\theta_2)+t\right)\right),
\qquad
q=(r_x,r_y,r_z,t_x,t_y,t_z,\theta_1,\theta_2),
\]

其中 \(\pi([x,y,z]^T)=[x/z,y/z]^T\)。因此完整状态有八个连续自由度：整体
旋转 3、平移 3、两端层角度 2。

模型把活动轴规范固定为 z：

- 静态中心点 \(M_i\) 不随层角变化；
- 上层角点使用 \(R_z(-\theta_1)\)；
- 下层角点使用 \(R_z(+\theta_2)\)；
- \(\theta_1,\theta_2\in[-45^\circ,45^\circ]\)。

只观察无颜色身份的几何点集时，x/y/z 三种活动轴可由立方体本体坐标旋转映射到
z，并吸收到 \(R\) 中。因此研究求解器不把 axis 作为额外变量。引入颜色身份后，
这种规范变换必须同步更新 face/color 映射，不能直接忽略。

## 3. 固定对应的局部可辨识性

给定对应 \(\sigma\)，重投影残差写成

\[
r_\sigma(q)=
\begin{bmatrix}
\hat u_{\sigma(1)}(q)-u_1\\
\vdots\\
\hat u_{\sigma(n)}(q)-u_n
\end{bmatrix}\in\mathbb R^{2n}.
\]

在真值 \(q^*\) 附近线性化：

\[
r_\sigma(q^*+\delta q)\approx r_\sigma(q^*)+J(q^*)\delta q,
\qquad
J=\frac{\partial r_\sigma}{\partial q}\in\mathbb R^{2n\times 8}.
\]

若 \(\operatorname{rank}(J)=8\)，真值在该对应下局部可辨识；若秩小于 8，存在
一阶不改变图像的参数方向。尺度化雅可比把 1 个参数单位定义为整体/层旋转
1 度或平移 0.03（魔方边长的 1%），使奇异值不被“弧度与长度的单位选择”主导。
最小奇异值 \(\sigma_{\min}(J)\) 越大，最弱参数方向也能引起越明显的图像变化；
接近零则表示病态或退化。

固定测试姿态的结果为：

| 点配置 | rank | \(\sigma_{\min}\) | 解释 |
|---|---:|---:|---|
| 7 个可见外角 | 7 | `1.09e-9` | 连续 z 规范自由度 |
| 外角 + z 轴中心 | 7 | `1.11e-9` | 轴上中心不能破除规范 |
| 外角 + 非轴中心 | 8 | `1.595` | 局部满秩 |
| 全部 10 个可见点 | 8 | `2.257` | 局部满秩且条件更好 |

可见集合中共有 96 个满秩四点子集；本例条件最强的是
`M3,V0,V5,V7`，尺度化重投影雅可比的 \(\sigma_{\min}=1.0738\)。

## 4. 四点固定对应的 8×8 多项式系统

### 4.1 消去相机姿态

将像素点反投影并归一化为相机射线

\[
b_i=\frac{K^{-1}[u_i^T,1]^T}{\|K^{-1}[u_i^T,1]^T\|},
\qquad Y_i=\lambda_i b_i,
\]

其中 \(\lambda_i\) 是沿单位射线的深度。刚体变换保持点对距离，因此对四点的
每一对 \((i,j)\) 有

\[
\lambda_i^2+\lambda_j^2-2(b_i^Tb_j)\lambda_i\lambda_j
=\|X_i(\theta_1,\theta_2)-X_j(\theta_1,\theta_2)\|^2.
\]

这一步从方程中消去了 \(R,t\)，只留下四个深度和两个层角。

### 4.2 层角的多项式化

令

\[
c_k=\cos\theta_k,\qquad s_k=\sin\theta_k,
\qquad c_k^2+s_k^2=1.
\]

由于绕 z 旋转的坐标对 \((c_k,s_k)\) 是仿射的，每个模型点可写为

\[
X_i=a_i+A_iw,\qquad w=(c_1,s_1,c_2,s_2)^T.
\]

于是距离平方 \(\|X_i-X_j\|^2\) 是 \(w\) 的二次多项式。最终变量顺序为

\[
z=(\lambda_0,\lambda_1,\lambda_2,\lambda_3,c_1,s_1,c_2,s_2)^T,
\]

六条点对距离方程加两条单位圆方程构成 8 个变量、8 条二次方程。实现统一存为

\[
f_k(z)=z^TQ_kz+l_k^Tz+d_k=0.
\]

总次数 Bézout 上界是 \(2^8=256\)。当前固定 fixture 的稀疏表示只有 55 个
非零单项式；GT 回代最大残差 `7.105e-14`，目标多项式雅可比满秩 8，奇异值为
`[35.5197, 16.1565, 12.6535, 6.0561, 3.6344, 0.5750, 0.5380, 0.1511]`。

### 4.3 全根、姿态恢复与物理筛选

Python 写出稀疏多项式，Julia/HomotopyContinuation.jl 用 polyhedral homotopy
追踪全部路径。后端对失败路径使用固定随机种子重试，并要求各次有限根数量一致。
根集合依次经过：

1. 数值复根去重；
2. 虚部和原方程残差检查；
3. 四个射线深度全部为正；
4. 两个角度位于物理范围；
5. 用 Kabsch 从 \(X_i\leftrightarrow\lambda_i b_i\) 恢复 proper \(R,t\)；
6. 三维配准、相机 z 深度和像素重投影检查。

一般位置下稳定追踪 256 条路径，其中 96 个有限非奇异复根、160 个无穷远端点。
固定 `M3,V0,V5,V7` 样本得到 12 个数值实根、6 个正深度根、1 个物理解，正确
恢复 `(22°, -15°)`，最大方程残差 `2.501e-14`，重投影 RMS
`4.896e-12 px`。五个随机一般位置样本的有限复根数都为 96，物理解为 1–2 个，
GT recall 为 5/5。

## 5. 已知退化：连续规范自由度

若只使用动态外角，则以下一参数变换保持三维点经相机后的坐标不变：

\[
R'=R R_z(\delta),\qquad
\theta_1'=\theta_1+\delta,\qquad
\theta_2'=\theta_2-\delta.
\]

因为上层有 \(R_z(\delta)R_z(-\theta_1-\delta)=R_z(-\theta_1)\)，下层也有
\(R_z(\delta)R_z(\theta_2-\delta)=R_z(\theta_2)\)。位于 z 轴上的中心同样不受
\(R_z(\delta)\) 影响，所以也不能破除这一自由度。至少一个非 z 轴静态中心，且
角点覆盖上下两层，是当前四点全根 oracle 的必要结构条件。

代码会在调用零维同伦前显式拒绝纯角点和“角点 + 轴上中心”，避免把正维解集
误报为有限全根。

## 6. 未知对应：对应优先生成与冗余验证

输入被分成两个无序集合：中心观测 \(U_C\) 和角点观测 \(U_V\)。类型已知，但
集合内部身份未知。默认生成器执行：

1. 选择一个观测中心；
2. 利用绕 z 的四重本体对称，将其模型身份规范为侧面中心 `M3`；
3. 选择三个观测角点，并枚举三个互异模型角点的有序对应；用固定 `M3` 的
   D4 稳定子群在生成阶段只保留一个轨道代表；
4. 只保留同时包含上、下层角点的组合；
5. 在粗 \((\theta_1,\theta_2)\) 网格上运行 SQPnP；
6. 过滤负深度，用全部现有观测分别在中心/角点类型内做匈牙利一对一分配；
7. 按完整 D4 对称轨道的规范 key 对离散映射去重和排序；
8. 固定新映射重新做 8 参数最小二乘，重新分配，至多迭代三次直到自洽；
9. 为每个映射选择多项式雅可比 \(\sigma_{\min}\) 最大的满秩四点子集；
10. 数值根枚举作廉价门控，对通过者调用四点全根 oracle；
11. 对通过确认的代表解析展开八个 D4 变换，将每个物理根投影到全部 4+q 个
    输入点，再做匈牙利验证并保留所有零误差解。

商空间约简前，三角点模型有序对应总数为

\[
P(8,3)-2P(4,3)=336-48=288,
\]

固定规范中心 `M3` 在 D4 中的稳定子群阶为 2，它将这 288 个对应两两配对，默认
只枚举 144 个规范代表。因此当前粗候选数为

\[
N_{raw}=n_C\binom{n_V}{3}\,144\,|G_\theta|^2.
\]

当前默认角度网格是 `(-40°,0°,40°)`，即 \(|G_\theta|^2=9\)。这说明
“4+1/2/3”本身不足以确定运行量，中心与角点的组成同样重要。当前固定 fixture
是最小 `1C+3V`，额外点依次为 `C,C,V`，所以约简后的 raw 结构计数分别是
2,592、3,888、15,552；其中 4+1 已由完整链路实测。随机六例的点型组合不同，
还出现了 4+2 的 10,368 和 4+3 的 25,920。

旧版“先做 SO(3) coarse search，再从 top-k 姿态提取对应”的路线在六个随机稀疏
样本中只召回 2/6，不能作为完备生成器。默认的对应优先生成器在相同层次的随机
无噪声测试中召回 6/6。

## 7. 为什么 GT 验证误差理论上应为零

无噪声、相机模型一致且 GT 对应存在时，GT 必然满足全部观测方程，因此其理论
重投影误差是零。先前出现非零 4+3 GT 误差不是几何现象，而是实现中的自洽问题：
匈牙利步骤在新姿态下更新了映射，但后续 loss 仍使用更新前姿态。修复方式是对
新映射重新固定对应优化，并循环到“映射—姿态”稳定。修复后固定样本 GT RMS 为
`4.80e-14 px`，属于浮点舍入误差。

验收阈值 `RMS < 1e-4 px`、`max < 1e-3 px` 只是数值容差，不能解释为无噪声下
允许 GT 有真实建模误差。

## 8. 4+1、4+2、4+3 的实验结论

对称商引入前，固定稀疏 fixture 的阶段记录为：

| 输入 | 旧 raw 候选 | 精化后映射上限 | 全根后零误差候选 | GT/等价 GT |
|---|---:|---:|---:|:---:|
| 4+1 | 14,400 | 128 | 约 8 | 包含 |
| 4+2 | 21,600 | 128 | 约 8 | 包含 |
| 4+3 | 86,400 | 128 | 约 8 | 包含 |

六个随机姿态中，4+1/2/3 各两例，对应优先生成器对 GT 或规范对称等价 GT 的
召回是 6/6，等价 GT 的全点 RMS 均小于 `1.6e-13 px`。默认离散生成器的一个
4+1 完整链路最终八个候选均小于 `4.6e-12 px` RMS，且全根后端没有遗留失败路径。

额外 1–3 个点在无噪声下能否消除非对称伪解，取决于它们的类型、位置和可见性；
它们不能消除整个无标签模型固有的本体对称。因此当前交付物正确输出候选集合，
而不是强行挑一个最小 loss 解。

加入稳定子群商后，当前 4+1 fixture 的 raw SQPnP 从 14,400 减到 7,200；再把
theta 网格从 5×5 减为 3×3 后降至 2,592。六个随机稀疏样本仍召回 6/6，墙钟
时间约从 52 s 降到 31 s。八个等价映射只需一个代表进入全根后端，即全根确认
数量从 8 减到 1。求得代表后再用已知群作用解析展开，最终仍输出八个零误差候选，
不损失 GT。

## 9. 八候选与立方体 D4 对称

立方体的 24 个 proper rotations 中，保持无向活动轴集合 `{+z,-z}` 的元素为

\[
D_4=\{R_z(k\pi/2),\;R_z(k\pi/2)R_x(\pi)\mid k=0,1,2,3\},
\]

它是阶为 8、同构于正方形对称群的 proper cube rotation 子群。前四个 \(C_4\)
旋转不交换层；后四个水平 180° 复合把 +z 与 -z 互换。对任意 \(G\in D_4\)，
从静态坐标自动得到中心与角点身份置换 \(p_G\)，层角变换为

\[
(\theta_1',\theta_2')=
\begin{cases}
(\theta_1,\theta_2), & G=R_z(k\pi/2),\\
(\theta_2,\theta_1), & G=R_z(k\pi/2)R_x(\pi).
\end{cases}
\]

动态模型满足等变恒等式

\[
X_{p_G(i)}(\theta_1',\theta_2')=G X_i(\theta_1,\theta_2).
\]

相应地令

\[
R'=RG^T,\qquad t'=t,
\]

则

\[
R'X_{p_G(i)}(\theta_1',\theta_2')+t'
=RX_i(\theta_1,\theta_2)+t,
\]

所以八个变换在图像中严格不可区分。实现对固定一般位置样本的八个元素逐一验证：
最大模型等变误差 `4.441e-16`，最大投影 RMS `3.587e-13 px`，且得到八个不同的
观测映射。由此确认先前约八个零误差候选正是同一 D4 轨道。

`canonical_mapping_key` 对八个映射轨道取字典序最小值，因此完整映射只留一个
代表。生成初期已经把一个观测中心规范为 `M3`；`M3` 的 D4 稳定子群含两个元素，
可进一步把三角点对应数从 288 安全减为 144。输出时 `transform_solution` 通过
\(R'=RG^T\)、层角交换和身份置换解析恢复整条轨道。一般配置的轨道大小为 8；
具有额外稳定子的特殊配置会在最终去重时自然得到小于 8 的轨道。

## 10. 测试文件与复现命令

进入仓库并激活现有环境：

```bash
cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
conda activate cube_visualization
```

不依赖 Julia 的快速验证：

```bash
PYTHONDONTWRITEBYTECODE=1 python test/positionSolve/test_cube_pnp_polynomial.py
PYTHONDONTWRITEBYTECODE=1 python test/positionSolve/test_cube_pnp_identifiability.py
PYTHONDONTWRITEBYTECODE=1 python test/positionSolve/test_cube_pnp_completeness.py
PYTHONDONTWRITEBYTECODE=1 python test/positionSolve/test_cube_pnp_symmetry.py
CUBE_PNP_GENERATOR=discrete CUBE_PNP_GRID_SIZE=3 PYTHONDONTWRITEBYTECODE=1 \
  python test/positionSolve/test_cube_pnp_sparse_random.py
```

全根测试需要设置隔离 Julia 环境：

```bash
export CUBE_PNP_JULIA_BIN=/private/tmp/julia-1.12.7/bin/julia
export CUBE_PNP_JULIA_PROJECT=/private/tmp/cube_pnp_julia_project
export CUBE_PNP_JULIA_DEPOT=/private/tmp/cube_pnp_julia_depot

PYTHONDONTWRITEBYTECODE=1 python test/positionSolve/test_cube_pnp_all_roots.py
CUBE_PNP_RANDOM_CASES=5 PYTHONDONTWRITEBYTECODE=1 \
  python test/positionSolve/test_cube_pnp_all_roots_random.py
CUBE_PNP_EXTRA_COUNT=1 PYTHONDONTWRITEBYTECODE=1 \
  python test/positionSolve/test_cube_pnp_sparse_end_to_end.py
```

需要分别复现 4+2、4+3 时，把 `CUBE_PNP_EXTRA_COUNT` 改为 2、3。Julia 和 depot
位于 `/private/tmp`，系统重启或临时目录清理后可能消失；它们不是仓库内依赖锁定。

本轮重新运行的四个快速测试（含 D4 等变性测试）均通过。OpenCV 启动时报告
conda 环境中 FFmpeg
AVFoundation 类被两个 dylib 重复实现的警告，但未影响这些测试结果；这是环境告警，
不是 Cube-PnP 断言失败。

### 10.1 优化前 20 例基准

`benchmark_cube_pnp_unknown.py` 固定取 6 个手工边界姿态和 14 个随机一般姿态，
稀疏观测按 4+1、4+2、4+3 循环。基准只计量对应假设生成与固定映射精化，避免
把 Julia 进程启动和全根 oracle 混入微优化计时。每例生成与既有姿态模拟一致的
2×2 诊断图：GT 投影、求解投影、二者叠加与残差、数值 HUD，并额外输出 20 例
总览和机器可读 JSON。

2026-09-09 冻结基线结果：GT 的 D4 等价轨道召回 `20/20`，总耗时
`106.392 s`，均值 `5.320 s`，中位数 `4.938 s`，P95 `6.565 s`。不同可见点
类型导致每例 SQPnP 数量为 `2,592–25,920`，精化后保留 `102–128` 个映射。
`theta1=theta2=0` 时存在大于 D4 的完整立方体对称退化，因此验收检查候选集合中
是否包含 GT 的 D4 轨道，而不是要求全局最小 loss 候选恰好属于该轨道。

```bash
PYTHONDONTWRITEBYTECODE=1 python \
  test/positionSolve/benchmark_cube_pnp_unknown.py --cases 20
```

剖析显示单个 4+1 案例的 `12.65 s`（剖析器下）中有 `12.17 s` 位于 256 个映射
的固定对应精化；485 次 `least_squares` 因八参数数值差分产生约 15.5 万次残差
调用，而 2,592 次 SQPnP 本身只占约 `0.17 s`。第一轮优化保持候选数和目标函数
不变：OpenCV 投影雅可比提供 rvec/tvec 六列，并用链式法则解析计算两列层角导数。
解析雅可比与中心差分的最大绝对差为 `1.042e-7`、最大尺度化差为 `3.143e-8`。

同一 20 例在解析雅可比下为 `68.801 s`；把远高于验收要求的精化终止条件从
`1e-12/500 nfev` 调整到 `1e-9/150 nfev` 后为 `60.355 s`，均值 `3.018 s`、
中位数 `2.694 s`、P95 `4.735 s`，仍为 `20/20`。相对冻结基线总耗时减少
`43.3%`，即 `1.76x`。4+1 Julia 全根链路仍只确认一个 D4 代表、解析展开八解，
全部 RMS 小于 `4.5e-12 px` 并包含 GT。

第二轮保持同样的 3×3 theta 网格、`256/128` 候选预算和排序规则，只消除重复计算：
theta 网格对应的动态角点只生成一次；已知旋转矩阵时直接做无畸变针孔投影；同一次
验证复用旋转矩阵和动态角点；精化末轮的全点分配同时作为最终验证，不再重复执行。
最终 20 例总耗时 `51.253 s`，均值 `2.563 s`、中位数 `2.294 s`、P95
`3.723 s`，GT 轨道召回仍为 `20/20`。相对最初冻结基线加速 `2.08x`，相对上一
提交点再快约 `15.1%`。

没有达到 1 秒目标。剖析显示 4+3 案例需要 25,920 次最小 PnP，并精化最多 256 个
映射；在不剪候选的前提下，仅这两部分就超过 1 秒。另测两条通用路线后均撤回：
AP3P 单次更快但会返回多个实姿态，逐根验证抵消收益；四线程并行精化因 Python 与
SciPy 调度开销，6 例均值反而升至 `3.605 s`。因此没有引入点型阈值、姿态先验或
针对 20 个 fixture 的剪枝。最终保留的改动只利用确定的计算复用，不改变解空间。

## 11. 代码索引

| 文件 | 作用 |
|---|---|
| `cube_pnp_prototype.py` | 固定对应的数值根枚举、模型点、Kabsch、重投影雅可比 |
| `cube_pnp_polynomial.py` | 8×8 二次系统与稀疏系数导出 |
| `cube_pnp_homotopy.jl` | HomotopyContinuation.jl 全复根追踪 |
| `cube_pnp_all_roots.py` | Python 桥接、端点统计、实根/物理筛选 |
| `cube_pnp_symmetry.py` | D4 群、身份置换、映射规范化与解的解析变换 |
| `cube_pnp_unknown.py` | 未知对应生成、D4 商、精化、四点选择、全点验证与轨道展开 |
| `test_cube_pnp_polynomial.py` | 系数、GT 回代与多项式雅可比测试 |
| `test_cube_pnp_identifiability.py` | 点分布、秩和最小奇异值测试 |
| `test_cube_pnp_completeness.py` | 24 个固定对应数值枚举召回测试 |
| `test_cube_pnp_all_roots.py` | 固定 fixture 的全根与退化拒绝测试 |
| `test_cube_pnp_all_roots_random.py` | 五个一般位置的全根稳定性测试 |
| `test_cube_pnp_symmetry.py` | 八个 D4 元素的模型等变性、投影不变性和映射轨道测试 |
| `test_cube_pnp_unknown.py` | 旧 coarse 生成器的未知对应完整链路测试 |
| `test_cube_pnp_sparse_observations.py` | 旧 coarse 生成器的 4+1/2/3 消融 |
| `test_cube_pnp_sparse_random.py` | coarse/discrete 生成器随机稀疏召回测试 |
| `test_cube_pnp_sparse_end_to_end.py` | 默认离散生成器的 4+q 全根端到端测试 |
| `benchmark_cube_pnp_unknown.py` | 20 例优化基准、逐例四面板、总览和 JSON 输出 |
| `test_cube_pnp_unknown_jacobian.py` | 固定映射解析雅可比与中心差分的一致性测试 |

## 12. 临时项、限制与下一步

仓库内发现 `test/positionSolve/__pycache__/` 及 `.pyc`。它们是 Python 导入/编译
缓存，不是算法产物；本轮未删除，因为当前工作树包含大量用户改动且不能安全确认
所有缓存的归属。

仓库外 `/private/tmp` 还存在 Julia 1.12.7、隔离 depot/project、Julia 压缩包与
校验文件、`cube_pnp_system.txt`，以及早期 PyContinuum 试验目录。它们支持复现或
属于探索残留，本轮均未删除。

当前限制：

- 对应优先生成仍枚举粗 theta 网格并逐次调用 SQPnP，成本较高；
- 同伦后端是外部 Julia 临时环境，尚无仓库级安装脚本或锁定版本；
- 只验证无噪声，尚未覆盖像素噪声、漏检、误检和可见性边界；
- 匈牙利验证只利用几何距离，不能打破无标签立方体本体对称；
- 未接入颜色、时序、bbox、边缘或生产 Module C。

D4 群轨道级规范化已经完成。下一步可用参数同伦复用一个通用系统的起始解，批量
处理不同对应/观测参数；也可缓存相同模型四元组的模板系统，继续减少每个代表从头
追踪全部路径的成本。

像素噪声阶段的 20×3×6 实验、失败归因和图表见
`doc/cube_pnp_noise_robustness.md`。该实验表明 0–1 px 范围内 GT 轨道召回稳定，
2 px 开始出现少量失败，4–8 px 的主要瓶颈转为 theta 参数方差而非假设数量。
