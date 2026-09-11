# 完整32根求解：warm p95 低于1 ms

2026-09-11。在当前 Windows / Intel Core i5-13500H 上，固定对应的完整求根入口已实测达到 **warm p95 < 1 ms**。实现为三变量固定消元模板、商环基相邻单项式恢复，以及 C99 复根精化内核。此前约4 ms的实现仍保留，作为明确标记的固定模板备用。

## 最终实测

以下数值使用同一份最终源码、模板库和通过构建脚本重编译的 DLL。每组先完成正确性检查，然后将所有案例的重复调用打乱顺序；p95由所有单次调用组成，不取案例最小值或案例中位数。

| 数据 | 真值召回 / 案例 | warm调用数 | p50 / ms | p95 / ms | p99 / ms |
|---|---:|---:|---:|---:|---:|
| 冻结集合 | 272/272 | 2720 | 0.519250 | **0.871005** | 1.214799 |
| 随机 seed 20260923 | 1088/1088 | 7616 | 0.530400 | **0.908600** | 1.382340 |
| 留出 seed 20261007 | 1088/1088 | 7616 | 0.524300 | **0.896075** | 1.297390 |
| 新压力集 seed 20261019 | 1088/1088 | 7616 | 0.526550 | **0.865425** | 1.229070 |

合计25,568次warm调用。全部输出32个不同复根，没有调用四变量固定备用，也没有动态回退。冻结集合零重试；三个随机集合分别有1、5、3次额外模板尝试（按每个案例第一次求解统计）。新压力集包含旧四变量模板精化失败的第1055例，新入口通过，未降低精度门槛。

当前机器：Windows 11（系统版本10.0.26200），Python 3.10.18、NumPy 1.26.4、SciPy 1.15.3。NumPy与SciPy的实际OpenBLAS线程数均查询为1。没有设置CPU亲和性或实时优先级。DLL由Zig 0.13.0编译，`-O3 -fno-fast-math -ffp-contract=off`。

**计时边界：** 从`solve_projective_template_full(system, bank=loaded_bank)`调用到返回。包含输入校验、方程系数路由、系数组装、固定消元、特征分解、全部根恢复、Python/C调用、Newton精化、残差与根间距检查、诊断对象构造。输入是已构建的七式系统；不包含像素到方程构造、模板文件加载、DLL首次加载、完整七式筛选、Kabsch/姿态恢复及视觉检测。

这是warm p95指标，不是单次硬实时上界。冻结集合本轮最大值14.7409 ms，三个随机集合最大值2.3847、2.5739、2.1758 ms，全部异常长样本仍保留在统计中。首次逐案例调用的p95分别为0.979165、1.021510、0.956505、0.942020 ms；启动和bank加载另有开销。此前同版源码复测的四组p95为0.823、0.883、0.891、0.883 ms；最终表保留重编译后的一整轮结果，没有挑选最快一轮。

## 降维的数学原因

角度消元后的深度多项式只有偶数总次数，所有解按`d ↔ -d`成对出现。旧方法只将Macaulay矩阵按奇偶分块；新方法进一步消去公共深度尺度。

选一个固定坐标chart，例如令

\[
d=s(u,v,w,1),\qquad \rho=s^2.
\]

一般布局的三个二次式变成`ρ h_j(u,v,w) + c_j = 0`。选固定的非零常数锚式`a`，得到

\[
\rho=-c_a/h_a,\qquad c_a h_j-c_j h_a=0\quad(j\ne a).
\]

原四次式写成`ρ² f₄ + ρ f₂ + f₀`，代入尺度并清分母：

\[
c_a^2 f_4-c_a h_a f_2+f_0 h_a^2=0.
\]

因此四变量的`(2,2,2,4)`系统变为三变量`(2,2,4)`，有16个比例坐标解，再用`s=±sqrt(-c_a/h_a)`恢复32个深度解。

| 分支 | 旧在线线性消元块 | 新固定模板 | 新特征矩阵 | 最终根数 |
|---|---|---|---|---:|
| 一般角度秩2 | 114×114 + 184×184 | 68×84，pivot块68×68 | 16×16 | 32 |
| 四种角度秩1布局 | 38×38 + 72×72 | 27×35，pivot块27×27 | 8×8 | 8比例根 × 2深度符号 × 2角度分支 = 32 |

新诊断中的`quotient_dimension`为比例坐标商环的16或8，不能与旧深度商环的32或16直接比较。完整根数没有减少。

特征向量给出商环基单项式的取值。对基中相邻单项式`m`与`u_i m`，使用多个等式`v[u_i m]=u_i v[m]`的复数最小二乘比值恢复`u_i`，避免只除以可能很小的常数项坐标，也减少原先三个矩阵乘法的开销。

## 固定模板、数值检查与回退

`cube_2x2_projective_templates.npz`为489,684字节。离线生成器用独立训练种子20260928，对8个结构支撑生成176个固定行/列/商环基变体，包括不同坐标chart、常数锚式和训练样本。常见路径只有4个主模板；该库保留较完整的固定备用集合，尚未做最少模板数裁剪。

在线路由只使用输入方程的角度系数、常数和结构支撑，读取此前冻结的204种几何系数路由。模板选择不读取fixture编号、标签、真值或oracle。所有Macaulay行、pivot列、自由列、乘法目标及商环基在离线冻结。线上使用普通LU数值求解；没有QR选行、RREF或Gauss–Jordan模板构造。

Newton保持最多12轮，停止相对步长`1e-12`、最终相对步长上限`1e-8`、原方形系统绝对残差`1e-7`、不同根归一化间距`1e-9`。C内核每次精化全部32根，并保留非有限数、奇异Jacobian及重复根拒绝。`native=False`提供相同完整性约束的纯Python精化路径；其最终冻结集合p95为1.505675 ms，说明当前低于1 ms同时依赖代数降维和编译精化。

单个坐标chart可能遗漏深度坐标为零的根。独立测试构造了精确零深度案例：坏chart可返回32条低残差记录，但其中有重复根；完整性检查会拒绝，随后固定备用chart能恢复全部根。四个坐标chart的联合覆盖也不保证其中任意一个chart能单独覆盖所有根，所以保留原四变量固定模板作为明确标记的`fixed4:`备用。可用`fixed_fallback=False`要求三变量失败时直接报错。两条路径均没有动态消元回退。

## 正确性证据

- 冻结272例的同省略式、完整32根与同伦oracle逐根一致；最大归一化集合误差`6.373718e-13`。
- 完整七式筛选后的集合也一致，最大误差`4.811801e-13`；同伦失败路径0。
- 271例的省略式保持不变，重放已冻结的同伦根，验证其SHA及对当前方程的回代。第185例选择了不同省略式，重新调用Julia同伦，保存原始结果。没有比较不同方形系统的32根。
- 三组独立随机集共3264例全部召回真值；最大真值误差`4.538684e-9`。每例都输出32个通过原方形系统验证且彼此不同的根；未对这3264例逐个重新跑同伦。
- 9项新回归全部通过，覆盖优化系数与慢多项式参考、272例全根、秩一双分支、96种点排列、冷启动禁动态操作、坏输入、零深度chart、缺DLL及固定备用行为。
- 原四变量固定模板6项测试和原action-matrix回归2例均通过；C内核另通过272例全根对照及非法输入拒绝测试。

冻结文件位于`test/positionSolve/reference/`：

| 文件 | SHA-256 |
|---|---|
| `projective_template_validation_20260911.json` | `94351c6cb55d5e195ef8a9db13a36fd420131373253f6e05f4ce95e02fa1443e` |
| `projective_template_oracle_roots_20260911.npz` | `94510b0ed19737f91c74fd72aad765cb0ed5b870ca9e4e1ecc0889b11c2edb80` |
| `projective_template_oracle_systems_20260911.npz` | `dc74829cc72b1d7f0469c008292a2afd93cddcf8bf4709addee238054990604c` |
| `cube_2x2_projective_templates.npz` | `ffd47ecad872f0025bc63b0ed9f1241fae02f14e8c32ef931a5433c846c15360` |

冻结JSON包含每次warm样本、随机调用顺序、全部逐例正确性结果、oracle溯源、源码/头文件/模板/二进制SHA，以及编译器和编译选项。最终DLL SHA为`6bfdc34834504df79499d44c064b8851e0c716c3790b8320ababa740abd3cfe5`。DLL名称或工具链变化可能导致二进制哈希不同，应重新运行验收。此前20260910冻结证据保持原样。

第185例新同伦的命令、原始stdout/stderr及其SHA另存于`projective_template_julia_retrack_20260911.json`，便于不携带被Git忽略的`output/`目录时仍保留原始证据。

## 运行与复现

从仓库根目录执行，依赖仍使用`test/positionSolve/requirements-fixed-template.txt`。原生内核需要本机C编译器；DLL是本机构建产物，不纳入源码版本管理。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'

.\.venv\Scripts\python.exe test/positionSolve/native/build_cube_polish.py `
  --cc D:/Projects/other/GodsEye/runtime/zig/ziglang/zig.exe `
  --cache-dir D:/Projects/other/GodsEye/runtime/zig_build_cache

.\.venv\Scripts\python.exe test/positionSolve/test_cube_2x2_projective_templates.py
.\.venv\Scripts\python.exe test/positionSolve/benchmark_cube_2x2_projective_templates.py `
  --repeats 10 --output test/positionSolve/output/projective_recheck
.\.venv\Scripts\python.exe test/positionSolve/benchmark_cube_2x2_projective_templates.py `
  --random 1088 --seed 20261019 --repeats 7 `
  --output test/positionSolve/output/projective_random_recheck
```

在Linux可传`--cc clang`或`--cc gcc`构建`.so`；构建脚本已经处理共享库与宿主架构，但Linux尚未实机验证。没有编译器时可在入口设置`native=False`或基准使用`--python`。

程序入口位于`test/positionSolve/cube_2x2_projective_template.py`：

```python
from cube_2x2_projective_template import ProjectiveTemplateBank, solve_projective_template_full

bank = ProjectiveTemplateBank()  # 初始化时加载一次
result, diagnostics = solve_projective_template_full(system, bank=bank)
assert result.roots.shape == (32, 6)
```

独立复算同伦可执行`benchmark_cube_2x2_projective_oracle.py --julia-bin <julia路径> --julia-depot <depot路径> --output <新目录>`，自动只重算与旧冻结库不同的省略式。传`--retrack-all`可全部重跑。已有`output/projective_v1_oracle`可用`--recheck-candidate`对完全相同方程及省略式的已保存同伦根重新验证候选。

后续工程工作是接入实际位姿链路，并单独测量方程构造、七式筛选及姿态恢复的端到端耗时；本报告已经完成的是固定对应全根求解器的warm p95指标。
