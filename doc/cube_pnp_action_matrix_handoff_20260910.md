# Cube-PnP action-matrix 阶段交接说明

## 1. 唯一可信的代码边界

- 仓库：`rubiks-cube-perception`
- 分支：`color-aware-solver`
- 交接标记：`cube-pnp-action-handoff-20260910`
- 交接文档提交：`8b4b3ec`；干净导入兼容修复紧随其后并包含在交接标签中；
- 最近阶段提交：
  - `b895a7b`：68种角点布局支撑分类；
  - `32f88ba`：数值 Macaulay/action-matrix 全根原型；
  - `e9098d6`：272例商环基签名和性能审计。

原工作区还有大量与本任务无关的未提交改动，不能把整个工作区复制后整体提交。
交接包中的 Git bundle 只包含已提交历史，是另一台电脑继续本任务的推荐起点。

## 2. 当前问题与数学化结果

角点只能辨识

```text
R_bar = R Rz(-theta1)
phi = theta1 + theta2
```

固定四角对应后，以四个射线深度和 `(cos(phi),sin(phi))` 为六个未知数。六条点对
距离式加单位圆得到7×6系统；求解时选五条距离式和单位圆形成6×6方形系统，剩余
距离式作严格回代。

一般布局的五条距离式对角度变量线性。消去角度后得到四个深度变量上的
`3个二次式+1个四次式`，商环维数32。四个特殊2+2布局的角度系数秩为1，进一步
退化为`4个二次式`、16维深度商环，再由单位圆产生两个角度分支，最终仍输出32根。

特殊布局为：

```text
[0,3,4,7], [0,3,5,6], [1,2,4,7], [1,2,5,6]
```

固定省略同一条距离式不稳定。现有入口会按角度系数秩与奇异值排序子系统；若
精化残差失败，则尝试下一种省略式。272例中269例一次成功，3例第二次成功。

## 3. 已完成验收

- 68种无序跨层角点身份集合全部审计；
- 原始支撑18类，点排列归一后6类，D4轨道12类；
- 通用支撑并集 `BKK=32`；
- 数值 action-matrix：272/272包含GT；
- action-matrix与polyhedral-homotopy完整根集合：272/272逐根一致；
- 最大归一化集合误差：`2.35e-13`；
- 完整第七式保留2或4个实根；
- 同伦失败路径：0。

当前动态原型一般分支 `p50=155.8 ms, p95=180.8 ms`；秩一分支约
`p50=18.5 ms, p95=20.6 ms`。一般分支约86%的时间在每例重新进行动态QR和
Gauss-Jordan，正确性已经成立，性能尚未验收。

## 4. 代码导航

- `test/positionSolve/cube_2x2_polynomial.py`：一角度商系统和中心拆角；
- `test/positionSolve/cube_2x2_action_matrix.py`：当前全根原型；
- `test/positionSolve/test_cube_2x2_action_matrix.py`：一般/秩一冒烟回归；
- `test/positionSolve/benchmark_cube_2x2_action_matrix.py`：272例GT与诊断量；
- `test/positionSolve/benchmark_cube_2x2_action_oracle.py`：272例逐根oracle对照；
- `test/positionSolve/analyze_cube_2x2_supports.py`：68布局支撑审计；
- `test/positionSolve/cube_2x2_all_roots.py/.jl`：同伦参考后端；
- `test/positionSolve/cube_pnp_identity_fixtures.py`：固定协议与种子；
- `doc/cube_2x2_action_matrix_stage.md`：完整推导、实验和阶段决策；
- `test/positionSolve/reference/action_matrix_stage_20260910.json`：机器可读摘要。

## 5. 另一台电脑的恢复步骤

安装 Python 3.11 和 Julia 1.12。若从交接包恢复：

```bash
git clone rubiks-cube-perception.bundle rubiks-cube-perception
cd rubiks-cube-perception
git switch color-aware-solver
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
julia --project=test/positionSolve/julia -e 'using Pkg; Pkg.instantiate()'
```

`test/positionSolve/julia/Manifest.toml` 已锁定本轮验证的 Julia 1.12.7 与
HomotopyContinuation 2.22.3 依赖树；在不同操作系统上 `Pkg.instantiate()` 会自动
获取对应平台的二进制依赖。

先运行不依赖同伦的冒烟测试：

```bash
python test/positionSolve/test_cube_2x2_polynomial.py
python test/positionSolve/test_cube_2x2_action_matrix.py
python test/positionSolve/benchmark_cube_2x2_action_matrix.py --limit 20
```

再运行逐根oracle小批量测试：

```bash
python test/positionSolve/benchmark_cube_2x2_action_oracle.py \
  --limit 20 \
  --julia-bin "$(command -v julia)" \
  --julia-project test/positionSolve/julia \
  --julia-depot "$HOME/.julia"
```

OpenCV若报告`AVFFrameReceiver`重复动态库警告，在当前macOS环境中不影响这些测试。
新机器的BLAS实现会影响计时，因此先验收根集合，再比较速度。

## 6. 下一步唯一主任务

实现“小型固定消元模板族”，替换运行时动态QR/RREF。

具体顺序：

1. 从每个规范支撑类的代表系统记录固定 Macaulay 行、pivot列、free列和商环基；
2. 模板路由只能依赖角度系数秩、方程支撑和点/方程置换，不能依赖fixture编号；
3. 在线阶段只装配模板实际使用的系数块，并解固定线性系统；
4. 保留当前动态求解器作为开发期oracle和数值回退；
5. 在272例上重新做GT召回、完整根集合双向匹配、pivot与残差诊断；
6. 加入新的随机姿态压力集，防止对当前固定种子过拟合；
7. 先达到固定稠密模板 `p95<25 ms`，再稀疏化到 `<5 ms`，最终目标为固定对应
   warm `p95<1 ms`。

禁止为了速度只输出top-1或只追踪GT邻域；接口必须继续输出全部复根，完整第七式、
正深度、角度范围和几何重建属于后处理过滤。

## 7. 下一步完成判据

- 272/272与同伦oracle完整根集合一致；
- 新随机姿态集保持全部GT召回；
- 四个秩一布局继续输出32根并保留2/4根统计；
- 在线路径不调用动态QR、SVD选行或Gauss-Jordan；
- 报告模板数、每个模板覆盖布局、回退次数、p50/p95/max和最弱pivot；
- 未达到`p95<1 ms`时，明确剩余耗时构成，不做身份编号特化硬编码。
