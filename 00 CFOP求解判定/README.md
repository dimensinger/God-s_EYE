# CFOP 魔方求解判定原型

这个目录用于开发独立的 CFOP 求解/判定核心，暂不直接改动主 `APP ui`。

## 第一版范围

- 输入完整复原公式，空格分隔标准魔方记号。
- 支持 `U D F B R L`、`2`、`'`、`x y z`、宽层 `Rw/r`、夹层 `M E S`。
- `x y z` 只更新用户视角，不改变内部 cubie 归位状态。
- 系统通过复原公式逆推打乱公式，再正向播放复原公式。
- 自动判定 CFOP 四阶段：C / F / O / P。
- 追踪 Cross 4 条棱和 F2L 4 个槽的完成时间。
- 第一版固定标准西方配色：白黄相对、绿蓝相对、红橙相对。

## 判定标准

- C / Cross：底色 4 条棱归位，且侧色与中心块对齐。
- F / F2L：Cross 已完成，四组 F2L 槽全部归位。
- O / OLL：F2L 已完成，顶层颜色全部朝上，不要求顶层排列正确。
- P / PLL：OLL 已完成，整 cube 复原。

阶段是里程碑触发制：一旦某阶段条件首次成立，就进入下一阶段，不做“破坏已完成阶段”的逐步弹窗提示。

## 运行

```powershell
python demo_cli.py "R U R' U'"
python demo_cli.py "R U R' U' y R U R'" --json
python demo_cli.py "R U R'" --base white
```

## 浏览器测试窗口

```powershell
& 'D:\魔方打乱识别\.venv\Scripts\python.exe' web_app.py
```

然后打开：

```text
http://127.0.0.1:5057
```

## 结构

```text
cfop_solver/
  notation.py      公式解析、x/y/z 视角映射、逆公式
  cube_state.py    离散 cubie 状态和贴纸朝向
  color_scheme.py  标准配色和分析坐标
  analyzer.py      CFOP 阶段与子目标判定
  labels.py        中文色块标签
demo_cli.py        命令行原型
web_app.py         浏览器测试窗口
tests/             单元测试
```
