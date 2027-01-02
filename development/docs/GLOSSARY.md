# 中英术语表

界面译文以此表为准。改译法时先改这里，再改 `src/locales/`。

出处缩写：
- **WCA**：[英文规则](https://www.worldcubeassociation.org/regulations/)与[中文译本](https://www.worldcubeassociation.org/regulations/translations/chinese/)，后面是条款号。
- **csT**：csTimer 源码的 [en-us.js](https://github.com/cs0x7f/cstimer/blob/master/src/lang/en-us.js) 与 [zh-cn.js](https://github.com/cs0x7f/cstimer/blob/master/src/lang/zh-cn.js)，后面是条目名。
- **JP**：J Perm 的 [Moves](https://jperm.net/3x3/moves)、[BLD](https://jperm.net/bld)、[CFOP](https://jperm.net/3x3/cfop)。
- **reco**：[reco.nz](https://reco.nz) 复盘库。**acubemy / Cubeast**：两家智能魔方软件的官网用词。
- **惯用**：圈内通行说法，这次没有查到可以直接引用的页面。speedsolving wiki 拒绝脚本访问（403），没能逐条核对，凡是只靠它的都归在这里。

## 计时与成绩

| 中文 | 英文 | 出处 | 为什么这么选 |
| --- | --- | --- | --- |
| 打乱 / 打乱公式 | scramble | WCA 4d、csT `SCRAMBLE_SCRAMBLE` | 名词动词同形，不说 scramble formula |
| 观察 | inspection | WCA A3、csT `PROPERTY_USEINS` | |
| 一把 / 第 3 把 | solve / Solve 3 | csT `STATS_SOLVE` | WCA 正式叫 attempt，练习软件都叫 solve |
| 训练记录 | Times | csT `STATS_TIME` | 旁边已经写着 19 solves，标题再叫 Solves 就重复了 |
| 成绩 | time；指整条记录时用 solve | csT `STATS_TIME` | 列名「成绩」是 Time，「导出成绩」导出的是整条记录，用 Export solves |
| 单次 | single | csT `STATS_STRING` | |
| Ao5 / Ao12（去头尾平均） | average，Ao5 / Ao12 | WCA 9f8、csT | WCA 与 csTimer 都严格区分 average（去头尾）和 mean（算术平均） |
| 平均（状态栏那一格） | Mean | csT `STATS_AVG`='mean' | 代码是全部有效成绩的算术平均，不能叫 Average |
| 去极值平均 / 算术平均 | Average / Mean | WCA 9f8 | 圈里 average 本来就去头尾，不用再说 trimmed。平均多少把写 Average of 5，不说 window |
| 滑动平均 | rolling average | 惯用 | |
| 最佳 | Best | csT `STATS_STRING` | |
| 分组 | session | csT `STATS_SESSION`='分组' | csTimer 中文版的「分组」就是 session，group 没人这么用 |
| 起表 / 停表 | start / stop the timer | WCA A4、A6 | |
| 抢起表 | false start | 代码 `prestart` | 起表前就转了，判 DNF（WCA A3c1）。「抢跑」的直译，一眼能懂 |
| 抢表 | early stop | 代码 `late_turns` | 玩家会说 I stopped the timer early。英文提示里另加一句 No penalty is added，因为 WCA 规则下这种情况会 +2 或 DNF |
| 估时 | estimated time / est. | 代码 `estimated` | 没标起停，拿首末动作或片长代替，不进平均 |
| 收尾（分段名） | Timer stop | 代码键名 `stop` | 最后一步到停表的间隔，作者自己的变量也叫 stop。不是 finish，更不是 AUF |
| 收尾（高手公式里） | AUF | 代码 `alg.post` | 公式做完后的 AUF。对应的「预转」是 pre-AUF |
| 停表核验 | stop check | 代码 `stopCheck` | 用停表前后几帧判断那一刻是不是复原的 |
| 手动核验通过 | Mark as solved，徽标 Solved ✓ | 同上 | 按钮说动作 |
| 按复原计 | Counted as solved，徽标 Partial recon | 代码 `assumed` | 当复原算，但手序没找全 |
| 未复原 | not solved；徽标 Unsolved | WCA 10 | |
| 打乱错误 | misscramble | 惯用 | 列表、按钮、句子统一。wrong scramble 会被理解成拿错打乱条 |

## 复盘

| 中文 | 英文 | 出处 | 为什么这么选 |
| --- | --- | --- | --- |
| 复盘 | 标签、按钮、标题用 recon；句子里用 reconstruction | csT `TOOLS_RECONS`、reco | 不用 review / replay |
| 本地解算 / 解算 | reconstruct（on this device） | 同上 | 在本机把手序还原出来。用 solve 会和「一把」撞 |
| 解算失败 | Recon failed | | |
| 手序 | moves；整段叫 move sequence | WCA 12 | |
| 步 / 步数 | move / Moves | WCA 12a5、reco Movecount | |
| 分段 | splits；整张表 CFOP splits，表头那一列 Step | acubemy「recognition and execution splits」 | 列里是 Cross、F2L 这些步骤名 |
| 末层 | last layer，窄处 LL | JP CFOP | |
| 槽位 / 末槽 | slot / last slot | 惯用 | |
| 底色 | cross color | 代码 `phases.bottom` | 这里的「底」就是十字那一面 |
| 十字带入 FR | FR solved with cross | 惯用（即 XCross） | |
| 初态已有 | Already solved after the scramble | | 打乱完就在那儿了 |
| 跳过 | skip | 惯用 | OLL skip、PLL skip |
| 整体转、换顶、转体 | rotation | WCA 12a4、JP | |
| 双层 | wide move | JP「Wide moves」 | WCA 叫 Outer Block Moves，没人口头这么说 |
| 中层 | slice move | JP「Slice moves」 | |
| 四分之一转 / 半转 | quarter turn / half turn | WCA 12 | |
| 白顶绿前 | white top, green front | WCA 4d1、JP「white center on top, and the green center on front」 | 句子里写 white on top, green in front，标签去掉介词 |
| 持方、起手、起手朝向 | orientation / starting orientation | WCA 4d「Scrambling orientation」 | 指魔方怎么摆，不是手怎么抓，不用 grip |
| 起手调整 | inspection rotation；盲拧 starting rotation | reco 惯写 `z2 // inspection` | setup 在圈里指 setup moves。盲拧没有观察，另用一词。英文复制文字同样写 //inspection，中文仍是 //setup |
| 选手视角 | Solver's view | reco「Solver」列 | |
| 机位 | camera position | 代码 `cameraSide` | 相机在选手的哪一边 |
| 展开图 | net | 惯用 | |
| 高手实例 | pro example；按钮 Compare with a pro | | 按钮说清按下去会怎样 |
| 原片 | original video，窄处 Video | | |
| 手录 | entered by hand，徽标 Manual | | |

## 盲拧

| 中文 | 英文 | 出处 | 为什么这么选 |
| --- | --- | --- | --- |
| 盲拧 | 3BLD | WCA 9b2、csT「BLD Helper」 | 模式名也用 3BLD，同一屏不混用 Blindfolded |
| 记忆 | memo | WCA B3 是 memorization，圈里说 memo | |
| 编码 / 编码方案 | lettering scheme / letters | 惯用 | code 会被当成程序 |
| 缓冲 | buffer | JP | |
| 棱 / 角 / 贴纸 / 块 | edge / corner / sticker / piece | JP | |
| 棱（角）三循环 | edge (corner) 3-cycle | 惯用 | |
| 翻棱 / 扭角 / 奇偶 | edge flip / corner twist / parity | JP「flipped edge」「twisted corner」 | |
| 组（12 组） | alg（12 algs） | 惯用 | 三循环、奇偶、翻扭各算一次。盲拧圈数的就是 algs |
| 归位 | solved；列名 Solved | JP | |
| 归位（GAN 按钮） | Reset to solved | csT `CONFIRM_GIIRST`「Reset bluetooth cube as solved?」 | 同一个词，另一个意思：把设备状态校准成复原 |
| 正向追踪 | partial recon；进行中 Following the moves | | tracing 在盲拧里专指记忆时追编码 |
| 彳亍 | ChiChu (Chinese scheme) | 代码 `chichu` | 英文玩家多半没听过，加半句 |

## 相机与识别

| 中文 | 英文 | 出处 | 为什么这么选 |
| --- | --- | --- | --- |
| 智能魔方 | smart cube | Cubeast / acubemy | csTimer 叫 Bluetooth cube，两个都通 |
| 格心 | detected stickers | 代码 `points` | 模型在画面里认出的每个色块的中心点。写 center 会被当成中心块 |
| 格 | sticker | WCA 3 | facelet 是写程序的人说的 |
| 局面 | cube state，常可省 | WCA 10「state」 | |
| 感知 | detection / vision | | 从画面认出颜色和位置的那一步 |
| 取景（方法） | cube tracking | | framing 是摄影构图 |
| 几何拟合 | cube fitting | | |
| 跟踪打乱 | Check as I scramble | | 边打乱边核对 |
| 诊断包 | diagnostic ZIP；入口 Export diagnostics | | 只写 Export 会被当成导出成绩 |

## 不翻

Cross、F2L、OLL、PLL、AUF、ZBLL、ZBLS、CFOP、TPS、HTM、DNF、FPS、Speffz、GAN。CubeStation 按 GAN 官网和应用商店的写法，中间没有空格。

## 只在英文显示时换写法

存下来的数据和中文界面不变。

| 数据与中文 | 英文显示 | 说明 |
| --- | --- | --- |
| XC / XXC / XXXC | XCross / XXCross / XXXCross | 英文圈单看 XC 认不出 |
| RF / RB / LB | FR / BR / BL | 英文固定 F、B 在前 |
| 3×3 | 3x3 | WCA、csTimer 都打字母 x，其余阶数同理。画面尺寸仍用 × |
| 起表至首步 | Memo | 盲拧里这段时间就叫 memo，误差在提示里说明 |
| 微调 A / cleanB / cleanC | Model A (default) / Model B / Model C | 内部代号玩家没法选 |
| GodsEYE | God’s Eye | 与左上角一致。文件名不变 |

## 三处同词不同义

「收尾」「归位」「组」各有两个意思，中文靠上下文能懂，英文必须拆成两个词，语言文件里也是分开的条目。
