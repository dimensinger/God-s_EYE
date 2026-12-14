# 适配器开发指南

贡献者只需维护自己的目录。先运行 `npm run test:examples`，测试会在临时副本加入五类模块，检查六阶、设备规格、彩条视频源和二阶测试解码器，结束后正常构建仍只带已安装模块。在自己的分支里，复制所需的单个示例到 `src/adapters/` 的同名类别下，修改后运行 `npm run build`。例如把 `examples/puzzles/666` 复制到 `src/adapters/puzzles/666`，即可在新建分组内选择六阶。

模块通过清单发现，`index.js` 默认导出实现。`api` 当前为 1，`id` 等于目录名，使用小写字母、数字、下划线或短横线，首字符为字母或数字，最多 48 个字符。`priority` 从高到低匹配，同分按 ID 排序。`auto`、`constructor` 和 `prototype` 为保留字。构建器拒绝重复名称、不兼容 API、无效资源摘要和重复的默认解码器。

```json
{
  "api": 1,
  "id": "666",
  "label": "6×6",
  "modes": ["standard"]
}
```

```js
import {createCube} from '../../../core/cube.js'

/** @type {import('../../contracts').Puzzle} */
const puzzle = createCube({order:6, length:80})
export default puzzle
```

接口全集在 [contracts.d.ts](../src/adapters/contracts.d.ts)。在运行 `npm run catalog` 或构建之前，`src/generated` 可以不存在。不要编辑生成文件。

## 一、项目与状态

目录为 `src/adapters/puzzles/<id>/`。实现五个函数。

| 方法 | 返回值和责任 |
| --- | --- |
| `generate()` | 返回 `{scramble,initial}`。宿主用 `parse` 再解析一次，检查一致性 |
| `parse(text)` | 规范化打乱，返回同样结构。非法记法、空打乱或仍复原时抛出可读错误 |
| `apply(state,move)` | 严格解析一个动作并返回下一稳定状态字符串。保持纯函数 |
| `isSolved(state)` | 检验完成状态。自动与手录复盘、备份恢复都依赖该判定 |
| `render(state,flat)` | 返回新的 DOM 或 SVG 元素。`false` 用于计时页，`true` 用于展开图和复盘 |

状态是项目私有的可序列化字符串。项目 ID 与状态格式一起持久化，禁止将旧 ID 重新用于不兼容的坐标系。动作以空格分隔。`standard` 表示普通训练。智能协议和盲拧的缓冲、编码、追踪与判定属于三阶实现，当前 API 只向三阶开放 `smart` 和 `blind`。

内置 `createCube` 用整数格心和法向量建立置换。坐标为右、上、前正方向，贴纸按 `URFDLB` 各面从上到下、从左到右排列，每面 `n²` 格。顺时针表示从该面外侧看顺时针 90°。按法向点积选中前 k 层，转动格心与法向，再反查目标格。每个规范动作只建立一次查表。偶数阶不假定存在固定中心，复原要求六个面各自单色、六色互异。

- 二阶练习打乱 11 步，使用 R、U、F。四阶 40 步，五阶 60 步。生成时避免相邻同轴，随机宽转最多半阶。
- 接受 `R`、`U2`、`F'`、`Rw`、`r`、`2Rw`、`3Rw` 等。小写按双层解释，允许的宽度最多 n−1。二阶拒绝宽转。无全体旋转和内层单独转动记法，新增记法时同步维护输入、复盘和恢复。
- 四阶示例打乱 `Rw U2 F'`，逆序 `F U2 Rw'`。如果把第一步改成 `B`，校验应失败。
- 可用 `node --test test/cube.test.mjs` 验证置换、逆序、颜色守恒与旧三阶方向。先运行 `npm run catalog`。

## 二、摄像头

目录为 `src/adapters/cameras/<id>/`。内置识别顺序为 DJI、内置、通用 USB、未知。默认选择优先保留用户明确选择，其次内置、已识别外接、其他候选。线缆版保留对可识别无线和虚拟摄像头的过滤，设备标签只作启发式匹配。

**系统能枚举的设备**可参考 `examples/cameras/lab-uvc`。实现 `matches({label,kind})` 和 `source`，按需追加 `formats` 与 `constraints(request)`。格式为宽 × 高 × FPS 的字符串，例如 `1280x720x120`。宿主保持 `audio:false`，选中具体设备时固定 `deviceId.exact`。只有规格被拒绝才尝试下一组参数。授权拒绝、硬件占用和用户关闭不触发自动重试。请求 120 FPS 不代表设备输出 120 FPS。

**自带 SDK 的本地设备**可声明静态 `ports:[{id,label}]`。入口不会在枚举时开机。用户点击连接后，`open` 收到 `request.device.port`，返回恰好一条视频轨、无音轨的 `MediaStream`，或 `{stream,close}`。异步阶段用 `active()` 检查是否过期。连接已过期、断开和页面卸载时，宿主停止视频轨并调用清理函数。`open` 返回前若失败，驱动负责释放内部句柄。仅包装系统相机时通过 `getStream()` 申请，并返回同一条流。独立 SDK 端口不调用该函数。可直接运行 `examples/cameras/test-pattern`，它以 Canvas 模拟设备，断开时清理定时器。

录制端统一持有时间戳和自己的画布。适配器不要把编码队列挂到原相机缓冲上。验证时记录请求规格、轨道设置、预览 FPS、实际文件帧数、编码队列和长间隔。请覆盖关闭连接窗口、重连、并发编码、拔线和下一把恢复。

## 三、电脑与推理设备

`platforms` 控制本机采集与调度，`compute` 负责推理。常规系统兼容问题通常只需改其中一个。

| 目录 | 职责 |
| --- | --- |
| `src/adapters/platforms/` | `matches(caps)` 匹配平台与能力，`tune(caps)` 可动态调整缓冲 MiB、缓冲时间、最大帧数、识别队列、预览间隔和编码顺序 |
| `src/adapters/compute/` | `create({navigator,onnx,bytes})` 返回推理后端，`open(modelBytes,key)` 返回会话，`run(inputs)` 返回命名张量，`release()` 清理资源 |

平台配置在通用默认值上覆盖，采用首个匹配。通用录像队列默认不超过 40 帧、约 0.65 秒、按原始 RGBA 约 160 MiB，至少保留两帧。这是应用队列预算，不包含浏览器内部缓冲。macOS 优先尝试软件编码。编码器按本次连接的实际分辨率探测，过载时可为下一把切换备用配置。`examples/platforms/compact` 只在浏览器明确报告内存不超过 4 GiB 时生效。

自动推理按优先级尝试，`auto:false` 只在手动选择时启用。WebGPU 实际预热失败会释放会话并尝试 WASM。手动选择 WASM 不探测其他设备。首次预热与已经开始解算后的故障分开处理，未实现视频中途无缝切换设备。GPU 批量默认实时 4 帧、离线 8 帧，CPU 均为 2 帧。自定义模块可以调用 `onnx('wasm')`，也可以返回自有会话。通用张量有 `type`、`dims`、`data` 三个字段。请勿异步持有复用中的输入缓存。

三阶模型的输入名是 `rgb`，float32，形状 `[N,3,192,192]`，RGB 顺序，按 `v/127.5−1` 归一化。输出名 `pred`，float32，形状 `[N,29,48,48]`。其他项目自行选择尺寸、语义与模型。没有 ONNX 依赖的后端不必加载运行库。

## 四、视频复盘模块

目录为 `src/adapters/decoders/<id>/`。在清单里加 `"puzzle":"444"` 指向已安装项目。同一项目目前只接受一个录像复盘插件，三阶使用自有实时与离线管线。示例 `marker-222` 只认带特定色条的测试视频，未安装在正常页面中。

```js
// 模型逻辑由贡献者实现
import {tracker} from './tracker.js'

export default {
  async decode({initial,visit,bytes,compute}) {
    const pool = await compute(async device => {
      const s = await device.open('main', () => bytes('vision.onnx'))
      await tracker.warm(s)
    })
    const session = await pool.open('main', () => bytes('vision.onnx'))
    const state = tracker.begin(initial)
    await visit(async frame => {
      const observation = await tracker.observe(session, frame)
      tracker.push(state, observation, frame.sec)
    })
    return {events:tracker.finish(state)}
  }
}
```

`visit(take,{stride:1})` 按递增的显示时间交付画面。`frame.sec` 是从原片首个画面开始的秒数，包含观察期。`frame.index` 为原始顺序编号。可用 `frame.draw(context,0,0,width,height)` 将画面画到 OffscreenCanvas。回调返回时宿主立即释放对应帧，后续需要的像素由插件自行复制。允许多次顺序遍历。每次不超过 72,000 个采样帧，单段上限 600 秒。录制中的高阶实时流式 API 尚未开放。

插件需返回 `{events:[{move,sec},…]}`。一把 1 至 4,096 步，时间必须有限、非负、单调不减且不越过录像末尾。主线程只保留动作和时间，重新从打乱初态执行所有动作。错误打乱、错误动作、未复原或越界时间均不会标为成功。自动与手录来源分开保存，手录不伪造时间。可复原只说明这条路径符合初态和末态，不能单独证明每一步都出现在视频里。

插件是受信任的构建时代码。Worker 用来隔离计算和释放资源，不是恶意代码的安全沙箱。提交前审阅模块导入、副作用和网络行为。详见 [构建指南](BUILD.md) 的自有资产示例。
