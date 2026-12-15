# GodsEYE

上帝之眼：在电脑浏览器里完成魔方计时、录像和三阶自动复盘。下载本分支的 [GodsEYE.html](GodsEYE.html)，保留 `.html` 后缀，用 Chrome 或 Edge 打开即可。页面内置 A、B、C 三套感知模型、ONNX 运行库和三阶 WebAssembly 解算器，离线可用。

[▶ 在 B 站观看 GodsEYE 使用演示](https://www.bilibili.com/video/BV15FUPzzEWe/) · 录像导入、机位设置、现场计时与 CFOP 分段复盘

## 第一次使用

1. 在分组下拉框中选择 **「日常练习」** ，确认是**普通三阶**。首次打开可能进入「盲拧练习」或「智能魔方」。目前「盲拧练习」和「智能魔方」两个模块都没有测试过，表现可能不稳定。
2. 点击「导入录像」，选择一段完整的三阶复原视频，填入与初态一致的打乱公式，按选手的位置选择相机机位。起停时间可留空，不要一段视频里有多次复原，会有bug。估时成绩不计入训练平均。
3. 点击「本地解算」。打开成绩，在「选手视角」与「白顶绿前」之间切换。可以点选动作或 CFOP 分段来定位画面。画面不足以判断持方时，页面保留原复原公式。

现场计时可连接内置或 USB 摄像头。相机和蓝牙需要浏览器授权。推理优先使用 WebGPU，初始化失败时尝试 CPU 的 WASM 后端。设备与浏览器会影响帧率和支持的功能。

## 本分支包含什么

- 三阶普通、盲拧和智能魔方训练入口。二、四、五阶支持普通计时、练习打乱、录像和手动复盘，尚未内置对应的自动识别模型。
- 根目录的 HTML 内嵌可提取的模型权重。仓库不单独存放权重文件，不含高手实例索引、实例视频库或个人训练数据。出于他人数据集使用需要授权的考虑，本版没有「高手实例」对照入口。
- 成绩与录像由本机浏览器保存。清理浏览器数据或迁移设备前，可在「管理存储」导出成绩备份。备份不含录像。

## 开发

源码、示例、测试和构建工具都在 [development/](development/)。使用 Node.js 22.12 或更高版本和 npm。
模型权重不在里面，但嵌入在html中，随便一个AI就能分离出来。

```sh
cd development
npm ci
npm run verify
```

以上命令会生成无模型的 `dist/GodsEYE-community.html` 并运行验证。要复现根目录的自动复盘版，按[构建说明](development/docs/BUILD.md)导入与 `assets.lock.json` 匹配的授权基准资源，省略可选案例清单，在干净工作区执行 `npm run build:full`。该导入命令校验的是基准发行文件，根目录的成品可直接运行。

[开发说明](development/README.md) · [适配器指南](development/docs/ADAPTERS.md) · [代码地图](development/docs/ARCHITECTURE.md) · [贡献指南](development/CONTRIBUTING.md) · [第三方声明](development/THIRD_PARTY_NOTICES.txt)
