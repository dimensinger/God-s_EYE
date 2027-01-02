# GodsEYE

**[下载 GodsEYE 270102 · 单文件 HTML](https://github.com/dimensinger/God-s_EYE/releases/download/270102/GodsEYE.html)** · [发行说明](https://github.com/dimensinger/God-s_EYE/releases/tag/270102)

[Download GodsEYE 270102](https://github.com/dimensinger/God-s_EYE/releases/download/270102/GodsEYE.html) and open it in Chrome or Edge. Use the language switch at the top of the page to select English or Chinese. Timing, recording and 3×3 video reconstruction run locally.

## 270102 更新

- 页首可切换中文和 English。首次打开跟随浏览器的语言偏好，之后保留选择。切换语言不会改写已有成绩。
- 连接摄像头时优先尝试原生竖屏、方形或 4∶3 画面，必要时回到横屏。在「请求规格」中手动选择可覆盖自动选择，选回「自动」可清除偏好。
- 普通三阶连接相机后，明确识别出打乱错误时会提示并阻止进入观察。观察中确认错误会退出观察并丢弃本次录像。可以在设置中关闭拦截。另可打开「跟踪打乱」查看逐步提示。

上帝之眼：在电脑浏览器里完成魔方计时、录像和三阶自动复盘。下载本分支的 [GodsEYE.html](GodsEYE.html)，保留 `.html` 后缀，用 Chrome 或 Edge 打开即可。页面内置 A、B、C 三套感知模型、ONNX 运行库和三阶 WebAssembly 解算器，离线可用。

[▶ 在 B 站观看 GodsEYE 使用演示](https://www.bilibili.com/video/BV15FUPzzEWe/) · 录像导入、机位设置、现场计时与 CFOP 分段复盘

## 第一次使用

1. 在分组下拉框中选择 **「日常练习」** ，确认是**普通三阶**。首次打开可能进入「盲拧练习」或「智能魔方」。盲拧和智能魔方的实机兼容性仍需更多验证。
2. 点击「导入录像」，选择一段完整的三阶复原视频，填入与初态一致的打乱公式，按选手的位置选择相机机位。起停时间可留空，不要一段视频里有多次复原，会有bug。估时成绩不计入训练平均。
3. 点击「本地解算」。打开成绩，在「选手视角」与「白顶绿前」之间切换。可以点选动作或 CFOP 分段来定位画面。画面不足以判断持方时，页面保留原复原公式。

现场计时可连接内置或 USB 摄像头。相机和蓝牙需要浏览器授权。推理优先使用 WebGPU，初始化失败时尝试 CPU 的 WASM 后端。设备与浏览器会影响帧率和支持的功能。

## 分享解算失败的样本

在成绩列表底部点「批量导出」，逐把勾选或点「选异常」，再点「导出 ZIP」和「生成 ZIP」。每把独立保存原片、打乱与初态、起停时间、可用的逐帧格心和解算日志。旧记录有原片时，可在本机重新生成三阶感知结果，包内明确标注来源。缺少录像的记录仍可导出已有数据。

诊断包只下载到本机，分享前请核对私人画面。恢复成绩仍使用「管理存储」里的 JSON 备份。[查看诊断包格式](development/docs/DIAGNOSTICS.md)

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


## License | 许可声明

Copyright © 2026 Tiancheng Yang. All rights reserved.

### English

This project is freely available for non-commercial purposes,
including personal use, education, and academic research.

- Users are permitted to use, copy, modify, and redistribute
  the source code for non-commercial purposes.
- Any redistribution must retain the original copyright notice
  and license terms.
- **Any commercial use, including the integration of this project
  or its modified versions into commercial products or services,
  requires prior written permission from the author.**

For commercial licensing or collaboration inquiries, please
contact the author at [your email].

### 中文

本项目允许出于非商业目的免费使用，包括个人使用、教育及学术研究。

- 允许出于非商业目的使用、复制、修改及重新分发本项目的源代码。
- 任何形式的重新分发均须保留原始版权声明及许可条款。
- **任何商业用途，包括将本项目或其修改版本集成至商业产品或服务中，
  均须事先获得原作者的书面授权。**

如有商业授权或合作需求，请联系作者： tcy@smail.nju.edu.cn。
