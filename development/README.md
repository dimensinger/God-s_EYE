# GodsEYE

一份在浏览器本机运行的魔方计时器。开发者按项目、相机、电脑、推理设备和视频复盘五类接口分工。用户拿到一份 HTML 就能使用，不需要本地服务。

## 先运行

需要 Node.js 22.12 以上和 npm。首次安装依赖需要 npm 仓库或本机缓存。运行生成的页面不需要联网。

```sh
npm ci
npm run build
npm test
```

双击 `dist/GodsEYE-community.html`，点击「＋ 新建」，选练习项目和训练模式。普通模式用空格依次进入观察、起表、停表。盲拧起表即开始计入记忆。手机窄屏可点按计时区。浏览器权限和硬件支持会影响摄像头、录像、蓝牙与推理。

试一下四阶复盘。新建四阶组，在「输入」填入 `Rw U2 F'`。完成一把计时后点开成绩，在「手动复盘」输入 `F U2 Rw'` 并点「校验并保存」。点动作可跳到对应状态。用错误手序试一次，原有结果会保留。

## 批量导出诊断包

在成绩列表底部点「批量导出」，勾选一把或多把，再点「导出 ZIP」和「生成 ZIP」。全选包括当前分组、当前筛选下尚未展开的早期记录。「选异常」可一次选中解算失败、部分手序、跳过、打乱错误、DNF、抢表和存在录像问题的成绩。切换分组或筛选会清空勾选。按 Esc 可取消。

压缩包按成绩分目录。每把含原片、打乱、初态、时间、可用的感知结果及解算日志。缺失内容和重新生成的数据均有标记。文件在本机生成，包含私人画面，分享前请核对。详见 [诊断包格式](docs/DIAGNOSTICS.md)。

## 各版本的范围

| 产物 | 构建命令 | 能力 |
| --- | --- | --- |
| `dist/GodsEYE-community.html` | `npm run build` | 无权重。分组、计时、成绩、录像、三阶盲拧设置与示例、原有智能魔方入口，二、四、五阶手录复盘 |
| `dist/GodsEYE.html` | `npm run build:full` | 使用本机已授权资产，增加三阶实时格心、打乱跟踪、停表核验、自动复盘和重算 |
| `dist/GodsEYE-plugins.html` | `npm run build:plugins` | 嵌入开发者自己的模块资源。若需独立 ONNX 运行库，加 `-- --runtime` |
| `dist/GodsEYE-examples.html` | `npm run build:examples` | 临时加入六阶、相机、电脑和合成色条复盘示例，独立于正常发行版 |

每次构建额外生成同名 JSON，供维护者核对模块、体积和 SHA-256。交付只需 HTML。原版「高手实例」按需读取同级 `GodsEye100/001.mp4` 至 `100.mp4`，对应的授权清单和影片均为本机可选项，不影响自身录像的复盘。

二阶、四阶、五阶采用练习打乱，不作比赛随机状态承诺。只开放普通模式。三阶的 54 格视觉内核只接收三阶。新项目默认可用手动复盘，自动识别需额外安装对应的视频解码器。色条测试源只识别测试图案。

**请只从干净的候选源码目录准备公开仓库。** 本地完整版的模型可以从 HTML 提取。`assets/`、`dist/`、`node_modules/`、`toolchain/`、`src/generated/` 不提交。项目许可见仓库根目录 README，第三方声明保留在 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。

## 从哪儿开始改

| 贡献目标 | 开始位置 | 最小验证 |
| --- | --- | --- |
| 新增阶数或记法 | `src/adapters/puzzles/` 和 `src/core/cube.js` | `test/cube.test.mjs`、`examples/puzzles/666` |
| 让新相机接入 | `src/adapters/cameras/`，采集和录制在 `src/capture/` | `test/devices.test.mjs`，用 `test-pattern` 测断开释放 |
| 兼容某台电脑 | `src/adapters/platforms/` | 编码优先顺序、队列上限、预览频率 |
| 新推理后端 | `src/adapters/compute/` | 三阶输入输出契约、预热失败回退、`test:runtime` |
| 用自有模型从录像得到动作 | `src/adapters/decoders/` | `examples/decoders/marker-222` 和 `test:examples` |

每个模块放在一个目录中，包含 `adapter.json` 和 `index.js`。构建器扫描目录、生成静态导入并把依赖和 Worker 打进页面。修改模块后重新构建即可。只安装已审阅源码，模块与项目代码拥有相同的页面权限。

- [接入指南和可执行示例](docs/ADAPTERS.md)
- [API 类型声明](src/adapters/contracts.d.ts)
- [运行流程、数据隔离和能力边界](docs/ARCHITECTURE.md)
- [资产导入、构建、测试与发布](docs/BUILD.md)
- [贡献和故障报告](CONTRIBUTING.md)

## 浏览器验证

```sh
npm run verify
npm run test:browser
npm run test:examples
npm run test:pressure
npm run test:language
```

准备好完整版资源后，运行 `npm run test:portrait` 检查竖屏录像、识别和画幅回退，运行 `npm run test:misscramble` 检查打乱错误拦截、纠正、遮挡放行和取消录像。

脚本会查找本机 Edge、Chrome 或 Chromium，也可设环境变量 `CHROME` 指向其可执行文件。测试使用临时浏览器配置、模拟输入和离线模式。第一次运行浏览器测试可能需要操作系统同意启动浏览器。

## 成绩安全

这里使用独立数据库 `GodsEYE.modular.v1`。不会接管旧版的分组、设置或录像。若要迁移成绩，在旧版「管理存储」导出 JSON，再从此版本恢复。备份不含录像。用同一个浏览器和同一站点打开多份模块版可能共享成绩。首次试新版本建议先导出备份。
