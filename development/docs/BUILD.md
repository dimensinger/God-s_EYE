# 构建与发布

## 从源码得到离线页面

在解压后的 `GodsEYE` 目录操作。需要 Node.js 22.12 或更新版本和 npm。Python 3.9+ 只用于打源码包或编译 C++。运行 HTML 不需要安装这些工具。首次安装从 npm 获取锁定依赖，有完整缓存可使用 `npm ci --offline`。

```sh
npm ci
npm run verify
npm run test:browser
npm run test:examples
npm run test:pressure
```

打开 `dist/GodsEYE-community.html`。本地使用可双击，部署到静态站点时请用 HTTPS。允许页面访问摄像头取决于浏览器和系统权限。蓝牙、WebCodecs、WebGPU 等能力也受浏览器限制。文件名或站点变化可能影响浏览器本地存储，切换前先备份成绩。

- `verify` 执行社区构建、内联资源检查、适配器与置换单测、坐标转换和导出测试。没有三阶内核时会明确跳过 48 组内核搜索。`npm test` 只跑其中的逻辑测试。
- `test:browser` 构建并验证社区版。`test:examples` 通过临时副本构建样例，不会把样例注册到正常构建中。`test:pressure` 模拟编码阻塞，比较固定八帧缓冲样例与当前队列，检查过载与恢复。
- 浏览器测试使用 Puppeteer Core，需本机安装 Edge、Chromium 或 Chrome。找不到时设置 `CHROME` 为可执行文件路径。测试使用无头浏览器、临时配置、模拟设备和离线模式。截图和结果在 `assets/`。完成后应再用目标机器上的真实设备测试。
- `src/generated/` 由 `npm run catalog` 或构建自动生成。更改清单或新增模块后重新构建。`dist/` 的同名 JSON 是构建清单，包含 SHA-256 和实际打入的适配器，页面无需读取它。

## 还原本机三阶完整版

需要获得相应资产使用权限。源码 ZIP 没有三阶模型权重。已持有本次基准发行文件的开发者可导入锁定资产。

```sh
npm run assets -- "/path/to/GodsEye-Wired-Blind.html"
npm run build:full
node tools/verify.mjs GodsEYE
npm run test:full
```

导入脚本只解析原 HTML 的数据块，校验整个文件与每个资源的长度及 SHA-256，不执行旧脚本。版本不匹配时停止。`assets.lock.json` 给出锁定摘要。导入位置为 `assets/private/`，包含 `A.onnx`、`B.onnx`、`C.onnx`、`ort.js`、`runtime.mjs`、`runtime.wasm`、`engine.wasm` 和 `bank.dat`。构建命令不会联网寻找缺失资产。

如需原来的「高手实例」，在导入时添加第二个参数，指向同版旧源码的 `src/local/last-layer-data.js`。工具会验证并生成 `assets/private/cases.json`。已有该文件时，新构建会继续使用。将另行取得的 `GodsEye100` 目录放在最终 HTML 旁，文件名为 `001.mp4` 至 `100.mp4`。仅在查看案例时加载。自己的录像、计时与复盘无需此目录。

```sh
npm run assets -- "/path/to/GodsEye-Wired-Blind.html" "/path/to/old/src/local/last-layer-data.js"
npm run build:full
```

`dist/GodsEYE.html` 包含可提取的模型和运行时，只在有权限的范围内使用。`test:full` 额外核对本机资产和可选的同类索引。修改 C++ 时可用 Zig 0.14.1 编译，默认完整版仍使用锁定内核。明确指定 `--local-engine` 才打包本地编译结果。

```sh
ZIG=/path/to/zig python3 compile.py
GE_WASM=assets/compiled/engine.wasm node tools/test-core.mjs
npm run build:full -- --local-engine
node tools/verify.mjs GodsEYE
```

### 三阶视频回归

`npm run fixtures` 会构建完整版和测试页面，生成四段合成小视频并覆盖 `assets/test-0` 到 `assets/test-3` 的 MP4 和 JSON，请勿将同名真实录像放在这里。若已准备对应样例，可先运行 `npm run build:full` 和 `node tools/build-test-pages.mjs`，省去生成步骤。下方是类 Unix 终端示例。

```sh
npm run fixtures
node test/import.mjs
GE_CPU=1 node test/import.mjs
node test/live.mjs
node test/reconnect.mjs
node test/stress.mjs
```

其余界面回归可分别运行 `node test/ui.mjs`、`groups.mjs`、`delete-group.mjs`、`chichu.mjs`、`health-detail.mjs` 和 `standard.mjs`，路径均在 `test/` 下。部分原版专项脚本依赖额外的私有样本，不作为通用验收入口。

## 携带自有模型

无需导入原三阶资源。查看 [适配器指南](ADAPTERS.md) 和 `examples/`。没有附加二进制资源的模块可直接用 `npm run build`。有模型时，在计算或视频模块的 `adapter.json` 中声明 `files` 数组，每项格式为 `{"name":"vision.onnx","sha256":"填写实际的64位小写十六进制摘要"}`。将文件放入 `assets/plugins/decoders/<id>/` 或 `assets/plugins/compute/<id>/`。社区构建发现该类外部资产会终止。自己提供推理后端时执行 `npm run build:plugins`。使用内置 ONNX 接口的模块可单独准备运行库。

```sh
npm install --prefix assets/ort-package --ignore-scripts --no-save onnxruntime-web@1.23.2
npm run runtime -- assets/ort-package/node_modules/onnxruntime-web/dist
npm run test:runtime
npm run build:plugins -- --runtime
node tools/verify.mjs GodsEYE-plugins
```

`runtime` 校验并复制 `ort.webgpu.min.js`、`ort-wasm-simd-threaded.asyncify.mjs` 和同名 `.wasm` 到 `assets/runtime/`。也可传入已有的同版本分发目录。`test:runtime` 在样例中加入无参数的 Identity 模型，验证加载、WASM 会话和张量。此测试不评价真实识别精度。

## 发布前检查

1. 从候选源码构建目标版本。`node tools/verify.mjs` 默认检查社区版。可传入不带扩展名的构建名检查其他版本。检查模块列表、第三方声明和二进制分发授权。适配器会获得页面或 Worker 的权限，请审阅新增代码。
2. 运行 `npm run pack:source`。`dist/GodsEYE-source.zip` 只收集清单指定的源码、文档、依赖锁、样例和测试。跳过安装目录、全部用户资产、生成代码和发行页。打包器检查部分本机路径、文件类型与大小，不替代人工审阅源码。
3. 在空目录解压 ZIP，进入 `GodsEYE`，用 `shasum -a 256 -c SOURCE_SHA256.txt` 或 `sha256sum -c SOURCE_SHA256.txt` 校验，再执行 `npm ci` 与 `npm run verify`。每次源文件变化后重新打包以更新摘要。
4. 公开仓库从干净的源码包创建。项目许可与第三方使用范围由维护者核定。不要直接发布整个工作区。网页交付只需目标 HTML，源码包与本机完整版应分开发放。
