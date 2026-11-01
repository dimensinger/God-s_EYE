# iPhone原生采集原型

本机已通过 Xcode 26.6 的 iPhoneOS arm64 无签名编译。最低 iOS 17；需要开发签名后才能安装到真机。模拟器无法验证相机内参。

## 安装与连接

1. 在 Xcode 打开 `GodsEyeCapture/GodsEyeCapture.xcodeproj`。
2. 在 Signing & Capabilities 中选择自己的 Team。需要时在 Xcode Settings → Accounts 添加 Apple 账户；若 bundle ID 冲突，改为个人唯一标识。
3. USB连接并信任iPhone，选择该手机为运行目标；按系统提示启用Developer Mode。点击Run安装。
4. Mac启动接收服务（在仓库根）：

```sh
/opt/anaconda3/envs/cube_visualization/bin/python VedioTimer/server.py --port 5174 --phone-host 0.0.0.0 --phone-port 5175
```

5. 浏览器访问 `http://localhost:5174`，选择“iPhone原生相机”，点击生成配对码。
6. 手机与Mac接入同一可信局域网，在App填入网页显示的Mac地址与配对码。若 `.local` 名称无法解析，使用Mac系统网络设置中的局域网IPv4，如 `http://192.168.1.10:5175`。
7. 允许App的相机和本地网络权限，点击连接。电脑网页自动显示收到的画面和实际 fx/fy/cx/cy。

USB在这一版用于安装/供电，视频通过局域网发送；没有实现USB隧道。手机保持前台，退到后台停止采集。再次开始需网页重新配对，以开启新采集会话。

## 保证图像和内参一致

- 使用物理后置广角镜头，固定1×、1920×1080 @ 60 FPS（2026-10-31 起默认；App 内"自检：60 FPS＋逐帧内参"按钮可在换设备后复测 720p/1080p 能力）；关闭视频防抖和输出镜像。
- 启动前检测 `isCameraIntrinsicMatrixDeliverySupported`，启用逐帧附件；无附件则不发送。
- 从同一个 CMSampleBuffer 同时读取像素与 `kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix`。
- 保持原始视频缓冲区方向，JPEG编码不旋转、不裁切、不缩放。Swift按列存储的矩阵转换为JSON行优先二维数组。
- HTTP同一请求包含JPEG与元数据：版本、采集会话、递增帧号、单调采集时间戳、图像尺寸、K、镜头、变焦、几何畸变处理状态。
- 网络最多一个请求在途，最高8帧/秒；拥塞时跳帧，无排队。此原型的网络通道不是全帧率视频传输。
- 本机录像：App 内"开始录像"按钮录制 HEVC 1920×1080 @ 60 FPS（AVAssetWriter 分路，独立于网络发送，停止时保留 0.5 秒尾部余量）。产出为 `recordings/<编号>/video.mov` ＋ `frames.jsonl`（逐帧 seq、PTS、本机单调时钟、内参）。2026-10-31 实测：10.3 秒 619 帧，零丢失，逐帧内参 100%。
- 联动控制（2026-10-31）：连接后 App 同时建立 WebSocket 控制通道（接收端口+1，默认 5176，配对码鉴权）。Mac 可下发 `prepare / start_record / mark / stop_record / query` 指令，每条需回执；录像停止并写盘后，App 自动把 video.mov、frames.jsonl、events.json 依次 POST 到 `/upload`，Mac 校验（大小、SHA256、MOV 头）后归档。上传失败时文件保留在手机上。
- 若设备支持系统几何畸变校正则启用并标记。逐帧K不等于完整畸变参数：没有额外传输畸变查找表，未开启系统校正时仍需评估剩余镜头畸变。

## 接收与识别

- 5174仅绑定127.0.0.1：网页、配对、预览、识别。
- 5175默认也仅本机；指定 `--phone-host 0.0.0.0` 才允许局域网手机上传。仅暴露 `POST /ingest`，必须携带当前配对码；不提供源码/页面/视频下载。
- 配对码每次生成即撤销旧码，清除旧会话。手机App不持久化配对码；接收端只在内存保留最新JPEG及对应K。
- 局域网原型用HTTP；App只接受私网IPv4或`.local`目标。不要开放到公网。网页没有向外部服务器上传视频。
- 3秒无新帧则断开。拒绝重放、乱序、会话混用、图像尺寸与K参考尺寸不符、非法K；不从FOV补齐。
- 原生识别接口直接把对应帧K传入既有A→B→C→D，不经过网页Canvas二次缩放。前端依据会话和帧序号去重。

## 验证

```sh
xcodebuild -project VedioTimer/ios/GodsEyeCapture/GodsEyeCapture.xcodeproj -scheme GodsEyeCapture -sdk iphoneos -configuration Debug -derivedDataPath /tmp/godseye-ios-build CODE_SIGNING_ALLOWED=NO build
/opt/anaconda3/envs/cube_visualization/bin/python -m unittest VedioTimer.backend.test_native_frames VedioTimer.backend.test_vision
/opt/anaconda3/envs/cube_visualization/bin/python VedioTimer/test_transport.py
node VedioTimer/test-evidence.mjs
```

HTTP测试使用独立回环端口和明确的合成图片，仅验证协议/实参传递，不能替代iPhone实测。真机验收应检查实际K、JPEG方向、设备中断、重新配对、六面扫描；未完成签名安装前不宣称真机链路已验证。
