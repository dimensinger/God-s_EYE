import SwiftUI
import AVFoundation
import CoreImage
import simd

@main
struct CaptureApp: App {
    @StateObject private var camera = CaptureModel()
    @Environment(\.scenePhase) private var scenePhase
    var body: some Scene {
        WindowGroup {
            ContentView(camera: camera)
                .onAppear { camera.autoSelfCheckIfRequested() }
                .onChange(of: scenePhase) { phase in
                    if phase != .active { camera.stop() }
                }
        }
    }
}

struct ContentView: View {
    @ObservedObject var camera: CaptureModel
    @State private var address = ProcessInfo.processInfo.arguments.first(where: { $0.hasPrefix("address=") }).map { String($0.dropFirst("address=".count)) } ?? ""
    @State private var token = ProcessInfo.processInfo.arguments.first(where: { $0.hasPrefix("token=") }).map { String($0.dropFirst("token=".count)) } ?? ""
    @State private var scanning = false
    @State private var scanError = ""
    var body: some View {
        TabView {
            // 主界面：纯取景画面＋录制状态浮层，横屏可用，无任何操作按钮。
            ZStack(alignment: .topLeading) {
                Color.black.ignoresSafeArea()
                Preview(session: camera.session).ignoresSafeArea()
                VStack(alignment: .leading, spacing: 6) {
                    if camera.recording {
                        HStack(spacing: 6) {
                            Circle().fill(Color.red).frame(width: 10, height: 10)
                            Text("REC").font(.callout.bold()).foregroundStyle(.red)
                        }
                    }
                    Text(camera.status)
                        .font(.callout)
                        .foregroundStyle(.white)
                        .shadow(color: .black, radius: 2)
                }
                .padding(12)
                .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 10))
                .padding(.leading, 14)
                .padding(.top, 14)
            }
            .tabItem { Label("画面", systemImage: "video.fill") }
            // 配对页：唯一的操作入口。
            Form {
                Section("配对") {
                    TextField("Mac 地址，例如 http://192.168.1.10:5175", text: $address)
                        .textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
                        .disabled(camera.running)
                    SecureField("网页生成的配对码", text: $token)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                        .disabled(camera.running)
                    Button(camera.running ? "断开连接" : "连接 Mac") {
                        if camera.running { camera.stop() }
                        else { camera.start(address: address, token: token) }
                    }.disabled(camera.checking)
                    Button("扫码配对（推荐）") { scanning = true }
                        .disabled(camera.running || camera.checking)
                    if !scanError.isEmpty {
                        Text(scanError).font(.footnote).foregroundStyle(.red)
                    }
                }
                Section("诊断") {
                    Button(camera.checking ? "自检运行中…" : "自检：60 FPS＋逐帧内参") {
                        camera.runSelfCheck()
                    }.disabled(camera.running || camera.checking)
                }
                Section {
                    Text("固定后置广角 1×、1080p60。本机只负责采集与录像；开始/停止由 Mac 练习台网页控制。请保持本应用在前台。")
                        .font(.footnote).foregroundStyle(.secondary)
                }
            }
            .tabItem { Label("配对", systemImage: "link") }
            .sheet(isPresented: $scanning) {
                QRScanner { value in
                    scanning = false
                    if let (addr, tok) = parsePairingQR(value) {
                        scanError = ""
                        address = addr; token = tok
                        camera.start(address: addr, token: tok)
                    } else {
                        scanError = "二维码无法识别，请扫描练习台网页上的配对二维码。"
                    }
                }
            }
        }
        .onAppear {
            if ProcessInfo.processInfo.arguments.contains("autoconnect"), !address.isEmpty, !token.isEmpty {
                camera.start(address: address, token: token)
            }
        }
    }
}

struct Preview: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.layerView.session = session
        view.layerView.videoGravity = .resizeAspect
        return view
    }
    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
class PreviewView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var layerView: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}

// 解析练习台网页二维码：godseye://pair?address=<url编码>&token=<url编码>
func parsePairingQR(_ value: String) -> (String, String)? {
    guard let comps = URLComponents(string: value),
          comps.scheme == "godseye", comps.host == "pair",
          let address = comps.queryItems?.first(where: { $0.name == "address" })?.value,
          let token = comps.queryItems?.first(where: { $0.name == "token" })?.value,
          !address.isEmpty, !token.isEmpty else { return nil }
    return (address, token)
}

// 独立采集会话的扫码器；仅在未连接时使用，不干扰主采集会话。
struct QRScanner: UIViewControllerRepresentable {
    let onFound: (String) -> Void
    func makeUIViewController(context: Context) -> ScannerController { ScannerController(onFound: onFound) }
    func updateUIViewController(_ controller: ScannerController, context: Context) {}
}
final class ScannerController: UIViewController, AVCaptureMetadataOutputObjectsDelegate {
    private let scanSession = AVCaptureSession()
    private let onFound: (String) -> Void
    private var previewLayer: AVCaptureVideoPreviewLayer?
    private var delivered = false
    init(onFound: @escaping (String) -> Void) { self.onFound = onFound; super.init(nibName: nil, bundle: nil) }
    required init?(coder: NSCoder) { fatalError("不支持") }
    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device), scanSession.canAddInput(input) else { return }
        scanSession.addInput(input)
        let output = AVCaptureMetadataOutput()
        guard scanSession.canAddOutput(output) else { return }
        scanSession.addOutput(output)
        output.setMetadataObjectsDelegate(self, queue: .main)
        output.metadataObjectTypes = [.qr]
        let layer = AVCaptureVideoPreviewLayer(session: scanSession)
        layer.videoGravity = .resizeAspectFill
        view.layer.addSublayer(layer)
        previewLayer = layer
        DispatchQueue.global(qos: .userInitiated).async { self.scanSession.startRunning() }
    }
    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        previewLayer?.frame = view.bounds
    }
    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        if scanSession.isRunning { scanSession.stopRunning() }
    }
    func metadataOutput(_ output: AVCaptureMetadataOutput, didOutput metadataObjects: [AVMetadataObject], from connection: AVCaptureConnection) {
        guard !delivered, let object = metadataObjects.first as? AVMetadataMachineReadableCodeObject,
              let value = object.stringValue, !value.isEmpty else { return }
        delivered = true
        scanSession.stopRunning()
        onFound(value)
    }
}

final class CaptureModel: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var running = false
    @Published var status = "在电脑网页切换至原生相机，生成配对码。手机与Mac需在同一局域网。"
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "godseye.capture")
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private var startIntent = UUID()
    private var configured = false
    private var device: AVCaptureDevice?
    private var destination: URL?
    private var pairing = ""
    private var sessionID = UUID().uuidString
    private var sequence = 0
    private var sending = false
    private var enabled = false
    private var lastSent = -Double.infinity
    private var task: URLSessionDataTask?
    private lazy var network: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 5
        config.timeoutIntervalForResource = 8
        config.waitsForConnectivity = false
        config.connectionProxyDictionary = [:]
        return URLSession(configuration: config)
    }()
    // 录像回传用独立会话：大文件允许更长超时。
    private lazy var uploader: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 600
        config.waitsForConnectivity = true
        config.connectionProxyDictionary = [:]
        return URLSession(configuration: config)
    }()
    // MARK: 控制通道（WebSocket，Phase 2）
    private var wsTask: URLSessionWebSocketTask?
    private lazy var wsSession: URLSession = URLSession(configuration: .default)
    private var pendingRecordID: String?
    private var recordEvents: [[String: Any]] = []
    private var onFirstRecordedFrame: (() -> Void)?
    private func publish(_ text: String, running: Bool? = nil) {
        DispatchQueue.main.async {
            self.status = text
            if let value = running { self.running = value; UIApplication.shared.isIdleTimerDisabled = value }
        }
    }
    // 原型仅允许本地网络，防止误填外部地址把视频传出。
    private func localURL(_ address: String) -> URL? {
        guard var parts = URLComponents(string: address.trimmingCharacters(in: .whitespacesAndNewlines)),
              parts.scheme == "http", let host = parts.host,
              parts.user == nil, parts.password == nil, parts.query == nil, parts.fragment == nil else { return nil }
        let numbers = host.split(separator: ".").compactMap { Int($0) }
        let privateIP = numbers.count == 4 && numbers.allSatisfy({ (0...255).contains($0) }) &&
            (numbers[0] == 10 || (numbers[0] == 192 && numbers[1] == 168) || (numbers[0] == 172 && (16...31).contains(numbers[1])))
        guard privateIP || host.hasSuffix(".local") else { return nil }
        parts.path = "/ingest"
        return parts.url
    }
    func start(address: String, token: String) {
        guard let url = localURL(address), token.count >= 20 else {
            publish("请填写Mac的局域网HTTP地址和网页生成的完整配对码。")
            return
        }
        publish("正在准备相机…", running: true)
        let intent = UUID()
        queue.async { self.startIntent = intent }
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else { self.publish("未获得相机权限，请到系统设置中允许。", running: false); return }
            self.queue.async {
                guard self.startIntent == intent else { return }
                do {
                    self.destination = url; self.pairing = token.trimmingCharacters(in: .whitespacesAndNewlines)
                    try self.configure()
                    self.sessionID = UUID().uuidString; self.sequence = 0; self.lastSent = -.infinity
                    self.sending = false; self.enabled = true
                    self.session.startRunning()
                    self.connectControl(from: url, token: self.pairing)
                    self.publish("相机已启动，等待逐帧内参…", running: true)
                } catch { self.publish(error.localizedDescription, running: false) }
            }
        }
    }
    func stop() {
        queue.async {
            self.startIntent = UUID()
            self.enabled = false; self.sessionID = UUID().uuidString
            self.task?.cancel(); self.task = nil; self.sending = false
            self.wsTask?.cancel(with: .normalClosure, reason: nil); self.wsTask = nil
            if self.recording || self.stoppingRecord { self.finalizeRecording() }
            if self.session.isRunning { self.session.stopRunning() }
            self.publish("已停止。重新连接前，请在电脑网页生成新的配对码。", running: false)
        }
    }
    // MARK: 控制通道实现（指令＋回执＋事件）
    private func connectControl(from url: URL, token: String) {
        guard var comps = URLComponents(url: url, resolvingAgainstBaseURL: false), comps.port != nil else { return }
        comps.scheme = "ws"; comps.port = comps.port! + 1; comps.path = "/ws"
        comps.queryItems = [URLQueryItem(name: "token", value: token)]
        guard let wsURL = comps.url else { return }
        wsTask?.cancel(with: .normalClosure, reason: nil)
        let task = wsSession.webSocketTask(with: wsURL)
        wsTask = task
        task.resume()
        receiveControl()
    }
    private func receiveControl() {
        wsTask?.receive { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let message):
                if case .string(let text) = message, let data = text.data(using: .utf8),
                   let command = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    self.queue.async { self.handleCommand(command) }
                }
                self.receiveControl()
            case .failure(let error):
                self.publish("控制通道断开：\(error.localizedDescription)")
            }
        }
    }
    private func sendWS(_ message: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: message),
              let text = String(data: data, encoding: .utf8) else { return }
        wsTask?.send(.string(text)) { _ in }
    }
    private func ack(_ seq: Int, _ fields: [String: Any]) {
        var message = fields; message["ack"] = seq
        sendWS(message)
    }
    private func handleCommand(_ command: [String: Any]) {
        guard let seq = command["seq"] as? Int, let name = command["cmd"] as? String else { return }
        switch name {
        case "prepare":
            pendingRecordID = command["record_id"] as? String
            ack(seq, ["ok": true, "note": "相机就绪"])
        case "start_record":
            guard !recording, !stoppingRecord else { ack(seq, ["ok": false, "error": "已在录像"]); return }
            let id = (command["record_id"] as? String) ?? pendingRecordID
            startRecordingFlow(recordID: id) { [weak self] in
                guard let self else { return }
                self.ack(seq, ["ok": true, "record_id": self.recordID,
                               "first_pts": self.recordFirstPTS,
                               "host_time": ProcessInfo.processInfo.systemUptime])
                self.sendWS(["event": "record_started", "record_id": self.recordID,
                             "first_pts": self.recordFirstPTS,
                             "host_time": ProcessInfo.processInfo.systemUptime])
            }
        case "mark":
            let label = command["label"] as? String ?? "mark"
            recordEvents.append(["label": label, "host_time": ProcessInfo.processInfo.systemUptime,
                                 "last_pts": recordLastPTS])
            ack(seq, ["ok": true, "label": label, "last_pts": recordLastPTS])
        case "stop_record":
            guard recording else { ack(seq, ["ok": false, "error": "未在录像"]); return }
            ack(seq, ["ok": true, "stopping": true])
            requestStopRecording()
        case "query":
            ack(seq, ["ok": true, "recording": recording, "record_id": recordID])
        default:
            ack(seq, ["ok": false, "error": "未知指令"])
        }
    }
    // MARK: 录像回传（Phase 6 雏形：video → frames → events 顺序上传）
    private func uploadCurrentRecord() {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
              destination != nil, !pairing.isEmpty else { return }
        let dir = docs.appendingPathComponent("recordings/\(recordID)")
        publish("正在回传 \(recordID)…")
        uploadNext(dir: dir, files: [("video", "video.mov"), ("frames", "frames.jsonl"), ("events", "events.json")], index: 0)
    }
    private func uploadNext(dir: URL, files: [(kind: String, name: String)], index: Int) {
        guard index < files.count else {
            sendWS(["event": "archived", "record_id": recordID])
            publish("已回传 \(recordID)（video/frames/events）")
            return
        }
        let file = dir.appendingPathComponent(files[index].name)
        guard FileManager.default.fileExists(atPath: file.path), let base = destination,
              var comps = URLComponents(url: base, resolvingAgainstBaseURL: false) else {
            uploadNext(dir: dir, files: files, index: index + 1); return
        }
        comps.path = "/upload"
        comps.queryItems = [URLQueryItem(name: "kind", value: files[index].kind),
                            URLQueryItem(name: "record_id", value: recordID)]
        guard let url = comps.url else { uploadNext(dir: dir, files: files, index: index + 1); return }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("Bearer \(pairing)", forHTTPHeaderField: "Authorization")
        let task = uploader.uploadTask(with: request, fromFile: file) { data, response, error in
            self.queue.async {
                let code = (response as? HTTPURLResponse)?.statusCode
                if code == 200 {
                    self.uploadNext(dir: dir, files: files, index: index + 1)
                } else {
                    self.publish("回传失败：\(files[index].name)（状态码 \(code ?? 0) \(error?.localizedDescription ?? "")），文件保留在手机上")
                }
            }
        }
        task.resume()
    }
    private func fail(_ message: String) -> NSError { NSError(domain: "GodsEyeCapture", code: 1, userInfo: [NSLocalizedDescriptionKey: message]) }
    private func configure() throws {
        if configured { return }
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        // 清除上次失败配置，便于原地重试。
        for input in session.inputs { session.removeInput(input) }
        for output in session.outputs { session.removeOutput(output) }
        guard session.canSetSessionPreset(.inputPriority) else { throw fail("设备不支持 inputPriority 模式。") }
        session.sessionPreset = .inputPriority
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else { throw fail("未找到后置广角相机。") }
        let input = try AVCaptureDeviceInput(device: camera)
        guard session.canAddInput(input) else { throw fail("无法接入相机。") }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { throw fail("无法创建视频输出。") }
        session.addOutput(output)
        try camera.lockForConfiguration()
        // 默认 1920×1080 @ 60 FPS：2026-10-31 实机自检通过（60.0 FPS、逐帧内参 100%）。
        guard let format = camera.formats.first(where: { candidate in
            let d = CMVideoFormatDescriptionGetDimensions(candidate.formatDescription)
            return d.width == 1920 && d.height == 1080 &&
                candidate.videoSupportedFrameRateRanges.contains(where: { $0.maxFrameRate >= 59.9 })
        }) else { camera.unlockForConfiguration(); throw fail("未找到 1080p60 采集格式；请先运行自检确认设备能力。") }
        let frameDuration = CMTime(value: 1, timescale: 60)
        camera.activeFormat = format
        camera.activeVideoMinFrameDuration = frameDuration
        camera.activeVideoMaxFrameDuration = frameDuration
        camera.videoZoomFactor = 1
        if camera.isGeometricDistortionCorrectionSupported { camera.isGeometricDistortionCorrectionEnabled = true }
        camera.unlockForConfiguration()
        guard let connection = output.connection(with: .video) else { throw fail("视频连接不可用。") }
        connection.preferredVideoStabilizationMode = .off
        if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }
        if connection.isVideoMirroringSupported {
            connection.automaticallyAdjustsVideoMirroring = false
            connection.isVideoMirrored = false
        }
        guard connection.isCameraIntrinsicMatrixDeliverySupported else {
            throw fail("此采集配置不提供逐帧内参；已停止，不会使用估算值。")
        }
        connection.isCameraIntrinsicMatrixDeliveryEnabled = true
        device = camera; configured = true
    }
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if checking {
            let pts = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
            guard pts.isFinite else { return }
            if checkFirstPTS < 0 { checkFirstPTS = pts }
            if checkPreviousPTS >= 0 {
                let gap = pts - checkPreviousPTS
                if gap > checkMaxGap { checkMaxGap = gap }
            }
            checkPreviousPTS = pts; checkLastPTS = pts; checkFrameCount += 1
            if let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) {
                checkWidth = CVPixelBufferGetWidth(buffer); checkHeight = CVPixelBufferGetHeight(buffer)
            }
            if CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) != nil {
                checkIntrinsicsCount += 1
            }
            return
        }
        if recording || stoppingRecord { recordFrame(sampleBuffer) }
        guard enabled, !sending, let url = destination, let camera = device,
              let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let timestamp = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
        guard timestamp.isFinite, timestamp - lastSent >= 0.125 else { return }
        guard let attachment = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
              attachment.count == MemoryLayout<simd_float3x3>.size else {
            publish("当前视频帧缺少内参，未发送。请停止后重新连接。")
            return
        }
        let k = attachment.withUnsafeBytes { $0.loadUnaligned(as: simd_float3x3.self) }
        // Swift SIMD按列保存；传输协议明确按行输出，JPEG不旋转、不裁切、不缩放。
        let matrix: [[Float]] = (0..<3).map { row in (0..<3).map { column in k[column][row] } }
        let image = CIImage(cvPixelBuffer: buffer)
        guard let jpeg = context.jpegRepresentation(of: image, colorSpace: colorSpace, options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.8]) else { return }
        let metadata: [String: Any] = [
            "version": 1, "session_id": sessionID, "sequence": sequence, "timestamp_s": timestamp,
            "width": CVPixelBufferGetWidth(buffer), "height": CVPixelBufferGetHeight(buffer), "K": matrix,
            "intrinsics_source": "avfoundation_sample_buffer", "rotation_degrees": 0, "mirrored": false,
            "lens_id": camera.uniqueID, "zoom": Double(camera.videoZoomFactor),
            "geometric_distortion_corrected": camera.isGeometricDistortionCorrectionSupported && camera.isGeometricDistortionCorrectionEnabled
        ]
        guard let json = try? JSONSerialization.data(withJSONObject: metadata), let header = String(data: json, encoding: .utf8) else { return }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"; request.httpBody = jpeg
        request.setValue("image/jpeg", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(pairing)", forHTTPHeaderField: "Authorization")
        request.setValue(header, forHTTPHeaderField: "X-Frame-Metadata")
        let generation = sessionID
        sending = true; lastSent = timestamp; sequence += 1
        task = network.dataTask(with: request) { data, response, error in
            self.queue.async {
                guard generation == self.sessionID, self.enabled else { return }
                self.sending = false
                let statusCode = (response as? HTTPURLResponse)?.statusCode
                if statusCode == 200 {
                    self.publish("已发送 \(self.sequence) 帧 · 内参随帧同步 · 1920×1080 @ 60 FPS")
                } else {
                    let details = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
                    self.publish("发送失败：\(details?["error"] as? String ?? error?.localizedDescription ?? "请检查连接和配对码")")
                    if statusCode == 400 || statusCode == 401 { self.stop() }
                }
            }
        }
        task?.resume()
    }
    // MARK: - 自检：60 FPS＋逐帧内参（Phase 0.2 验证）
    @Published private(set) var checking = false
    private let checkStages: [(width: Int32, height: Int32)] = [(1280, 720), (1920, 1080)]
    private var checkStageIndex = 0
    private var checkReports: [String] = []
    private var checkFirstPTS = -1.0
    private var checkLastPTS = -1.0
    private var checkPreviousPTS = -1.0
    private var checkMaxGap = 0.0
    private var checkFrameCount = 0
    private var checkIntrinsicsCount = 0
    private var checkWidth = 0
    private var checkHeight = 0
    private var checkTimer: DispatchWorkItem?
    private func checklog(_ message: String) { print("GODSEYE-SELFCHECK \(message)") }
    func autoSelfCheckIfRequested() {
        let args = ProcessInfo.processInfo.arguments
        if args.contains("selfcheck") { runSelfCheck() }
        else if args.contains("recordtest") { runRecordTest() }
    }
    func runSelfCheck() {
        guard !running, !checking else { return }
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else { self.publish("自检失败：未获得相机权限。"); self.writeReport("自检失败：未获得相机权限。"); return }
            self.queue.async {
                DispatchQueue.main.async { self.checking = true }
                self.checkStageIndex = 0; self.checkReports = []
                self.checklog("自检开始：验证 60 FPS 采集与逐帧内参")
                self.publish("自检开始：依次验证 720p 与 1080p 的 60 FPS 能力…")
                self.runCheckStage()
            }
        }
    }
    private func runCheckStage() {
        checkTimer?.cancel(); checkTimer = nil
        if checkStageIndex == checkStages.count { runProductionStage(); return }
        guard checkStageIndex < checkStages.count else { finishSelfCheck(); return }
        let stage = checkStages[checkStageIndex]
        publish("自检中：\(stage.width)×\(stage.height) @ 60 FPS，采集 6 秒…")
        do { try configureCheck(width: stage.width, height: stage.height) } catch {
            let line = "\(stage.width)×\(stage.height)：不可用（\(error.localizedDescription)）"
            checkReports.append(line); checklog(line)
            checkStageIndex += 1; runCheckStage(); return
        }
        checkFirstPTS = -1; checkLastPTS = -1; checkPreviousPTS = -1
        checkFrameCount = 0; checkIntrinsicsCount = 0; checkMaxGap = 0
        checkWidth = 0; checkHeight = 0
        session.startRunning()
        let item = DispatchWorkItem { self.completeCheckStage(stage) }
        checkTimer = item
        queue.asyncAfter(deadline: .now() + 6, execute: item)
    }
    // 第三段：直接用生产路径 configure() 验证实际上送配置（1080p60＋逐帧内参）。
    private func runProductionStage() {
        publish("自检中：生产路径 1080p60，采集 6 秒…")
        do { try configure() } catch {
            let line = "生产路径 1080p60：配置失败（\(error.localizedDescription)）"
            checkReports.append(line); checklog(line)
            checkStageIndex += 2; finishSelfCheck(); return
        }
        checkFirstPTS = -1; checkLastPTS = -1; checkPreviousPTS = -1
        checkFrameCount = 0; checkIntrinsicsCount = 0; checkMaxGap = 0
        checkWidth = 0; checkHeight = 0
        session.startRunning()
        let item = DispatchWorkItem { self.completeProductionStage() }
        checkTimer = item
        queue.asyncAfter(deadline: .now() + 6, execute: item)
    }
    private func completeProductionStage() {
        if session.isRunning { session.stopRunning() }
        configured = false
        let duration = checkLastPTS - checkFirstPTS
        let line: String
        if checkFrameCount >= 2, duration > 1 {
            let fps = Double(checkFrameCount - 1) / duration
            let coverage = Double(checkIntrinsicsCount) / Double(checkFrameCount) * 100
            line = String(format: "生产路径 %d×%d：实测 %.1f FPS，最大帧间隔 %.0f ms，逐帧内参覆盖 %.0f%%（%d/%d）",
                          checkWidth, checkHeight, fps, checkMaxGap * 1000, coverage, checkIntrinsicsCount, checkFrameCount)
        } else {
            line = "生产路径：采帧不足（仅 \(checkFrameCount) 帧）"
        }
        checkReports.append(line); checklog(line)
        checkStageIndex += 1
        runCheckStage()
    }
    private func completeCheckStage(_ stage: (width: Int32, height: Int32)) {
        if session.isRunning { session.stopRunning() }
        let duration = checkLastPTS - checkFirstPTS
        let line: String
        if checkFrameCount >= 2, duration > 1 {
            let fps = Double(checkFrameCount - 1) / duration
            let coverage = Double(checkIntrinsicsCount) / Double(checkFrameCount) * 100
            line = String(format: "%d×%d：实测 %.1f FPS，最大帧间隔 %.0f ms，逐帧内参覆盖 %.0f%%（%d/%d）",
                          stage.width, stage.height, fps, checkMaxGap * 1000, coverage, checkIntrinsicsCount, checkFrameCount)
        } else {
            line = "\(stage.width)×\(stage.height)：采帧不足（仅 \(checkFrameCount) 帧）"
        }
        checkReports.append(line); checklog(line)
        checkStageIndex += 1
        runCheckStage()
    }
    private func writeReport(_ text: String, name: String = "selfcheck_report.txt") {
        guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        try? text.write(to: dir.appendingPathComponent(name), atomically: true, encoding: .utf8)
    }
    private func finishSelfCheck() {
        configured = false
        DispatchQueue.main.async { self.checking = false }
        let summary = (["自检完成："] + checkReports).joined(separator: "\n")
        checklog(summary.replacingOccurrences(of: "\n", with: " | "))
        writeReport(summary)
        publish(summary)
    }
    private func configureCheck(width w: Int32, height h: Int32) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        for input in session.inputs { session.removeInput(input) }
        for output in session.outputs { session.removeOutput(output) }
        guard session.canSetSessionPreset(.inputPriority) else { throw fail("设备不支持 inputPriority 模式。") }
        session.sessionPreset = .inputPriority
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else { throw fail("未找到后置广角相机。") }
        let target = CMTime(value: 1, timescale: 60)
        guard let format = camera.formats.first(where: { candidate in
            let d = CMVideoFormatDescriptionGetDimensions(candidate.formatDescription)
            return d.width == w && d.height == h &&
                candidate.videoSupportedFrameRateRanges.contains(where: { $0.maxFrameRate >= 59.9 })
        }) else { throw fail("该分辨率没有 60 FPS 格式。") }
        let input = try AVCaptureDeviceInput(device: camera)
        guard session.canAddInput(input) else { throw fail("无法接入相机。") }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { throw fail("无法创建视频输出。") }
        session.addOutput(output)
        try camera.lockForConfiguration()
        camera.activeFormat = format
        camera.activeVideoMinFrameDuration = target
        camera.activeVideoMaxFrameDuration = target
        camera.videoZoomFactor = 1
        if camera.isGeometricDistortionCorrectionSupported { camera.isGeometricDistortionCorrectionEnabled = true }
        camera.unlockForConfiguration()
        guard let connection = output.connection(with: .video) else { throw fail("视频连接不可用。") }
        connection.preferredVideoStabilizationMode = .off
        if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }
        guard connection.isCameraIntrinsicMatrixDeliverySupported else { throw fail("该配置不提供逐帧内参。") }
        connection.isCameraIntrinsicMatrixDeliveryEnabled = true
        device = camera; configured = true
    }
    // MARK: - 本地录像（Phase 1：AVAssetWriter 分路＋逐帧 sidecar＋尾部余量）
    @Published private(set) var recording = false
    private var writer: AVAssetWriter?
    private var writerInput: AVAssetWriterInput?
    private var writerAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var writerStarted = false
    private var sidecarHandle: FileHandle?
    private var recordID = ""
    private var recordSeq = 0
    private var recordFrameCount = 0
    private var recordDrops = 0
    private var recordFirstPTS = -1.0
    private var recordLastPTS = -1.0
    private var recordPrevPTS = -1.0
    private var recordMaxGap = 0.0
    private var stoppingRecord = false
    private var stopRequestedAt = -1.0
    private let recordTailSeconds = 0.5
    private var recordTestMode = false
    func toggleRecording() {
        queue.async {
            if self.recording { self.requestStopRecording() }
            else { self.startRecordingFlow() }
        }
    }
    private func startRecordingFlow(recordID requestedID: String? = nil, onFirstFrame: (() -> Void)? = nil) {
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else { self.publish("未获得相机权限。"); return }
            self.queue.async {
                do {
                    if !self.configured { try self.configure() }
                    if !self.session.isRunning { self.session.startRunning() }
                    try self.beginRecordFiles(requestedID: requestedID)
                    self.onFirstRecordedFrame = onFirstFrame
                    DispatchQueue.main.async { self.recording = true; UIApplication.shared.isIdleTimerDisabled = true }
                    self.publish("录像中 \(self.recordID)…")
                } catch { self.publish(error.localizedDescription) }
            }
        }
    }
    private func beginRecordFiles(requestedID: String? = nil) throws {
        let fm = FileManager.default
        guard let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first else { throw fail("无法访问文档目录。") }
        let formatter = DateFormatter(); formatter.dateFormat = "yyyyMMdd_HHmmss"
        if let requestedID, !requestedID.isEmpty, requestedID.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }) {
            recordID = requestedID
        } else {
            recordID = formatter.string(from: Date())
        }
        let dir = docs.appendingPathComponent("recordings/\(recordID)")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let newWriter = try AVAssetWriter(outputURL: dir.appendingPathComponent("video.mov"), fileType: .mov)
        let settings: [String: Any] = [AVVideoCodecKey: AVVideoCodecType.hevc,
                                       AVVideoWidthKey: 1920, AVVideoHeightKey: 1080]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        let attributes: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                                         kCVPixelBufferWidthKey as String: 1920,
                                         kCVPixelBufferHeightKey as String: 1080]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attributes)
        guard newWriter.canAdd(input) else { throw fail("无法创建录像输入。") }
        newWriter.add(input)
        guard newWriter.startWriting() else { throw fail("录像器启动失败：\(newWriter.error?.localizedDescription ?? "未知错误")") }
        writer = newWriter; writerInput = input; writerAdaptor = adaptor; writerStarted = false
        let sidecarURL = dir.appendingPathComponent("frames.jsonl")
        fm.createFile(atPath: sidecarURL.path, contents: nil)
        sidecarHandle = try FileHandle(forWritingTo: sidecarURL)
        recordSeq = 0; recordFrameCount = 0; recordDrops = 0
        recordFirstPTS = -1; recordLastPTS = -1; recordPrevPTS = -1; recordMaxGap = 0
        recordEvents = []
        stoppingRecord = false; stopRequestedAt = -1
    }
    private func recordFrame(_ sampleBuffer: CMSampleBuffer) {
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let ptsSeconds = CMTimeGetSeconds(pts)
        guard ptsSeconds.isFinite, let input = writerInput, let adaptor = writerAdaptor,
              let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        if stoppingRecord, stopRequestedAt >= 0, ptsSeconds - stopRequestedAt >= recordTailSeconds {
            finalizeRecording(); return
        }
        if !writerStarted { writer?.startSession(atSourceTime: pts); writerStarted = true }
        guard input.isReadyForMoreMediaData else { recordDrops += 1; return }
        adaptor.append(buffer, withPresentationTime: pts)
        recordFrameCount += 1
        if recordFirstPTS < 0 { recordFirstPTS = ptsSeconds }
        if recordFrameCount == 1, let callback = onFirstRecordedFrame {
            onFirstRecordedFrame = nil
            callback()
        }
        if recordPrevPTS >= 0 { let gap = ptsSeconds - recordPrevPTS; if gap > recordMaxGap { recordMaxGap = gap } }
        recordPrevPTS = ptsSeconds; recordLastPTS = ptsSeconds
        var entry: [String: Any] = ["seq": recordSeq, "pts": ptsSeconds,
                                    "host_time": ProcessInfo.processInfo.systemUptime,
                                    "width": CVPixelBufferGetWidth(buffer), "height": CVPixelBufferGetHeight(buffer)]
        if let attachment = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
           attachment.count == MemoryLayout<simd_float3x3>.size {
            let k = attachment.withUnsafeBytes { $0.loadUnaligned(as: simd_float3x3.self) }
            entry["K"] = (0..<3).map { row in (0..<3).map { column in k[column][row] } }
        }
        recordSeq += 1
        if let data = try? JSONSerialization.data(withJSONObject: entry), let text = String(data: data, encoding: .utf8) {
            sidecarHandle?.write(Data((text + "\n").utf8))
        }
        if recordFrameCount % 60 == 0 {
            publish(String(format: "录像中 %.0f 秒 · %d 帧 · 丢失 %d", ptsSeconds - recordFirstPTS, recordFrameCount, recordDrops))
        }
    }
    private func requestStopRecording() {
        guard !stoppingRecord else { return }
        stoppingRecord = true
        stopRequestedAt = recordLastPTS
        publish("正在收尾录像（保留 \(recordTailSeconds) 秒尾部）…")
        queue.asyncAfter(deadline: .now() + recordTailSeconds + 1.5) {
            if self.stoppingRecord { self.finalizeRecording() }
        }
    }
    private func finalizeRecording() {
        let oldWriter = writer, oldInput = writerInput
        writer = nil; writerInput = nil; writerAdaptor = nil; writerStarted = false
        stoppingRecord = false
        try? sidecarHandle?.close(); sidecarHandle = nil
        if !recordEvents.isEmpty, let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            let eventsURL = docs.appendingPathComponent("recordings/\(recordID)/events.json")
            if let data = try? JSONSerialization.data(withJSONObject: ["record_id": recordID, "events": recordEvents], options: .prettyPrinted) {
                try? data.write(to: eventsURL)
            }
        }
        recordEvents = []
        oldInput?.markAsFinished()
        let summary = String(format: "%@：%.1f 秒 · %d 帧 · 丢失 %d · 最大帧间隔 %.0f ms",
                             recordID, recordLastPTS - recordFirstPTS, recordFrameCount, recordDrops, recordMaxGap * 1000)
        func complete() {
            DispatchQueue.main.async {
                self.recording = false
                if !self.running { UIApplication.shared.isIdleTimerDisabled = false }
            }
            self.publish("录像已保存 \(summary)")
            self.uploadCurrentRecord()
        }
        if self.recordTestMode { self.writeReport("录像自测：" + summary, name: "recordtest_report.txt"); self.recordTestMode = false }
        guard let oldWriter else {
            complete()
            return
        }
        oldWriter.finishWriting {
            self.queue.async { complete() }
        }
    }
    private func runRecordTest() {
        recordTestMode = true
        startRecordingFlow()
        queue.asyncAfter(deadline: .now() + 10) { self.requestStopRecording() }
    }
}
