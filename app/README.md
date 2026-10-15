# God's eye 完整本地 App

本目录包含现用 React 网页、扫描识别、视频动作识别、CFOP 分析/节点求解，以及 Android 工程源码。生产视觉算法继续使用仓库根目录的 `core/`、`extensions/` 和 `run.py`；没有再嵌套克隆一份后端。

## Windows 首次安装

需要 Windows x64、Python **3.12**、Node.js **24**（含 npm）、Git 和 Git LFS，以及本仓库访问权限。当前交付使用 CPU 推理。

```powershell
git clone --branch codex/full-app-integration --single-branch https://github.com/dimensinger/God-s_EYE.git
cd God-s_EYE
git lfs install
git lfs pull
.\app\setup_project.bat
```

请使用 Git 克隆；GitHub 的普通源码 ZIP 不能保证包含 LFS 模型内容。首次安装需要联网下载 Python/Node 依赖。模型与查找表随本分支提供，约 650 MB，安装后无需原开发电脑上的资源文件夹。

如果默认 `python` 不是 3.12，可指定解释器：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\app\scripts\setup_project.ps1 -Python "C:\path\to\Python312\python.exe"
```

安装脚本建立两个独立环境，安装锁定依赖和前端依赖，执行生产构建，然后校验模型：

- `app/.venv/`：网页接口、分割、颜色识别和主管线，NumPy 2.4。
- `.venv-video/`：检测/姿态常驻进程，NumPy 1.26、OpenVINO、Numba。

请保留这两个环境的分离。精确环境见 `requirements-lock.txt` 和 `requirements-pose-lock.txt`；直接依赖见对应的非 lock 文件。`pyproject.toml`/`uv.lock` 保留了主环境的 uv 安装入口；首次使用优先运行上述安装脚本，它同时准备独立工作进程。

## 启动与停止

双击 `app/start_app.bat`，然后打开 **http://127.0.0.1:5173/**。

该入口启动三个后端，再启动前端。也可分别运行 `app/start_all_backends.bat` 和以下命令：

```powershell
cd .\app\前端ui
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

关闭前端终端停止网页开发服务器；`app/stop_all_backends.bat` 停止后端。切换到本分支前，请先停止旧目录中的同端口服务，避免仍连接旧进程。

| 服务 | 默认地址 | 用途 |
| --- | --- | --- |
| 前端 | http://127.0.0.1:5173/ | 三维复盘、公式库、记录、节点分析 |
| CFOP | http://127.0.0.1:5058/health | 公式分析与节点求解 |
| 扫描识别 | http://127.0.0.1:8765/health | 六面初始状态识别 |
| 视频识别 | http://127.0.0.1:8766/health | 视频上传、动作推断、任务进度 |

视频识别上传路径为 `/api/video-recognition`，表单字段为 `video` 和 `scramble`；任务进度通过返回的 `status_url` 查询。扫描上传路径为 `/api/process`。运行日志和任务产物位于 `app/.backend-runtime/` 及 `app/recognition_backend/sessions/`，不提交到 Git。

默认网页连接当前电脑。需要修改服务地址时，参考 `前端ui/.env.example`，复制为 `.env.local` 后重启前端，或使用已有设置入口。局域网视频接口需通过 `scripts/start_video_recognition.ps1 -Lan` 启动；本次没有部署 Pad，也没有发布 APK。

## 使用流程

1. “识别求解”上传六面展示视频，确认状态后求解；可复制生成的打乱公式。
2. “视频识别”选择动作视频、粘贴初始打乱、点击开始识别。默认进入时公式为空，上传后可以更换视频。
3. 识别结果进入三维复盘，支持进退、变速、CFOP 节点分析、AI 求解、公式库与本地记录。

进度包含当前阶段及处理帧数。停止等待只会停止前端轮询，已经开始的后台动作识别可能继续运行。时间戳目前保留后端输出能力，尚未接入前端播放对齐，后续需要单独处理。

## 校验与限制

```powershell
.\app\.venv\Scripts\python.exe .\app\scripts\verify_resources.py
cd app
.\.venv\Scripts\python.exe -m pytest recognition_backend/test_state_runtime.py video_recognition_backend/test_web_app.py -q
cd 前端ui
npm.cmd run build
npm.cmd run test:video-recognition
node test_ai_node_solver.js
node scripts/verify_state_mapping.js ../tests/fixtures/state02.json
```

模型原始校验清单为根目录 `models/YYF_ASSET_MANIFEST.json`，实际交付子集为 `models/APP_RUNTIME_MANIFEST.json`。Windows 原生 DLL 与冻结的 C/H 源码哈希单独核对。原始清单中的 Linux `.so` 和未使用的 `bfs_index.pkl` 不属于本次 Windows 运行资源。

CPU 上完整视频逐帧识别明显慢于复用帧缓存的动作搜索，不能把后端缓存搜索的约 20 秒当成完整流程耗时。部分复杂状态的原生 CFOP 候选仍可能无法通过复原校验，此时保留明确失败结果，不把未验证公式当成成功。完整历史 lint 及 Android 模板测试不作为本次网页交付通过项。

16 GB 内存的电脑建议依次执行扫描与动作识别；同时运行训练等大内存任务可能导致识别失败。接口会将预处理解码、内存或模型初始化错误报告为失败，避免将提前结束的视频输出当成完整识别。

本分支的验证记录见 [VALIDATION.md](VALIDATION.md)。
