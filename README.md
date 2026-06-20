# God's EYE - 魔方打乱识别与求解器

God's EYE 是一个基于计算机视觉的魔方识别与智能求解系统，集成了基于 YOLO 和 PnP 的状态识别后端、基于 CFOP 与 Kociemba 算法的求解后端，以及一个高度可交互的 3D 魔方前端系统。

## 项目架构

项目由三大核心模块组成：

1. **前端交互 UI (`前端ui/`)**
   基于 React 与 Vite 构建，提供 3D 魔方的流畅渲染、播放时间轴交互、智能优化路径切入（如：自动识别冗余公式并高亮“✨省x步”）、和本地算法兜底功能。
2. **视频识别后端 (`recognition_backend/`)**
   提供魔方视频流处理、YOLO 的颜色与关键点识别、PnP 物理姿态解算。
3. **CFOP 求解判定后端 (`00 CFOP求解判定/绝对公式求解后端/api.py`)**
   利用 Python 强大的本地算法模块，对魔方的离散状态进行解析，判定复原的 C/F/O/P 里程碑进度并搜索局部最优公式。

---

## 依赖与安装指南 (环境清理验证版)

项目分别有 Python 和 Node.js 环境依赖，推荐分别配置：

### 1. 准备 Python 后端环境
系统需要 Python 3.10 或以上版本。由于项目涉及深度学习相关模块，强烈建议在**虚拟环境**下执行。
> **注意**：项目未打包核心模型文件（`models/`）。如需进行计算机视觉推演，需先通过其他途径获取 `.pt` 权重文件放入根目录的 `models/models/` 文件夹内。

```powershell
# 在根目录创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\activate

# 安装所有依赖库 (这会自动安装包括 Flask, OpenCV, Ultralytics 等必要依赖)
pip install -r requirements.txt
# 或者
pip install .
```

### 2. 准备 Node.js 前端环境
需要系统安装有 Node.js (推荐 v18+)。

```powershell
# 进入前端目录
cd 前端ui

# 下载所有前端库依赖 (注意：node_modules 已在 Git 中被忽略)
npm install
```

---

## 如何启动与运行项目

请打开三个独立的终端窗口分别启动服务：

### 服务 1：启动公式求解后端 (端口 5058)
负责为前端提供强大的状态分析和阶段匹配。
```powershell
# 在根目录下激活环境
.\.venv\Scripts\activate
# 运行后端
python "00 CFOP求解判定/绝对公式求解后端/api.py"
```

### 服务 2：启动视频识别后端 (端口 8765)
负责与前端通信接收上传的视频，进行智能切割并识别状态。
```powershell
# 在根目录下激活环境
.\.venv\Scripts\activate
# 运行识别模块
python "recognition_backend/web_app.py" --host 127.0.0.1 --port 8765
```

### 服务 3：启动前端 UI (端口 5173)
渲染可交互的 3D 魔方并访问后端服务。
```powershell
cd 前端ui
# 启动 Vite 本地开发服务器
npm run dev
# 或执行打包
# npm run build
```

访问 `http://localhost:5173/` 即可看到主控制界面。

---

## 参与开发

- 如果您需要使用独立的命令进行验证，您可以在根目录执行相关的测试脚本 (例如 `python demo_cli.py ...`，参考 `00 CFOP求解判定/README.md`)。
- 环境配置可参考 `.env.example`。
