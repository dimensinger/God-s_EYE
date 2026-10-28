# Linux GPU 服务器部署

本说明用于新目录部署。计算包根目录是本分支的 server_pipeline。现有 workstation0 正在运行的服务、账户和项目不需要因本次入库而重新部署。

## 1. 准备环境

基线运行于 Linux x86_64、NVIDIA RTX 3070 Ti 8 GB。需要可用 NVIDIA 驱动、Python 3.12、SSH 服务和用户级 systemd。服务器默认使用最多 16 个逻辑 CPU、8 个姿态进程和 8 个搜索线程。

选择独立目录，例如：

```bash
git clone --branch codex/server-pipeline-v09-area100-20261028 https://github.com/dimensinger/God-s_EYE.git /home/your-user/God-s_EYE
cd /home/your-user/God-s_EYE/server_pipeline
python3.12 -m venv .venv
python3.12 -m venv .media
.venv/bin/python -m pip install --upgrade pip
.media/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements/requirements-runtime.lock
.media/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements/requirements-media.lock
```

依赖文件记录实际部署版本。CUDA 相关 wheel 与系统驱动需要相容；原生 `.so` 来自该 Linux x86_64 基线。其他架构或系统库版本应重新构建并验证原生模块。

`.media` 中 PyAV/FFmpeg 的实际构建必须支持 CUDA 硬件解码；仅安装同版本号不等于具备相同 FFmpeg 功能。现有解码器在硬解不可用时可以退回软件解码，但运行速度会变化。

## 2. 恢复模型与姿态资产

仓库为私有，下载 Release 需要相应 GitHub 读取权限。可使用已有 Git 凭据，或通过环境变量提供 `GH_TOKEN`；不要把 token 写入代码或提交到仓库。

```bash
.venv/bin/python tools/fetch_assets.py
.venv/bin/python tools/verify_repository.py --assets
```

也可以先从 Release 下载六个 `GodsEye-server-assets-*.tar.gz`，放到独立目录：

```bash
.venv/bin/python tools/fetch_assets.py --from-directory /path/to/downloads
```

恢复脚本仅安装清单列出的静态资产，会检查内容，拒绝替换内容不同的现有文件。六个包共约 1.86 GB，恢复后约 2.94 GB。视频、审核项目、训练集和账户不在这些包里。

## 3. 配置连接与创建管理员

```bash
cp deployment/server-settings.example.json deployment/server-settings.json
```

编辑 `host`、`port`、`ssh_user`，填写同事客户端实际可连接的 SSH 地址。`remote_port` 保持 8790，以匹配冻结代码的 SSH 转发限制。

```bash
.venv/bin/python tools/install_server.py --install-service
systemctl --user status godseye-team.service
```

仅当账户登记不存在时才创建管理员。生成的 `team_service/state/administrator.invite.json` 只交给管理员本人；同事邀请在管理员 App 中分别生成。

服务使用 Linux 用户自己的 SSH `authorized_keys`，添加受限制的转发密钥。首次初始化需要 SSH 服务器已生成 `/etc/ssh/ssh_host_ed25519_key.pub`。

`install_server.py` 不会覆盖已有账户登记，也会拒绝覆盖内容不同的现有 systemd 服务配置。若要让用户退出登录后服务继续运行，可由管理员配置该用户的 systemd linger。

## 4. 核对新部署

```bash
.venv/bin/python -c "import torch,onnxruntime as ort; print(torch.cuda.is_available()); print(ort.get_available_providers())"
.venv/bin/python tools/verify_repository.py --assets
.venv/bin/python tools/fetch_assets.py --check-only
```

随后从客户端导入管理员邀请，使用新视频测试上传、抽帧、重算、单帧保存、训练集导出和最终搜索。GPU 型号、依赖构建或 CPU 配置变化后，需要重新测量时间及核对结果，不能直接沿用旧机器的耗时。

本次提交已经核对源码与当前部署一致，并验证资产恢复工具；尚未在一台全新的 GPU 主机上从零安装全部 Python 环境。

## 5. 实际数据的备份

Git 和模型 Release 不包含实际标注数据。需要另外保存 `team_service/state`、每个真实用户的 `runtime/studio_team_<id>`，以及本机的草稿和逐帧保存记录。备份位置应限制访问，不能上传为通用安装包或源码附件。

## 直接解算和路径适配

使用 `.venv/bin/python tools/run_video.py --video /path/to/video.mp4 --scramble "R U R' U'"`，替换为真实视频和打乱。CLI会独立估计内参并完成搜索，输出到新项目。

CLI和deployment/launcher.py自动启用deployment_overlay，把旧部署前缀映射到本目录runtime，不修改冻结源码和数值配置。不要绕过这些入口直接运行旧脚本。配套模型附件位于本仓库自己的Release。
