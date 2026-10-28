# 当前服务器完整解算管线：0.9 + area100

保存2026-10-28实际运行于workstation0的完整服务器管线，以及部署、恢复和独立命令行工具。

分支：`codex/server-pipeline-v09-area100-20261028`。基于原仓库已保存的v3分支新增独立目录，保留原入口和版本资料，不更新正在运行的生产服务。

## 完整处理顺序

```text
原尺寸视频解码、颜色转换
    → 每帧L192粗定位
    → 粗框ROI内AFE 5px抽帧
    → D50精定位、关键点、segmentation
    → 每段视频独立估计内参
    → 姿态候选（最多top-16）
    → 当前A颜色模型、可见表面与有效取色区域
    → 束搜索、动作独立重放、54/54检查
```

GPU使用现有FP32模型和既定批处理方式；姿态几何及原生束搜索仍包含CPU工作。保持视频原尺寸和比例，ROI通过裁剪和补边规范化。

计算主体冻结0.9，服务和CLI应用0.9-area100取色规则。置信度、姿态选择、束搜索宽度/深度等沿用当前部署，没有针对回归视频调整。

## 文件结构

```text
runtime/studio_local/        冻结计算主体：解码、模型、标定、姿态、颜色、搜索
runtime/test_1023/           当前底层源码、初始化配置及姿态资产路径
runtime/color_generalization_20261025/
                            当前A模型的冻结选择记录
team_service/               多人服务、逐帧保存、训练导出、area100适配
deployment/                 连接模板、部署入口
deployment_overlay/         启动时路径适配，不改冻结数值文件
requirements/               实际运行的计算和解码环境依赖版本
tools/                      静态资产恢复、核对、独立CLI、部署和发布
qa/                         资产恢复、路径适配测试
manifests/                  源码资产清单、四视频回归和独立目录验证摘要
docs/                       部署与验证说明
```

`studio_local`、`test_1023` 为当前代码沿用的名称，里面的依赖实际参与运行，不能按名字当成测试缓存删除。

## 获取和安装

```bash
git clone --branch codex/server-pipeline-v09-area100-20261028 https://github.com/dimensinger/God-s_EYE.git
cd God-s_EYE/server_pipeline
```

Windows拉取开发源码时可在clone命令中添加 `-c core.longpaths=true`；实际计算要求Linux x86_64和NVIDIA GPU。

按[服务器部署说明](docs/SERVER_DEPLOYMENT.md)准备两个Python环境，再恢复模型和姿态资产：

```bash
.venv/bin/python tools/fetch_assets.py
.venv/bin/python tools/verify_repository.py --assets
```

93个模型、原生库、姿态表和颜色转换表保存在本仓库自己的[配套Release](https://github.com/dimensinger/God-s_EYE/releases/tag/server-pipeline-v09-area100-20261028)。六个压缩包共约1.86GB，恢复后约2.94GB；读取本仓库即可下载，不要求访问另一个私有仓库。

私有Release需要Git凭据或 `GH_TOKEN`；也可以手动下载后执行 `tools/fetch_assets.py --from-directory /path/to/downloads`。

## 独立解算视频

无需先启动桌面App：

```bash
.venv/bin/python tools/run_video.py \
  --video /path/to/input.mp4 \
  --scramble "R U R' U'" \
  --name "example"
```

请替换为真实视频和打乱。每次创建独立项目，不复用旧视频内参、帧识别或人工修改。默认输出在 `runtime/studio_cli/projects/video_<id>`。

结果含视频信息、独立内参、AFE选择、逐帧识别与修订、`timings.json`、`search_result.json`、`search_summary.json`和动作重放检查。

多人服务也完整保存在 `team_service`；部署入口支持自己的SSH地址。账户、邀请、SSH私钥、真实视频、审核记录、训练集和环境目录没有提交。

## 实测验证

| 视频标题 | 自动结果 | 服务器完整调用耗时 |
|---|---|---:|
| 12.38 | 54/54 | 约90秒 |
| 11.17 | 54/54 | 约66秒 |
| 14.18 | 54/54 | 约70秒 |
| 9.55 | 54/54 | 约74秒 |

四段均独立估计内参、保留原尺寸，动作重放通过，没有人工纠色或参数调整。计时含加载、解码、标定、识别、搜索和保存，不含上传，完成检测最多含约2秒轮询等待。

另外在服务器新目录检查了1549个源文件、93个资产、GPU定位/关键点执行、路径迁移、姿态和颜色。同一输入的top-1姿态参数与原服务完全一致，颜色标签一致。检查使用现有Python环境，未在全新GPU主机重装全部依赖。详见 `manifests`。
