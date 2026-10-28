# 当前服务器结构

runtime/studio_local/import_video.py是完整视频入口，负责组织解码、逐帧L192、ROI内AFE、精定位和关键点、分割、独立标定、姿态颜色以及在线束搜索。

media_worker.py、gpu_decode.py、gpu_lut.py处理原尺寸解码和颜色转换；cross_frame_models.py保持当前各模型的批处理与输出顺序；calibration.py只使用本段视频的几何观测估计内参。

pose_worker.py及底层new_runtime.py加载冻结姿态资产；parallel_frames.py并行处理各帧并按原顺序收集。当前A颜色模型是color_A_global_balance_seed42.pt，服务和CLI应用color_area_policy.py的100像素规则。

online_search.py按原时间顺序接收完成的帧，使用原生CPU搜索，最终独立重放动作。计算代码及原始配置保存在runtime中，启动适配位于deployment_overlay，不改模型或数值参数。

team_service.py提供账户和转发，每个用户运行独立tenant_entry.py。真实项目位于runtime/studio_team_<account_id>，含uploads、projects、web/assets、runtime、exports；账户登记在team_service/state。实际用户目录不进入Git或发布附件。

独立CLI使用runtime/studio_cli，结果不会混入某个人工审核账户。tools/run_video.py完成单段完整流程，tools/install_server.py部署多人服务，tools/fetch_assets.py恢复静态模型和姿态资产。
