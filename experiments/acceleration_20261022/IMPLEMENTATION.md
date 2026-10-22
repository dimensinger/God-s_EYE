# 严格等价加速实施记录

## 黄金基准

- 生产代码：`1f22544`；历史运行记录HEAD为`6c6cb80`，当时工作树随后提交为`c6ba72b`。
- 原运行：`output/yyf_main_acceptance_20261021/run_1`；只读逻辑归档：`data/baselines/yyf7_5_20261022`，包含输入MOV。权重保留原资产目录，由冻结manifest核验。
- Git 中保存 `test/latest_integration/yyf_frozen`，含输入、参数、依赖、原生编译收据、完整离散结果/姿态候选、像素哈希及文件封印。
- 串行复验：`output/acceleration_serial_freeze_retry/run_1`，527帧、225接纳、83原始动作、54/54重放，完整严格比较通过。新测436.34秒；历史332.40秒仅作历史参考，性能结论必须使用本轮交替测量。
- 首次受限执行在OpenVINO初始化出现internal error，退出1，未进入视频推理；不计入性能样本。放开本地原生运行权限后完整运行通过。

## 实现

三角色流水：独立解码进程、已有独立检测/姿态进程、主进程分割/颜色；两个主进程调度线程仅协调IPC和原有姿态包装。各角色顺序处理，有界FIFO，所有拒绝帧也携带完成结果。

帧使用临时 `.npy` mmap 环形槽共享，姿态进程以只读映射读取。每条等待队列容量4或8，总槽数`2*q+3`，末端消费后归还。临时文件在任务结束清理，避免全视频驻留以及跨进程传输整帧数组。

`--execution serial|pipeline` 默认serial，`--queue-capacity 4|8` 默认8，`--threads 1|2|4` 默认4。检测和求解维持同一事务；每帧快照隔离 `last_result`，主进程原门控与颜色调用链不变。当前不实施流式束搜索。

比较工具：`scripts/yyf_acceptance.py compare RUN_DIR`。线程/容量筛选和交替重复运行：`scripts/benchmark_acceleration.py`。阶段结果将在验收后补充。

## 第一阶段完整验收

`output/acceleration_pipeline_validation/run_1_pipeline_reference_t4_q8`：严格比较及所有527帧BGR哈希通过，225接纳、83动作、54/54；单次287.69秒，进程树RSS采样峰值2.77GiB（共享页可能重复计数）。与本轮串行单次436.34秒相比约1.52倍，仅作初验，最终需交替重复测量。
