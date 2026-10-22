# 严格等价加速实施记录

## 黄金基准

- 生产代码：`1f22544`；历史运行记录HEAD为`6c6cb80`，当时工作树随后提交为`c6ba72b`。
- 原运行：`output/yyf_main_acceptance_20261021/run_1`；只读逻辑归档：`data/baselines/yyf7_5_20261022`，包含输入MOV。权重与外部资产另行独立复制到归档assets目录，原资产目录保持原样；由冻结manifest核验。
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

## 配置筛选

六组均全视频严格通过：t1/q4=285.50s，t1/q8=289.26s，t2/q4=283.58s，t2/q8=290.42s，t4/q4=282.80s，t4/q8=283.99s。差异小，不能证明某线程数显著更优。按预定“单次筛选最快”规则选择t4/q4，再进行独立交替重复测量。筛选期间补充了队列计时元数据；最终性能批次须使用已提交的固定代码。详见`grid_results.json`，本批不作为最终重复benchmark。

## HLG 查表

`--color-conversion reference|lut` 默认reference。仅将RGB24通道的HLG逆曲线替换为256项表；构表精确保留float32除255输入舍入。色域矩阵、软裁切、BT709输出曲线、uint8量化和方向保持原调用。256级通道穷举通过；完整视频逐像素测试使用同一解码帧运行两条路径，并同时匹配黄金BGR哈希。

HLG完整像素验收：`hlg_pixel_verification.json`，527帧全部逐像素一致，且reference路径与冻结BGR哈希全部匹配。此微基准用于正确性，不作为端到端提速结论。下一步采用固定代码，轮换serial/reference、pipeline/reference、pipeline/lut顺序，各三次完整运行。

## 最终验收与资源归档

固定eaa240f代码完成九次交替完整运行，全部严格通过。中位数：serial/reference 438.05s，pipeline/reference 291.34s，pipeline/lut 237.85s；详见FINAL_REPORT.md与final_benchmark.json。最后两次负载较高，慢样本全部保留。

计时结束后，独立归档49个资源文件（包括6个Mac原生库），逐个对照冻结哈希验证，原始视频归档也验证通过。见archive_receipt.json；资源位于data/baselines/yyf7_5_20261022/assets与macos_native，不进入Git。默认仍为serial/reference，推荐本视频显式使用pipeline/lut、4线程4槽，暂不合并main或切换全局默认。
