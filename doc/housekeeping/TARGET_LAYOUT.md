# 目标目录与模块所有权

> Phase 1 的设计稿保留在下方作为决策记录。Phase 3 按最终验收口径已落地：`core/` 只放生产管线并按 `pipeline/module_a_detection/module_b_segmentation/module_c_pose/module_d_state/temporal/shared` 分类；`test/` 使用完全同名的模块分类，开发和历史版放在各模块之下。不再建立另一套 `current/candidates/research` 可导入源码树。

这是迁移设计，不表示这些目录已经是生产实现。Phase 1 不创建第二套可导入源码，以避免新旧 package 同时存在。

```text
rubiks-cube-perception/
├── run.py                         # 仅装配与 CLI，不承载算法
├── core/
│   ├── contracts/                 # FrameObservation、接口、schema
│   ├── module_a_detection/
│   │   ├── current/               # 经验收的唯一默认实现
│   │   ├── candidates/            # manual/其他候选，禁止隐式启用
│   │   └── tests/
│   ├── module_b_segmentation/
│   │   ├── current/
│   │   ├── candidates/
│   │   └── tests/
│   ├── module_c_pose/
│   │   ├── current/               # 当前生产姿态实现
│   │   ├── candidates/            # 可替换候选
│   │   └── tests/
│   ├── module_d_state/
│   │   ├── current/
│   │   ├── candidates/
│   │   └── tests/
│   ├── temporal/                  # beam search / state sync
│   └── orchestration/             # pipeline、配置、错误策略
├── research/
│   └── pose_solver/
│       ├── submillisecond/
│       ├── all_roots/
│       ├── blind_correspondence/
│       └── shared_simulation/
├── tests/
│   ├── contract/
│   ├── integration/
│   ├── regression/
│   └── fixtures/
├── tools/                         # 可复现诊断/数据转换，非运行时依赖
├── docs/
│   ├── architecture/
│   ├── decisions/
│   ├── experiments/
│   ├── handoffs/
│   └── housekeeping/
└── resources/
    └── registry.yaml              # 外部模型、BFS表、视频的路径与哈希
```

## 边界规则

- `run.py` 只能依赖 `core/*/current` 和稳定 contract；不得导入 `research/`。
- `current` 不是“最新文件”，而是通过模块验收的版本。
- `candidates` 保留来源提交、差异说明和验收结果；不能靠复制覆盖升级。
- `research/pose_solver` 可以共享几何常量和 simulator，但不得产生导入 `run.py` 的反向依赖。
- 大模型、BFS 表和真实视频默认保持仓库外资源；Git 只记录 registry、哈希和获取/挂载方法。
- 历史快照与不可追溯产物进入工作区级 archive/quarantine，不放进 Python import 路径。

## 从当前布局到目标布局的顺序

1. 先冻结 `core/types.py`、`core/interfaces.py`、`cube_model.py` 和 facelet ordering 的契约测试。
2. 修复 package import 后建立最小 `run.py` 烟测；不顺手改变算法。
3. 逐模块建立 candidate adapter，先并列测试，再选择 current。
4. 最后迁移目录；每一次移动独立提交并登记 relocation manifest。
5. 所有调用点稳定后才归档旧路径，且归档仍不删除。
