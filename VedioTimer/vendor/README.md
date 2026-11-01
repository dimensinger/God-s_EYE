# 来源

min2phase.js 原样复制自 `/Users/tcy/Documents/obsidian_cstimer/src/vendor/min2phase.js`（2026-10-20），按用户指定复用该项目三阶生成器。原项目仓库许可证一并保留为 obsidian-cstimer-LICENSE。该文件自身未附独立许可头，保留原始来源以供后续发布时核对上游归属。

生成流程沿用源项目 src/scramble.ts 的 generate333Scramble。solve 返回随机状态的解法，将其作为打乱应用后，实际目标状态用 fromScramble 计算，不能直接把抽样状态当作公式目标。
