# Auto Run 契约：Muon Step Grafting (mgs): AdamW/Muon 跨阶段微调步长隔离 (`ar-02f22669`)

- **Run ID**: `ar-02f22669`
- **项目**: `muon-step-graft`
- **成果页面**: `research/muon-step-graft`
- **主机 / 工作区**: `mmc` · `/home/zzg5107/orca/workspaces/muon_step_graft/personal`
- **模式**: nonstop（永不停歇：严禁自行停止；连续两轮无净增益时自动扩大范围到更强实验/新基线/新模型家族并继续推进）
- **硬截止**: `None`
- **主推 / 异构独立挑刺**: `claude` · `codex`
- **子代理并发上限**: 3
- **挑刺模板**: `experiment`
- **GPU 策略**: 允许使用 GPU（统一经 sv1 READY/GO 排卡，遵守安全红线，队列至少保留 1 个高价值预备任务，避免空卡）

## 核心目标

面向 ICML 2027 端到端推进 Muon Step Grafting（mgs，Idea Lab 3b2053b1，已取代原自动先导 pil-8029b0d5bdb5）：(1) Stage 0（0 GPU）：通读 BRIEF.md 与迁入 pilot_seed/ 的参考实现，核查 mmc:/data/zzg5107/hf/hub 已缓存开源底座（Qwen2.5-1.5B、Llama-2-7B 及最新过训 AdamW 底座）与辅助参数组（嵌入/归一化/偏置/输出头）学习率混淆，完成 2026 文献复核（含 OpenReview 辅助 LR 与 Spectral Momentum Steering）及 Codex 只读红队挑刺（加 < /dev/null），向 sv0 提交干净的 Stage 1 冻结预注册与代码 diff；(2) Stage 1（经 sv0/sv1）：先跑差距前提门控（确认 AdamW 与 Muon 在各自最优全局学习率且统一辅助 AdamW 设置下存在 >=2pp 且 >=2sigma 差距），再用 2x2 双向逐矩阵嫁接（A: AdamW，B: Muon 0.2 RMS，C: Muon 方向 + AdamW 逐矩阵范数，D: AdamW 方向 + Muon 逐矩阵范数）在 GSM8K 与五项常识遗忘上分离步长分配（H1）与更新几何（H0），并完成独立盲审；(3) Stage 2（若支持 H1）：检验免 AdamW 二阶矩显存的一次性静态逐矩阵学习率倍数校准、完整学习遗忘帕累托前沿、第二规模/模型家族以及 Muon 预训练转 AdamW 微调反向（若否定 H1 则转向验证精确排除步长后的几何失配机制）。未经用户口头批准不写 paper/。

## 护栏

- 所有 GPU 实验须先过 sv0 方案与冻结审查，再经 sv1 READY/GO 排卡（优先级 ACL Tier-0 > qkn/asb/mgs > 4 条抢救线）；禁碰 GPU 0，遵守 mmc 3 卡上限、88,000 MiB/卡红线与 04:25-07:05 EST 维护窗口（04:50 前清空）
- 未经用户明确批准严禁创建或撰写 paper/；结论写入 results/、STATUS.md、overview.json 与 Doubao 页面 research/muon-step-graft
- 严禁触碰 pcz、Shicheng、shijie、ACL 项目或其他项目的 /data 目录；优先复用 /data/zzg5107/hf/hub 缓存并遵守 /data 234.12 GB 底线，退出保持 kept_model_bytes=0
- 严格盲审隔离，多随机种子收齐前不偷看局部差值；后台调用 Codex CLI 务必加 < /dev/null（若默认模型不可用用 -m gpt-6.1-sol），mmc 无 autorun.env 时将轮次账本记入 tasks/autorun-<id>.ledger.md
- 严禁推送公开仓库或删除用户数据；nonstop 模式下严禁自行停机，上下文达 25-30% 时在边界写交接提交并 /clear

## 每轮必做

1. 读最新状态并派生异构只读挑刺子代理（`codex`）找最致命短板。
2. `autorun cycle-start ar-02f22669 --critic codex --critique '<短板>' --action '<行动>'`
3. 统筹子代理并行执行，持续用 `autorun heartbeat ar-02f22669 --action '<进展>'` 上报。
4. 独立验收（只合净增益、退步回滚）后执行 `autorun cycle-end ar-02f22669 <cycle_id> --verdict ... --net-gain ... --gpu-hours ... --commit ...`，立刻进入下一轮。
