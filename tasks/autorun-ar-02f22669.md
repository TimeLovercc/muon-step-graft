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

## 交接（主会话 ar-02f22669，2026-12-27 18:47 EST，第 1 轮结束）

- **第 1 轮（cy-f6de21e3，improved，0 GPU-h，commit bd6f7e7）**：Stage 0 完成。pilot_seed 加固进 `scripts/`，Stage 1 预注册 `prereg/stage1_prereg.md` 已冻结（`prereg/frozen_manifest.json`），约 18:46 EST 用 `panes.py send meta` 发给 sv0（消息内自标 18:50，系估计值） 请求 G1 检查。红队与验收报告在 `tasks/critiques/`（c1_codex.md、c1_literature.md、c1_verify_codex.md）。CPU 证据在 `results/stage0/`。
- **等待中**：sv0 对预注册的检查回复（会以消息进入本会话）。收到 OK 后：向 sv1 发 READY round 1（`panes.py send sv1`；内容：base olmo2-1b，1–2 卡、绝不用 GPU 0，ledger CAP=30 card-h，smoke→stageA→phase1，峰值显存未测、smoke 测，下载已完成无新增，`bash bash/run_stage1.sh --smoke|--stageA|--phase1` 加 `GPUS=`，STOP 文件 `/home/zzg5107/muon_step_graft_work/olmo2-1b/outputs/STOP`，停机规则=门控 exit 7 或账本封顶 exit 4）。拿到 GO 后按顺序跑；smoke 后读 `outputs/smoke_gate.json`，stageA 后读 `outputs/stageA_gate.json` 和 `stageA_samples.json`（读 8 条真实输出），phase1 结束前不看 `gate.json`。
- **工作目录**：`/home/zzg5107/muon_step_graft_work/olmo2-1b/`（data、outputs）；venv/uv 缓存在 `/home/zzg5107/muon_step_graft_work/{venv,uv_cache}`；HF 缓存在 /data（OLMo-2-1B 5.94 GB 已下载）。
- **Codex 用法**：`codex exec --ephemeral -s read-only -m gpt-6.1-sol -C <worktree> "<prompt>" < /dev/null > <file> 2>&1`（默认模型 gpt-6.2-sol 在 mmc 不可用）。
- **第 2 轮计划**（不依赖 sv0）：(a) Codex 只读挑刺冻结后的预注册，专找"会让第一轮 GPU 白花"的缺陷（门控功效、DEV 选 LR 噪声、OLMo-2 中期训练含 GSM 类数据的影响）；(b) 为后备/第二家族底座 smollm3-3b 准备 `bash/run_stage1_smollm3.sh` 与 CPU 预检（下载 6.15 GB 到 /data 前先确认 /data 余量 ≥ 底线 + 10 GB），保持队列里有 1 个预备任务；改动 `scripts/*.py` 会使冻结失效，须重新冻结并告知 sv0。
- **教训**：在等待进程的 shell 里用 `pgrep -f '<pattern>'` 会匹配到自己；按 PID 等（`while kill -0 PID`）。

### 第 2 轮（cy-e00a42a2，improved，0 GPU-h，commit ed1ca0c，2026-12-27 18:59 EST）
- Codex 二次挑刺（`tasks/critiques/c2_codex.md`）3 个 P1 已修：门控区间改为 Satterthwaite t（状态 pass/reversed/no_gap/underpowered，underpowered 时补种子 3-4 一次）、tuned_aux 回调一次矩阵 LR、边界注定失败即 exit 7；CAP 30→40。重冻结后约 18:59 EST 再次通知 sv0 改查 ed1ca0c。
- 仍在等 sv0 回复；收到 OK 后按第 1 轮交接里的 READY 内容发 sv1（CAP 改为 40）。下一轮候选：smollm3-3b 预备任务（launcher + CPU 预检），或 sv0 提出的修改。
- **清空后重启**（2026-12-27 19:0x EST 写）：重读 `BRIEF.md`、本文件两节交接、`prereg/stage1_prereg.md`、`tasks/critiques/c2_codex.md`；本会话没有在跑的后台 shell 或 Codex，无需重挂等待（GPU 1 上的 expdrop_probe 进程属于别的项目，勿动）；sv0 的回复会作为消息进入；当前冻结提交 ed1ca0c，账本上限 CAP=40。

### sv0 裁决后（2026-12-27 19:18 EST）
- sv0 19:11 EST 带条件接受（裁决全文 `mmc:/home/zzg5107/orca/workspaces/idea-survey/main/tmp/sv0-job/ruling-mgs-stage1-prereg.txt`）。C1-C4、W1-W4、R1 已在一次重新冻结提交 1220ec4 中完成（code_sha 变为 f9358885，因 train.py 注释改动），diff 已发 sv0 复核；HEAD 9d25ad3。
- **下一步**：等 sv0 对 diff 的 OK；然后向 sv1 发 READY round 1（三次启动：--smoke、--stageA、--phase1，每次有 START/END；CAP 40；一卡一任务；READY 须声明 smoke 实测的训练 max_memory_reserved、vLLM 0.40 x 卡、lm_eval 0.45 x 卡；phase1 只在 smoke_gate ok、stageA_gate ok 且主会话读过 stageA_samples.json 后启动；rc 9 停在 04:25 前的需 07:05 后由 sv1 决定重启）。任何非 PASS 的门控结果（看 gate.json 的 cause）先报 sv0，再申请下一个底座。

### 第 3 轮（cy-2a5061c3，improved，0 GPU-h，commit 1edfee3，2026-12-27 19:52 EST）
- 19:21 EST 向 sv1 发出 READY round 1（冻结 1220ec4；先只要 smoke 的 GO，要一张空余 ≥ 50 GB 的卡；smoke 实测训练峰值后再发一条带实测值的消息申请 --stageA；--phase1 在 smoke_gate、stageA_gate 都 ok 且读过 stageA_samples.json 后）。19:52 时 sv1 正在处理别的项目的长回合，尚未回复。拿到 GO 后在 tmux `mgs-s1` 里跑：`cd /home/zzg5107/orca/workspaces/muon_step_graft/personal && GPUS=<k> bash bash/run_stage1.sh --smoke`。
- 第二阶段（嫁接臂）判读规则在独立分支 `TimeLovercc/phase2-rev`（worktree `/home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev`，da3fc68，已推送）修订：t 反演区间、t 分位种子计划、覆盖两锚点的嫁接网格、C/D 触边扫参后 exit 7、分组作废、tuned_aux 复核、敏感性扩展、cause 顺序（sv0 R2）。19:50 EST 送 sv0（meta）审。**严禁在 round 1 期间把它合并进 personal 的 scripts/**（runner 每个 job 都从 personal/scripts 起子进程，改文件会改正在跑的阶段）；合并与重冻结只在 phase-1 END 之后、读 gate.json 之前，并在同一次重冻结里设第二轮 CAP。
- 证据：分支上 `results/stage1b_design/coverage_sim.txt`、`e2e_scenarios.txt`；挑刺与核验 `tasks/critiques/c3_agy.md`、`c3_verify_agy.md`。
- 后备底座 smollm3-3b CPU 预检通过（`results/stage0_smollm3/`；工作目录 `/home/zzg5107/muon_step_graft_work/smollm3-3b/`）。它要真正上 GPU 还需要：按底座分开的冻结清单（现在 check_frozen 只认一个 `prereg/frozen_manifest.json` 且 base 固定 olmo2-1b）、自己的启动脚本、sv0 审和 smoke 测显存（嫁接臂状态约 61 GB，加激活可能逼近 88,000 MiB）。
- 异构挑刺改用 agy：`agy --model gemini-4-neon-high --sandbox --dangerously-skip-permissions --disable-slash-commands --print-timeout 40m -p "<提示>" < /dev/null > <文件> 2>&1`。
- 第 4 轮已开始挑刺（`tasks/critiques/c4_prompt.txt` → `c4_agy.md`，问项目层面最致命的短板：门控失败时有没有可发表结果、第二底座/任务轴、C/D/E/S 能否真正分离、结论是否可操作）。

### 第 4 轮（cy-4156de6c，improved，0 GPU-h，commit 02253c8，2026-12-27 20:12 EST）与清空前交接
- **sv0 裁决**：20:02 EST 对 phase2-rev 的 da3fc68 给 DIFF OK WITH CONDITIONS（全文就是那条消息，要点已写进 STATUS.md 20:10 条）。C1：第 4 轮单独提交并在重冻结前送审（已做：da3fc68..6afb4ed 于 20:09 EST 送 meta）；重冻结那次提交只能改 `prereg/frozen_manifest.json`（新 readout/queue_runner sha 与 scripts_sha，code_sha 仍为 f9358885…）、`bash/run_stage1.sh` 的 CAP 和一行冻结说明，此后任何别的改动都要给出不来自 gate.json 的理由并重新送审。C2：第二轮 READY 要贴 `readout.py <OUT> phase2_size` 的输出（每臂网格、次数、卡时）并据此设 CAP；超过 50 卡时先报用户，再找 sv1。C3 已做。R1：olmo2-1b 的 gate.json 由 1220ec4 旧代码写出，若出现 TUNED_AUX_ONLY_FAIL 且 extension_needed 为真，按 EXTENSION_PENDING 读。smollm3-3b 只认作后备，正式 GO 前需真实入口 smoke 记录最重状态嫁接臂一个完整优化步加评测的峰值显存（< 88,000 MiB）。
- **等待中**：(1) sv1 对 19:21 READY 的 GO（只要 smoke；sv1 20:08 时仍在忙别的项目，两张卡 GPU 2/3 基本空闲）；(2) sv0 对 6afb4ed 的复核。两者都会作为消息进入本会话。本会话没有在跑的后台 shell 或 agy/Codex 进程，重启后无需重挂等待。
- **拿到 GO 后**：在 personal worktree 里 `tmux new -d -s mgs-s1`，然后 `cd /home/zzg5107/orca/workspaces/muon_step_graft/personal && GPUS=<k> bash bash/run_stage1.sh --smoke 2>&1 | tee -a /home/zzg5107/muon_step_graft_work/olmo2-1b/outputs/launcher_smoke.log`；结束后读 `outputs/smoke_gate.json`（arms 的 max_mem_reserved_mib、horizon_train_max_mem_reserved_mib、base_cs_max_mem_reserved_mib），把实测峰值发给 sv1 申请 --stageA；stageA 后读 `stageA_gate.json` 和 `stageA_samples.json`（8 条真实输出逐条看），再申请 --phase1；phase1 期间不看 gate.json，结束后才读。启动前确认 personal 的 scripts/bash/prereg 与 1220ec4 一致、工作区干净（`git status`）。
- **phase-1 END 之后**：合并 phase2-rev（`git merge TimeLovercc/phase2-rev`，冲突只可能在 STATUS/overview/tasks），跑 `bash bash/run_stage1.sh --freeze`，CAP 设为 已花卡时 + phase2_size 的 card_h_max（向上取整），一次提交，送 sv0 diff；门控通过则跑 phase2_size 发第二轮 READY，门控失败则跑 `readout.py <OUT> negative --seeds <gate seeds>` 并报 sv0。
- **下一轮候选（不依赖 GPU）**：为 smollm3-3b 准备按底座分开的冻结清单与启动脚本（放在 phase2-rev 上，随重冻结一起审）；或文献复核 Bagai 等人全文（需 mmini 浏览器，sv0 W4 要求书面使用前核实）。
- 异构挑刺/核验命令：`agy --model gemini-4-neon-high --sandbox --dangerously-skip-permissions --disable-slash-commands --print-timeout 40m -p "<提示>" < /dev/null > <文件> 2>&1`。

### sv0 复核 6afb4ed 之后（2026-12-27 20:20 EST）
- sv0 20:17 EST：6afb4ed DIFF OK，只附一个文字条件 C1。phase2-rev 上的 `results/stage1b_design/coverage_sim.txt` 第 8 行括号里把 sv0 的 seed-8 重跑说成 Monte Carlo 误差，这是错的；重冻结那次提交里把整个括号换成 `(sv0 reran the recorded seed-7 call on 12/27 20:1x EST: the first four lines are identical.)`。这是重冻结提交唯一允许的非清单改动（另外三项：frozen_manifest.json、run_stage1.sh 的 CAP、一行冻结说明）。
- 报告时要用的读法：R1 C_at_B_tuned_aux 沿用 C 在 AUX_MAIN 下选的矩阵 lr，所以调优辅助学习率复核对 C 偏保守，报告时照此表述；R2 phase2_size 每次运行都按 Stage A 的 t_job 计价，第二轮 READY 要写出所用单次时长，CAP 不得未经用户超过 50 卡时；R3 olmo2-1b 的 gate.json 仍按 20:02 的 R1 读（TUNED_AUX_ONLY_FAIL 且 extension_needed 为真时读作 EXTENSION_PENDING）；R4 forgetting_led_followup_allowed 为真只允许向 sv0 提后续，后续要单独预注册和 READY。
- sv0 复算的第二轮最坏规模：65 次、61.75 卡时（> 50），这种情况先报用户再找 sv1。
- 仍在等 sv1 对 19:21 READY 的 GO；20:19 时 GPU 2、3 被别的项目占用。

### 第 5 轮（cy-83ff8bf1，进行中，2026-12-27 20:30 EST）
- agy 挑刺 `tasks/critiques/c5_agy.md`（提示 `c5_prompt.txt`）。主会话核实：P0 共享卡属实（queue_runner.py:64,202 按整卡 memory.used ≥ 88,000 MiB 判停，含他人显存；vLLM 启动要空闲 ≥ 0.40×97,887 = 39,155 MiB，vllm/v1/worker/utils.py:842；lm_eval 上限 0.45×卡），20:27 EST 已给 sv1 发更正：要空卡（非 GPU 0），否则他人占用 ≤ 35,000 MiB 且稳定，绝不与 ~78 GB 任务同卡。P1 graft_s 在 Stage 1b 只作描述（readout.py:516,522），属实。
- 两个子代理并行（后台）：(A) phase2-rev 上两次提交：sv0 C1 的 coverage_sim.txt 文字修正；去掉 Stage 1b 的 graft_s 并复算 phase2_size（目标最坏 < 50 卡时）与 e2e 场景；(B) 新分支 `TimeLovercc/smollm3-base`（worktree `/home/zzg5107/orca/workspaces/muon_step_graft/smollm3-base`，自 6afb4ed）：启动脚本改底座、补 guard_selftest.json、3B 显存估算与等价修复（graft_e 不全量缓存、必要时梯度检查点）、CPU 等价校验、prereg 加后备底座小节，不冻结。
- 子代理回报后：主会话独立复核（A 的 diff 不碰 code_sha 五个文件、phase2_size 数字自己复跑一次），A 的两提交送 sv0（说明 C1 已单独提交，因而重冻结提交只剩清单、CAP、冻结行）；B 的分支送 sv0 预审。若清空：本轮子代理若仍在跑，重启后用 `git log TimeLovercc/phase2-rev`、`git log TimeLovercc/smollm3-base` 看是否已提交。
- **第 5 轮结束（2026-12-27 20:47 EST）**：A 完成：phase2-rev 377907b（C1 文字）、6112883（Stage 1b 去 S；最坏 65/61.75 → 52/49.40 卡时，tuned-hold 49/46.55 → 40/38.00；t_job > 0.9615 h 时最坏又过 50）。主会话复核：五个受保护脚本无 diff，smoke 仍跑六臂（optim_graft.ARMS 同序），13 次 ×0.95 = 12.35 卡时与 sv0 的分解一致。B 完成：smollm3-base 16dd4b0（未冻结；启动脚本 BASE、graft_e 用 grad 缓冲、仅 smollm3 开激活检查点、smoke 最长批放第 2 步、prereg 第 11 节），估计峰值 85,546 → 65,185 MiB；每次运行估 2.2-3 卡时（未测），其 phase 1 26 次很可能 > 50 卡时须报用户，TRAIN_CAP_H 3.0 可能卡住。20:46 EST 两处 diff 合成一条消息送 sv0（文本存于本会话 scratchpad，要点即上述）。
- **round 1 新读法**：1220ec4 的 smoke 把最长批放在第 1 步（优化器状态尚未创建），smoke 的 max_memory_reserved 低估全程峰值；smoke 后给 sv1 报峰值时加上"最长批激活 − 常规批激活"的余量（可从 smoke 各臂 max_mem 与 horizon_train 的差估）。
- **重冻结提交（phase-1 END 后）**：除清单、CAP、冻结行外，还要改 run_stage1.sh:12 注释里的 "C, D, E, S"（与 CAP 同文件）。若 sv0 不接受 6112883，则回退到 6afb4ed+377907b 合并。
- **等待中**：sv1 对 round 1 的 GO（卡条件已收紧）；sv0 对 phase2-rev 6112883 与 smollm3-base 16dd4b0 的复核。无后台 shell、无子代理在跑。

### 第 6 轮（cy-8eb8b338，进行中，2026-12-27 20:50 EST）
- 挑刺沿用 c5_agy P1#4（Stage 2 无代码、无预注册草案）。一个子代理在新分支 `TimeLovercc/stage2-dev`（worktree `/home/zzg5107/orca/workspaces/muon_step_graft/stage2-dev`，自 phase2-rev 6112883）起草 `prereg/stage2_prereg.md`（H1 / H0 / 门控失败三条路径），在 optim_graft.py 加 S2、W2、动量匹配臂与显式 wd，扩展 precheck.py 做 CPU 参考校验（结果在 `results/stage2_design/`）。不冻结、不碰 personal。
- 若清空时子代理仍在跑：重启后 `git -C /home/zzg5107/orca/workspaces/muon_step_graft/stage2-dev log --oneline -3` 看是否已提交；回报后主会话复核（现有臂逐位一致、新臂对参考的误差、每轮卡时 ≤ 50），再决定是否随 sv0 下一次复核一起送审（不要为它单独打扰 sv0）。
- **sv0 20:55 EST 裁决（第 5 轮 diff）**：(1) phase2-rev 6afb4ed..6112883 DIFF OK（规模手算一致：最坏 52 次/49.40 卡时，tuned-hold 40/38.00）。重冻结提交只含 frozen_manifest.json、CAP、冻结行、run_stage1.sh:12 注释改为 "C, D, E"。Stage A 实测 t_job 下超 50 卡时先报用户再找 sv1。(2) smollm3-base 16dd4b0 仅预审、无 GO；正式 READY 前需要：a. 按底座分开的清单（不得与 olmo2-1b 共用 prereg/frozen_manifest.json）的冻结提交 + sv0 diff（含 prereg 第 11 节的门控、停止规则、CAP）；b. 经启动脚本的真实入口 GPU smoke（C/D/E 加评测），报整卡 nvidia-smi 峰值（< 88,000 MiB）与单次时长，按它设 TRAIN_CAP_H（被截断的运行无效）；c. phase 1 26 次约 57-78 卡时，> 50 须用户批准（sv0 无权批）。跨底座表述要写明 graft_e 实现不同、只在 CPU 缩小模型上 6+4 步逐位一致；保留 graft_e 的 assert 与 docstring 行。(3) round 1 峰值读法接受并更正：申报峰值 = max(第 1 步峰值 + 最重臂优化器状态字节, 后续步峰值 + 最长批激活余量)，用整卡 nvidia-smi 报。olmo2-1b 最重臂（C/D/E、S 校准期）优化器状态 = 15,425 MiB（矩阵 1,073,741,824 参数 × 12 B = 12,288 MiB；辅助 411,174,912 参数 × 8 B = 3,137 MiB）。冻结代码只给每臂总 max_mem_reserved 和账本的 max_card_mib，不分步，所以保守申报 = 整卡峰值（ledger max_card_mib，减去他人占用）+ 15,425 MiB。
- **第 6 轮结束（2026-12-27 21:05 EST）**：stage2-dev 0be647d（子代理）+ 4063c9a（主会话：草案把 H1-2 最坏 67.2 卡时拆成两个 READY 规避 50 卡时线，改为交用户；一轮不得为压线拆分）。主会话复核：precheck step5 六个 Stage 1 臂对 6112883 优化器逐位一致，train.py 新增必填 `--matrix_wd`（queue_runner 两处显式传 0）。草案不单独送 sv0，随 phase-1 END 后的重冻结 diff 一起送（仍在读 gate.json 之前）。注意：stage2-dev 改了 train.py/queue_runner.py，与 smollm3-base 的 train.py/optim_graft.py 改动将来合并会冲突，届时手工合。

### 清空前交接（2026-12-27 21:06 EST）
- **在等**：(1) sv1 对 19:21 READY round 1 的 GO（20:27 已收紧卡条件：空卡非 GPU 0，或他人 ≤ 35,000 MiB）；(2) 无其他待复核项（sv0 20:55 已裁决第 5 轮全部 diff）。消息会进入本会话。无后台 shell、无子代理、无 agy/Codex 在跑，重启后不用重挂等待。
- **拿到 GO 后**：确认 personal 的 scripts/bash/prereg 与 1220ec4 一致且工作区干净；`tmux new -d -s mgs-s1`，在其中 `cd /home/zzg5107/orca/workspaces/muon_step_graft/personal && GPUS=<k> bash bash/run_stage1.sh --smoke 2>&1 | tee -a /home/zzg5107/muon_step_graft_work/olmo2-1b/outputs/launcher_smoke.log`。smoke 后读 `outputs/smoke_gate.json` 与账本 max_card_mib，向 sv1 申报峰值 = 整卡峰值（减去他人占用）+ 15,425 MiB（见 sv0 20:55 第 (3) 条），申请 --stageA；stageA 后读 stageA_gate.json、stageA_samples.json（8 条逐条看）与实测 t_job（> 0.9615 h 则第二轮最坏超 50 卡时，须报用户），再申请 --phase1；phase1 期间不看 gate.json。
- **phase-1 END 后**：`git merge TimeLovercc/phase2-rev`（6112883）→ `bash bash/run_stage1.sh --freeze` → 一次提交只含 frozen_manifest.json、CAP（= 已花卡时 + phase2_size 的 card_h_max，向上取整）、冻结行、run_stage1.sh:12 注释改 "C, D, E" → 送 sv0 diff，同时附 stage2-dev 草案（4063c9a）请其预审 → 门控通过则发第二轮 READY（贴 phase2_size 输出与所用 t_job），失败则 `readout.py <OUT> negative --seeds <gate seeds>` 报 sv0。
- **后备 smollm3-3b**（16dd4b0，sv0 预审过）：正式 READY 前要 a 按底座分开的清单冻结提交 + sv0 diff，b GPU smoke（C/D/E + 评测，整卡峰值 < 88,000 MiB，实测单次时长定 TRAIN_CAP_H），c phase 1 约 57-78 卡时，超 50 须用户批准。
