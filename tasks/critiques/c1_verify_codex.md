## P0/P1 status

本次未修改文件、未运行训练或 GPU 作业。完成静态核对、内存模拟、评分案例检查及固定版本数据核验。以下链接均指向 `mmc:/home/zzg5107/orca/workspaces/muon_step_graft/personal`。

旧报告编号按原章节对应：

| 旧项 | 状态 | 新版本证据 |
|---|---|---|
| Code bugs 1：测试集选 LR | **RESOLVED** | [readout.py:70](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:70) 固定划分 400 DEV / 919 TEST；109 行仅 DEV 选 LR，162 行仅 TEST 读数。 |
| Code bugs 2：镜像臂判定不完整 | **PARTIAL** | [readout.py:285](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:285) 主判定两分支均检查 D 点估计和 CI；298 行遗忘判定仍只检查 D 点估计。 |
| Code bugs 3：种子未配对 | **RESOLVED** | [readout.py:190](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:190)、270 行所有臂共用 cluster、题目和 seed 索引。 |
| Code bugs 4：小分母、截断 bootstrap | **RESOLVED** | [readout.py:199](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:199) 按注册定义反演，不丢抽样；295 行另设遗忘分母门槛。 |
| Code bugs 5：NaN 与机制误报 | **PARTIAL** | [optim_graft.py:96](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/optim_graft.py:96)、164 行补了 graft 检查；118 行辅助更新和更新后参数仍无有限性检查。 |
| Code bugs 6：冻结、盲读、旧结果混入 | **PARTIAL** | [queue_runner.py:515](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/queue_runner.py:515) 检查当前源码；[job_shim.py:88](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/job_shim.py:88) 恢复仍只检查 marker。 |
| Code bugs 7：旧 eval 分组泄漏 | **PARTIAL** | 新 DEV 不再使用该文件；[build_subset.py:45](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/build_subset.py:45)、51 行仍按样本切分并丢弃原题标识，旧 `eval.jsonl` 仍不可作为独立 DEV。 |
| Fatal design flaws 1：静态失配及因果份额归因 | **PARTIAL** | [prereg:18](/home/zzg5107/orca/workspaces/muon_step_graft/personal/prereg/stage1_prereg.md:18) 收窄范围，加入 E/S；但136行仍各臂独立调 LR，没有固定 LR 的配对分解。 |
| Fatal design flaws 2：辅助组交互 | **PARTIAL** | [queue_runner.py:453](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/queue_runner.py:453) 增加顺序辅助 LR 搜索；没有矩阵 LR × 辅助 LR 联合搜索或匹配能力比较。 |
| Fatal design flaws 3：预训练历史归因 | **RESOLVED** | 就主张范围而言已解决：[prereg:18](/home/zzg5107/orca/workspaces/muon_step_graft/personal/prereg/stage1_prereg.md:18) 明确 Stage 1 不证明 switching 因果关系；对应实验仍未完成。 |
| Required controls 1：功效与门槛 | **PARTIAL** | [readout.py:211](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:211)、236 行实现配对 CI 和冻结补种子规则；半宽投影仍是启发式，没有功效验证。 |
| Required controls 2：简单机制控制 | **RESOLVED** | [optim_graft.py:123](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/optim_graft.py:123)、151 行实现 E/S，且进入主比较。 |
| Required controls 3：多步和真实训练路径验证 | **PARTIAL** | [precheck.py:169](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/precheck.py:169) 增加四步、三种形状对照；101 行仍不是生产 response mask、全局梯度累积路径，也未覆盖零梯度。 |
| Required controls 4：锁定评分尺子 | **PARTIAL** | [precheck.py:85](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/precheck.py:85) 增加格式统计；当前训练文件为 100000/100000 含 `#### `，但有效数值解析率仍统计错误，见 N7。 |
| Required controls 5：输出与中断 | **PARTIAL** | 两次评估后删除已实现；[run_stage1.sh:19](/home/zzg5107/orca/workspaces/muon_step_graft/personal/bash/run_stage1.sh:19) 输出仍在 `/home`；[job_shim.py:90](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/job_shim.py:90) 仅段边界响应 STOP，无训练内恢复点。 |

## Prereg-code mismatches

- **M1：单变量分解表述过强。** [prereg:48](/home/zzg5107/orca/workspaces/muon_step_graft/personal/prereg/stage1_prereg.md:48) 称 B→E、E→C “only” 改变一个因素；实际各臂独立选 LR、各自在自己的梯度历史上计算范数，不能据此声称实际轨迹只改变该因素。

- **M2：遗忘没有落实 “same bands”。** [prereg:146](/home/zzg5107/orca/workspaces/muon_step_graft/personal/prereg/stage1_prereg.md:146) 对应的 [readout.py:298](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:298) 漏掉 `lo(r_D_forget)>0.2` 和 `hi(r_D_forget)<0.6`。内存执行确认：`CI(r_D_forget)=null` 时仍可输出 `supported`。311 行的全局检查也未约束遗忘判定。

- **M3：S 的注册日志缺失。** [prereg:46](/home/zzg5107/orca/workspaces/muon_step_graft/personal/prereg/stage1_prereg.md:46) 要求 S 每250步记录 Adam/Muon 参考范数；[optim_graft.py:153](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/optim_graft.py:153) 校准后调用 `_apply` 不传 `ref`，这些字段消失。

- **M4：冻结与恢复校验不完整。** [run_stage1.sh:72](/home/zzg5107/orca/workspaces/muon_step_graft/personal/bash/run_stage1.sh:72) 只冻结 Python 源码，不覆盖预注册、launcher、锁文件、训练数据或评估记录；没有检查 manifest 已提交。[readout.py:109](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:109) 选 LR 不校验 sweep 指纹，158 行仅校验入选训练的三文件 `code_sha`。旧评估或改过的数据仍能进入读数。manifest 当前尚未生成。

- **M5：直接读数可绕过补种子规则。** runner 在 [queue_runner.py:470](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/queue_runner.py:470) 正确使用注册种子数；但 [readout.py:252](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:252)、353 行接受任意 `--seeds`，不核对 gate 选择的名单。

其余核心规则静态一致：A–E 更新公式；S 在51..100步累计50个比值、第100步释放矩阵 AdamW moments；双 gate、阈值、边界规则、主判定两分支的 `r_D`、三项敏感性，以及注册的 Fieller 型反演。

固定数据核验通过：GSM-Plus 保留的9233条记录全部精确匹配 `seed_question`，每个原题恰有7条扰动；加原题后每 cluster 8项。DEV/TEST 无交集。

## New bugs

1. **N1，P1：发散路径被新断言截断，且仍可能选中发散格。**  
   [optim_graft.py:98](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/optim_graft.py:98) 的 `assert math.isfinite(...)` 先于 [train.py:147](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/train.py:147) 写发散标记。NaN 梯度会直接退出1，runner 报普通失败。已有标记又被 [readout.py:110](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:110) 记为 `0.0`，全部零分时 `argmax` 可选中它；159 行随后断言退出。入选 LR 的 seed 1 发散同样使整个读数崩溃。

2. **N2，P1：Stage A 用 mtime 把暂停时间计入评估耗时。**  
   [queue_runner.py:422](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/queue_runner.py:422)：`getmtime(model_dropped)-getmtime(train_summary)`。训练后 STOP 两小时再恢复，会把原约1小时的任务估成3小时，错误拒绝 phase1；反过来模型加载、预处理和保存时间没有完整计入估计。

3. **N3，P1：最坏任务数少算2个。**  
   [queue_runner.py:425](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/queue_runner.py:425) 写 `8 + 8 + 8`。实际矩阵搜索剩余最多 `2×6−2=10`，辅助搜索8，补种子8，共 **26**。投影可放行实际超过 cap 的计划。

4. **N4，P1：终止外层 launcher 不会回收后台 runner。**  
   [run_stage1.sh:86](/home/zzg5107/orca/workspaces/muon_step_graft/personal/bash/run_stage1.sh:86) 后台 `setsid timeout ... &`，清理仅在 `wait` 正常返回后执行，没有信号/退出 trap。无 GPU 复现确认：向 Bash PID 发 SIGTERM 后，脱离会话的任务仍存活，且未打印 `GPU_RELEASE`。

5. **N5，P1：`GPU_RELEASE` 不能保证输出或成功释放。**  
   [queue_runner.py:319](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/queue_runner.py:319) 在打印前调用可能失败的 `nvidia-smi`；[run_stage1.sh:54](/home/zzg5107/orca/workspaces/muon_step_graft/personal/bash/run_stage1.sh:54) 同样受 `set -euo pipefail` 影响。查询失败时两处均可能不输出；shell 检出非零 `group_left`/`our_compute_apps` 也不会改变97行退出码。

6. **N6，P1：模型删除无法从关键中断点恢复。**  
   [drop_model.py:14](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/drop_model.py:14)：先 `shutil.rmtree(m)`，再写 marker。两行之间中断后，恢复会跳过两次评估、重新执行删除，并因目录已不存在而失败。

7. **N7，P1：解析率统计的是 regex 命中，不是有效数值。**  
   [eval_gsm8k.py:77](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/eval_gsm8k.py:77)：`"parsed_strict": m is not None`。`#### 1/0`、`#### .` 均计为解析成功，虽然 `to_num` 返回 `None`，因此95%解析门槛可失效。

针对指定疑点，**未发现正常路径的无限循环**：[readout.py:123](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:123) 每次从原网格重建，只扩一次；scale-arm 调用最终落到 A/B，递归终止。模拟也确认扩展后仍在边界会正常结束，再由 gate 拒绝。

评分案例实测：`1,000`、`3/5` 与 `0.6`、负数、末尾 `.`、`193.333` 对 gold `193.33` 均正确；`$5` 仅 flexible 接受。另有字面偏差：[eval_gsm8k.py:58](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/eval_gsm8k.py:58) 按约分后的分母判断整数，故 gold `5.0` 不享受注册的小数容差；固定数据中未发现这种 gold。

## Verdict

NOT-READY：阻断项为归因口径、遗忘 D 区间、冻结与恢复校验、发散处理、Stage A 投影、launcher 回收与 GPU_RELEASE，以及删除恢复和解析率错误。
