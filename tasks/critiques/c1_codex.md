当前版本不能支撑所写的 H1/H0 因果结论。已读取全部指定文件，仅做静态审查，未修改文件、未运行训练。以下路径均位于 `mmc:/home/zzg5107/orca/workspaces/muon_step_graft/personal`，审查基线为 `f6ef25c`。

## Code bugs

1. **P0 fatal：用测试集选择学习率，再用同一测试集报告效果和 CI。**  
   **证据**：[eval_gsm8k.py:27](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/eval_gsm8k.py:27) 固定 `split="test"`；[readout.py:46](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/readout.py:46) 用这些结果执行：
   ```python
   accs = [float(gsm(run_dir(out, arm, lr, 0)).mean()) for lr in GRID[arm]]
   i = int(np.argmax(accs))
   ```
   随后的 bootstrap 固定已选 LR，没有覆盖选择过程。只看种子 1–2 仍然复用了同一批测试题，不能消除题目层面的选择偏差。  
   **最小修复**：独立、按原题分组的开发集选 LR；冻结后一次性读取测试集，选择种子不进入主要估计。

2. **P0 fatal：判定规则没有完整检查镜像臂，可能错误接受因果解释。**  
   **证据**：[readout.py:118](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/readout.py:118) 的 `supported` 只要求 `rd >= 0.5` 的 GSM 点估计；遗忘指标被命名为 `"r_D_forget_supplementary"`。第 119 行的 `refuted` 完全不检查 D。  
   因而即使 `C≈B、D≈B`，也可能输出 `refuted`，但这不符合 H0 的 `D≈A` 预测。  
   **最小修复**：两个终点都检查 D，并给出 CI；预定义 `C≈B、D≈A` 的等效界限。不满足完整预测时输出 `inconclusive`。

3. **P1 major：bootstrap 破坏了跨臂配对种子。**  
   **证据**：[train.py:70](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/train.py:70) 用同一 seed 决定训练顺序；[readout.py:109](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/readout.py:109) 却逐臂独立抽种子：
   ```python
   sp = {a: rng.integers(0, 3, 3) for a in G}
   ```
   题目索引已经配对，种子索引没有配对，估计方差不再对应实际实验设计，误差方向取决于跨臂协方差。  
   **最小修复**：所有臂共用同一组重采样 seed 索引，同时保持题目配对。

4. **P1 major：小分母处理不能保证 ratio CI 有效，遗忘分母尤其没有前置门槛。**  
   **证据**：[readout.py:52](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/readout.py:52) 将 `den <= 0` 转成 NaN；第 57–60 行在比例不超过 2.5% 时直接删除这些抽样，再取百分位数。第 82 行的 gap gate 只检查 GSM8K，没有检查 `FB-FA`。  
   这会截断抽样分布；接近零的正分母仍可能产生极大比例。  
   **最小修复**：先报告两个分母的配对 CI，无法排除零时不解释 f；采用可返回无界区间的 Fieller 方法，或直接检验 `(C-B)-τ(A-B)`，避免丢弃抽样。

5. **P1 major：零范数可产生 NaN，机制检查可能同时误报通过。**  
   **证据**：[optim_graft.py:104](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/optim_graft.py:104) 无条件计算 `na / nm`、`nm / na`；第 111–112 行使用：
   ```python
   max(stats["graft_norm_relerr_max"], float(relerr))
   min(stats["graft_cos_min"], float(cos))
   ```
   NaN 可能使统计保留初始 `0/1`。[train.py:138](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/train.py:138) 只检查更新前的 loss；第 149 行 `.ne(0)` 又会把 NaN 计为“发生变化”。尚无证据表明真实训练已触发此边界。  
   **最小修复**：更新前检查候选范数和更新有限，更新后检查参数有限；零范数方向未定义时明确失败，或冻结其数学处理规则。

6. **P1 major：所谓冻结和盲读没有落实，恢复运行也可能混入旧实现结果。**  
   **证据**：[queue_runner.py:402](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/queue_runner.py:402) 提前打印 `"best lr (seed 0, GSM8K strict)"`；第 390–394 行输出 A/B 分数。[job_shim.py:88](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/job_shim.py:88) 仅凭 `os.path.exists(marker)` 跳过已有结果，没有核对代码、配置或数据指纹。  
   **最小修复**：冻结源码、配置、数据和评估内容哈希，并作为恢复条件；人可见日志隐藏分数，完整输出锁定后由持有码表的独立验证者解盲。

7. **P1 major：现有 `eval.jsonl` 不能直接作为无泄漏开发集。**  
   **证据**：[build_subset.py:27](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/build_subset.py:27) 随机打散增强样本，第 45 行直接切分前后区间；第 51 行只保存 `{"x": ..., "y": ...}`，丢失 `original_question`。同一原题的增强版本允许跨 train/eval。  
   **最小修复**：保留原题标识，先按 `original_question` 分组切分，再构建训练和开发子集。没有发现实际 GSM8K 测试题混入训练的证据；数据作者声明增强来源仅为训练集，但本项目没有自行核验。[数据说明](https://huggingface.co/datasets/meta-math/MetaMathQA)

## Fatal design flaws

1. **P0 fatal：在线 graft 不能单独识别“静态逐矩阵相对步长失配”，f 也不是已识别的因果贡献比例。**  
   **证据**：[optim_graft.py:102](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/optim_graft.py:102) 在 C/D 各自的梯度历史上计算 `ua` 和 `um`；[train.py:103](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/train.py:103) 再乘各臂独立选择的 LR。C 同时引入 Adam 的逐矩阵分配、逐步时间变化和历史依赖，既不复制 A 的实际更新范数，也不复制 A 的 `||ΔW||/||W||` 轨迹。Adam `β1=0.9` 与 Muon `momentum=0.95 + Nesterov` 又使“方向”包含动量机制差异。  
   **最小修复**：将阶段 1 结论限定为“在线更新规则的范数互换”；增加固定 LR/schedule 的配对比较、一次校准后冻结的逐矩阵倍率，以及仅匹配全局更新范数的控制。若要归因于正交化本身，还需匹配动量机制。

2. **P1 major：固定辅助组 LR 排除了直接超参差异，但没有排除优化器与辅助组的交互。**  
   **证据**：[train.py:28](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/train.py:28) 硬编码 `AUX_LR = 1e-5`；[pilot_seed/README.md:75](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/README.md:75) 仅调矩阵 LR，并在各臂 GSM 最优点比较遗忘。辅助组相同不意味着这个设置对 A/B 同样合适；不同学习程度也可能解释遗忘差异。五点网格本身不必相同，但当前没有边界扩展机制，不能保证各自最优值被括住。  
   **最小修复**：在开发集检查矩阵 LR × 共同辅助 LR 的小网格，确认差距对辅助 LR 稳健；边界最优时先扩网格；遗忘同时比较匹配目标能力的 Pareto 点。

3. **P0 fatal，针对“预训练优化器失配”归因：只有一种预训练历史，无法区分 switching penalty 与普通微调优化器差异。**  
   **证据**：[train.py:23](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/train.py:23) 只有 `Qwen/Qwen2.5-1.5B`；[BRIEF.md:38](/home/zzg5107/orca/workspaces/muon_step_graft/personal/BRIEF.md:38) 将反向切换推迟到支持 H1 后。即使 graft 有效，也没有证明被修复的差异由预训练优化器造成。近期工作在受控预训练历史和任务通用 SFT 中已报告失配效应很小，不能把 penalty 当作普遍前提。[相关受控研究](https://arxiv.org/abs/2610.22650)  
   **最小修复**：当前只声称给定 checkpoint 上的条件性现象；若保留 switching 因果主张，需要同架构、可比预算的 AdamW/Muon 预训练历史及交叉微调控制。

## Required controls before GPU

1. **P1 major：重新冻结功效和前提门槛。**  
   **证据**：[readout.py:24](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/readout.py:24) 只有三个种子；第 81–82 行使用 `2 * max(seed_std)`，这不是配对差的显著性检验，也没有计入题目不确定性。[pilot_seed/README.md:83](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/README.md:83) 自述真 f=0.85 时仅 `9/20` 仿真判为支持，引用的仿真文件不在当前仓库。  
   **最小修复**：按配对种子差和题目 discordance 核算功效，同时为 GSM 和遗忘分母设门槛；冻结补种子规则。2 pp、三个种子本身不能证明前提可靠。

2. **P1 major：把最简单的机制控制放入主比较。**  
   **证据**：[BRIEF.md:36](/home/zzg5107/orca/workspaces/muon_step_graft/personal/BRIEF.md:36) 已承认在线 graft 混合静态缩放和动态时间变化，却将静态倍率留到阶段 2。  
   **最小修复**：预注册两个控制：① 少量固定校准 batch 测得逐矩阵 Adam/Muon 更新 RMS 比，随后冻结；② 每步只匹配所有矩阵合并后的更新范数。声称优于已有实用补救时，还需成对比较 Adam-LoRA/Muon-LoRA，而非只比较全参 A。[已有 LoRA 补救](https://arxiv.org/abs/2605.10468)

3. **P1 major：补足多步状态与真实训练路径验证。**  
   **证据**：[precheck.py:98](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/precheck.py:98) 每臂只有一次 `backward()`、一次 `step()`，无法验证动量和二阶矩递推；其输入也没有走真实 response mask、梯度累积和 autocast。  
   **最小修复**：现有检查覆盖至少三步非共线固定梯度，逐步对照两套状态；另验证真实全局 batch 的 loss-token 归一化结果。覆盖方阵、长矩阵、宽矩阵和零梯度。

4. **P1 major：先锁定评估尺子。**  
   **证据**：[build_subset.py:33](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/build_subset.py:33) 删除 `"\nThe answer is:"` 后内容；[eval_gsm8k.py:17](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/eval_gsm8k.py:17) 要求 `#### `，第 43 行取首个匹配。代码没有统计训练目标中的该格式覆盖率。部分真实训练样本确实保留 `####`，因此不能断言训练完全缺少该格式。[原始样本](https://huggingface.co/datasets/meta-math/MetaMathQA)  
   **最小修复**：统计覆盖率并检查真实样本；用预定义格式、自我修正和数值等价案例校验抽取器，再冻结主指标与敏感性指标。

5. **P1 major：修正输出和中断机制后再启动。**  
   **证据**：[run_registered.sh:20](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/bash/run_registered.sh:20) 将输出放在仓库的 `outputs/`；[train.py:163](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/train.py:163) 保存每个模型，调度器没有对应清理；[job_shim.py:90](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/job_shim.py:90) 仅在整个训练段结束后响应 STOP。  
   **最小修复**：输出显式指向批准的 `/data` 路径，声明全 sweep 磁盘峰值；冻结评估后按保留策略清理模型；训练内提供可恢复的干净退出点，并落实维护窗口检查。

## Minor

- **P2 minor：常识评分可运行，但证据保存不足。**  
  [eval_commonsense.py:26](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/eval_commonsense.py:26) 明确 `num_fewshot=0`；第 36 行只保存正确性，没有保存选项似然、题目哈希和实际任务配置。固定版本的 `acc_norm` 按选项字符长度归一化，不能称为 token 长度归一化。[评分实现](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/v0.4.13/lm_eval/api/task.py) **最小修复**：保存完整配置、数据指纹和选项分数，并报告逐任务 `acc/acc_norm`，避免平均值掩盖反向变化。

- **P2 minor：发散路径没有实现完整结果语义。**  
  [queue_runner.py:297](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/scripts/queue_runner.py:297) 的 `mark_diverged` 只生成 GSM 零分记录；第 428 行仍会安排常识评估，可能读取不存在的模型。**最小修复**：传播明确失败状态，缺失终点返回不可估计，避免继续加载模型。

- **P2 minor：旧模型可以用于首轮，但不能承担代际泛化。**  
  [pilot_seed/README.md:65](/home/zzg5107/orca/workspaces/muon_step_graft/personal/pilot_seed/README.md:65) 只固定 Qwen2.5-1.5B。更近代际的小模型已经存在，但未经核实的预训练优化器不能自动满足研究前提。[Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) **最小修复**：保留可核实预训练历史的首轮模型，将结论限定于该 checkpoint；泛化主张需第二家族或更新代际复现。

核心实现中**没有发现** C/D 漏推进状态：两套状态读取同一个累积梯度，且只施加一次 graft 更新；所有臂当前均为零 weight decay；Qwen 的 tied embedding/head、norm 和 bias 进入同一辅助组；fp32 参数、全局 loss-token 加权累积及长宽矩阵转置路径与注册公式一致。`0.2 * sqrt(max(m,n))` 是 Moonlight 的近似 RMS 缩放，NS5 后不保证元素 RMS 精确等于 0.2。[缩放定义](https://arxiv.org/abs/2502.16982)
