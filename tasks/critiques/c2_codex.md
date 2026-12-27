1. **P1：三种子“95% CI”未经校准，DEV 选优噪声可能超过 2 点门槛。**  
   证据：[readout.py:233]( /home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:233)、[预注册§5](/home/zzg5107/orca/workspaces/muon_step_graft/personal/prereg/stage1_prereg.md:124)。`2×max(两臂种子标准差)`衡量的是边际波动，不是配对差的不确定性，也没有补足三种子 percentile bootstrap 的覆盖率。CPU 调用冻结函数的合法二元簇样例，三个配对差为 **1.96、1.96、8.05 点**，返回 gap **3.99**、CI **[1.31, 7.73]**、PASS；配对种子差的 df=2 t 区间却包含零。另以簇内完全相关、两臂不一致率 20% 为例，400 DEV 的配对差标准误约 **2.23 点**；919 TEST 对真实 2 点差距，仅 CI 下界为正这一条件的近似功效就只有 **27%**，尚未加入种子噪声。独立 TEST 避免直接泄漏，但不能让 seed-0 选出的 LR 自动稳定。

   **最低成本修复**：CPU 模拟整条 gate 的覆盖率和功效，并对 DEV 簇重采样检查 LR 选择稳定性；种子项采用配对差的小样本校正，功效不足的失败标为 inconclusive。**修改判定需要改冻结的 `readout.py`、预注册并重冻结。**

2. **P1：`tuned_aux` 仍不能排除辅助组调参混淆。**  
   证据：[readout.py:171](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:171)、[预注册:139](/home/zzg5107/orca/workspaces/muon_step_graft/personal/prereg/stage1_prereg.md:139)。矩阵 LR 在 aux=`1e-5` 时选定，之后改变 aux，却不重新选择矩阵 LR。如果两者存在交互，Muon 的联合最优点可以完全落在搜索路径之外；两个一维最优点都不在边界，也不能排除这种情况。PASS 因而仍可能来自失配的 Muon 配方。

   **最低 GPU 修复**：seed 0 在各臂选中的 aux 上，先补矩阵 LR 的相邻两档，共最多四个新任务；若最优点移动，再继续交替搜索，最后补选定配方的种子。这个检查只能逐步增强排除力度。零新增 GPU 的处理只能收窄结论为“顺序搜索所得配方的差距”。**改搜索需要修改冻结代码、预注册并重冻结。**

3. **P1：gate 已注定失败后，runner 仍继续花卡时。**  
   证据：[queue_runner.py:456](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/queue_runner.py:456)、[readout.py:267](/home/zzg5107/orca/workspaces/muon_step_graft/personal/scripts/readout.py:267)。矩阵网格扩展后，最优点若仍在外边界，当前规则已保证最终 gate 不通过；runner 却继续辅助 LR 搜索和补种子。最坏还会执行 **8 个辅助搜索任务加 8 个补种子任务**。辅助最优点仍在边界时，也会继续补种子。这些任务不能改变当前 gate 的结果。

   **最低成本修复**：每轮 seed-0 搜索结束后，用 CPU 检查已有边界标志；确定不合格就记录原因并退出，不启动后续任务。**只需修改冻结的 `queue_runner.py` 并重冻结，无额外 GPU 成本。**

底座方面，[OLMo 原报告表22](https://arxiv.org/html/2501.00656v3#A2)给出的 base GSM 为 43.8%，不能代替当前提示格式下的测量，也不能证明饱和。本地 tokenizer、模型配置和生成配置的 EOS 均为 `100257`，未发现 EOS 错配。

未修改文件，未运行 GPU。
