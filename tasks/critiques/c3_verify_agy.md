**结论**：`NOT-READY`

存在 1 个 P0 崩溃漏洞（主臂严格解析率 `< 0.95` 时 `full()` 抛出 `KeyError`）与 2 个 P1 不一致（`gate()` 的 `cause` 顺序误将 Bagai et al. 复现归类为 `NO_GAP`/`REVERSED`，以及 Section 7 Round-2 计数公式重复计入复用的 gate 种子）。其余检查项均通过。

### 发现项

1. **[P0 bug] 主臂触发 `parse_rate_strict < 0.95` 时 `full()` 抛出 `KeyError: 'f_C'`**
   - **引用**：[scripts/readout.py:480-490](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L480-L490) 与 [scripts/readout.py:519](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L519)
     > `if void["primary"]: ... return` (L480-484) 仅在 `load()` 之前执行；随后 L487-490 检查 `min(info[name]["parse_rate_strict"]) < 0.95` 并写入 `void[GROUP[name]]`，计算 `usable = {k for k in live if not void[GROUP[k]]}`，但之后没有再次拦截 `void["primary"]`。若任一主臂（`adamw`/`muon`/`graft_c`/`graft_d`）严格解析率 `< 0.95`，四个主臂全部被踢出 `usable`，`point` 缺少 `f_C`/`r_D`/`forget_gap`，L519 `if p["f_C"] >= 0.7` 直接抛出 `KeyError`（L547、L554 同样会报错），违背 [prereg/stage1_prereg.md:199-201](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L199-L201) 的 `primary: inconclusive` 约定。
   - **修复**：在 L489 之后立刻增加一次 `if void["primary"]:` 早退（写入 `readout_seeds{len(seeds)}.json`，含 `verdict: "inconclusive"`、`reason: "primary arm unusable"`、`void` 与 `arms: info`，打印后 `return`）。

2. **[P1 mismatch] `gate()` 的 `cause` 顺序把 `TUNED_AUX_ONLY_FAIL` 移到了 `REVERSED`/`NO_GAP` 之后**
   - **引用**：[scripts/readout.py:427-430](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L427-L430) 对比 [prereg/stage1_prereg.md:162-166](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L162-L166)
     > `"REVERSED" if "reversed" in statuses else "NO_GAP" if "no_gap" in statuses else "EXTENSION_PENDING" if extension else "TUNED_AUX_ONLY_FAIL" if eq["pass"] and not tuned["pass"]`
     > 当 `equal_aux` 通过而 `tuned_aux` 为决定性 `no_gap` 或 `reversed`（即最典型的 Bagai et al. 复现）时，`cause` 会被标成 `NO_GAP` 或 `REVERSED`（含义为“该基座无差距”），`TUNED_AUX_ONLY_FAIL` 反而只剩 `tuned_aux` 为 `underpowered` 且 `extension=False` 时才能触发。注意 `extension` 在出现 `reversed`/`no_gap` 时恒为 `False`。
   - **修复**：调整为 `PASS` -> `SEARCH_INCOMPLETE` -> `EXTENSION_PENDING` -> `TUNED_AUX_ONLY_FAIL` -> `REVERSED` -> `NO_GAP` -> `UNDERPOWERED_NONPOSITIVE_GAP` -> `UNDERPOWERED_AFTER_EXTENSION`，并同步更新 [scripts/readout.py:30-32](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L30-L32) 与 [prereg/stage1_prereg.md:162-166](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L162-L166)（补上 `EXTENSION_PENDING`）。

3. **[P1 mismatch] Section 7 Round-2 的运行数公式重复计入了复用的 gate 种子**
   - **引用**：[prereg/stage1_prereg.md:234-237](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L234-L237) 对比 [prereg/stage1_prereg.md:191-193](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L191-L193)
     > `16-20 sweep runs (4-5 levels per graft arm, plus extensions) + 6(n-1) seed runs + 2(n - n_gate) tuned-cell runs ... about 23 card-h at n = 3 and 41 at n = 5`
     > `A_eq`/`B_eq` 复用 Phase 1 的 `n_gate` 个种子，实际新增种子数为 `4(n-1)`（嫁接臂）`+ 2(n - n_gate)`（`A_eq`/`B_eq`）`+ 最多 2(n - n_gate)`（不同的 tuned cells）。按原文 `6(n-1)` 在 `n=3, n_gate=3` 时会多算 4 个 run（26.6 card-h 而非 23 card-h；后者恰与 `16 + 4*(3-1) = 24` runs 吻合），且 4 臂 4-5 档加最多 4 次外扩为 16-24 个 sweep runs。
   - **修复**：改为 `16-24 sweep runs (4-5 levels per graft arm, plus up to 4 extensions) + 4(n-1) graft seed runs + 2(n - n_gate) equal-aux A/B seed runs + up to 2(n - n_gate) tuned-cell runs`。

4. **[P2 nit] `t_half()` 未拦截零方差 `v == 0`**
   - **引用**：[scripts/readout.py:314-321](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L314-L321)
     > L320 `df = v ** 2 / sum(x ** 2 / d for x, d in terms)` 在 `v == 0`（如零残差匹配点）时产生 `0/0 = nan`，使 `ratio_t_ci` 把精确匹配点 `tau` 误排除。
   - **修复**：L320 前加 `if v == 0: return 0.0`。

5. **[P2 nit] prereg 引用的覆盖率文件缺失与 5.8 节旧公式残留**
   - **引用**：[prereg/stage1_prereg.md:198](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L198)（`results/stage1b_design/coverage_sim.txt` 目录中尚不存在，仅有 `cov_sim.py`/`e2e_sim.py`/`e2e_scenarios.txt`）与 [prereg/stage1_prereg.md:168-170](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L168-L170)（仍写旧 `1.96` 公式，而 [scripts/readout.py:422](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L422) 已改为 `seed_plan()`）。
   - **修复**：落盘 `coverage_sim.txt`（或更正路径），并在 Section 5.8 加一句指向 Section 6 的 `seed_plan` 替换说明。

### 通过项

- **检查 1（区间与遗忘数学）**：`gsm_terms` + `t_ci` 与 `gap_reading()` 数值完全一致；`F`、`cs_terms`、`READINGS` 的符号（`F = 100*(base - arm)`、`f_C_forget = (F_B - F_C)/(F_B - F_A)`、`r_D_forget = (F_D - F_A)/(F_B - F_A)`）、轴向与 `1/5` 权重完全正确并与 `forgetting()` 吻合；`ratio_t_ci` 线性展开无误；`seed_plan` 仅对 `v_seed` 按 `n_gate/n` 缩放并用 Welch-Satterthwaite `t` 分位数，逻辑正确（仅见第 4 条 `v==0` nit）。
- **检查 2（非主臂隔离与敏感性带）**：除第 1 条主臂解析率 `KeyError` 外，非主臂 `graft_e`/`graft_s` 无法作废或翻转主裁决，`E` 作废时跳过 `a_CE`/`f_E` 不会触发 `KeyError`；`A_tuned`/`B_tuned` 作废仅在 `magnitude_supported` 时降级为 `magnitude_supported_equal_aux_only`；敏感性阈值与 prereg 一致。
- **检查 3（`graft_grid` 与 `extend`）**：通过。全组合验证下恒含 `{b_s/2, b_s, 2 b_s}` 并覆盖 `[min/2, max*2]` 内 2 倍格点；`2.0**k` 与 `extend(..., 2.0)` 无浮点误差，`f"{lr:g}"` 零碰撞零精度损失，runner 与 readout 共用同一函数。
- **检查 4（`queue_runner.py` `phase2` 与 `readout`）**：通过。C/D 触边或全发散时在跑种子前退出码 7；仅对完成搜索的臂与去重后的 `tuned` cells 补跑 `range(1, n)`；`phase2`、`readout`、`full` 统一通过 `gate_seed_plan(g)["n_seeds"]` 计算种子数（兼容旧 `gate.json`）。
