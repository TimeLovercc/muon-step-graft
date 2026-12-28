**NOT-READY**

以下为对 `git diff 9cb17b3 HEAD -- scripts prereg`（cycle 4）的只读核查结果。`run_dir` 命名一致性、`negative()` 的配对差与遗忘符号（`F = 100*(base - arm)`、`F_B - F_A`）、最终版 `1220ec4` `gate.json` 的键兼容以及 phase-1 行为无改动均已核实通过；但存在 3 处 P0 缺陷和 3 处文档/边界问题：

1. **P0 bug：C 搜索全部发散且 tuned cells 不同时，`full()` 触发 `TypeError` 崩溃**
   - 位置：[readout.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L511-L520)（`cells["C_at_B_tuned_aux"] = c_tuned_cell(g, picks["graft_c"][0])`；`run_dir(out, arm, lr, aux, s)` 在第 119 行执行 `f"{lr:g}"`）。
   - 问题：当 `graft_c` 所有 sweep 运行均发散时，`picks["graft_c"][0]` 为 `None`；第 509 行已跳过 `None`，但第 513 行无条件写入 `("graft_c", None, aux)`，导致第 520 行在 `if void["primary"]:` 提前返回 `inconclusive` 之前抛出 `TypeError`。
   - 修复：第 513 行改为 `if picks["graft_c"][0] is not None: cells["C_at_B_tuned_aux"] = c_tuned_cell(g, picks["graft_c"][0])`。

2. **P0 bug：`A_tuned != A_eq` 且 `B_tuned` aux 等于 `AUX_MAIN` 时，`phase2` 重复调度 `graft_c` 任务并引发多卡竞态**
   - 位置：[queue_runner.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/queue_runner.py#L518-L528)（`c_tuned = [c_tuned_cell(...)] if tuned and complete["graft_c"] else []` 与 `settle(...)`）及 [queue_runner.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/queue_runner.py#L203-L217)。
   - 问题：此时 `C_at_B_tuned_aux` 与 `graft_c` 主单元相同，`settle()` 为 `s in range(1, n)` 生成两个完全相同的 `job["name"]` 进入 `pending`。`run_wave()` 仅在入口检查一次 `j["done"]`；多卡并发（例如恢复运行或前序臂提前发散）时会同时启动两个相同任务，`launch()` 覆盖 `self.running[name]` 与 `ledger["running"][name]`，两进程竞争同一目录并在结束时触发孤儿进程 `Halt(12)`；单卡也会重复启动无用 shim。
   - 修复：第 519 行增加 `and g["cells"]["B_tuned"][2] != AUX_MAIN`，并在 `settle()` 中按 `(arm, lr, aux, seed)` 去重（如 `dict.fromkeys(plan())`）。

3. **P0 bug：两臂均选 `AUX_MAIN` 时，`negative()` 的配对差置信区间输出 `NaN`**
   - 位置：[readout.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L470-L475)（`"gap_reduction_equal_minus_tuned": ("gsm", {"A_eq": 1, "B_eq": -1, "A_tuned": -1, "B_tuned": 1})`）与 [readout.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L348-L350)（`df = v ** 2 / sum(x ** 2 / d for x, d in terms)`）。
   - 问题：当 `A_tuned == A_eq` 且 `B_tuned == B_eq`（在 `NO_GAP`/`REVERSED`/`UNDERPOWERED_*` 中常见），`Z` 恒为 0，`v == 0`，导致 `0.0 / 0.0 -> nan`，向 `gate_negative_report.json` 写入非标准 JSON `ci95: [NaN, NaN]`。
   - 修复：在 `t_half()` 中计算 `df` 前加 `if v == 0: return 0.0`。

4. **P1 mismatch：`negative()` 未拦截旧版 `1220ec4` 中间态 `gate.json`（`extension_needed: true`）**
   - 位置：[readout.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L460-L462)（仅断言 `g["cause"]`）。
   - 问题：`1220ec4` 在 3-seed 且 `eq["pass"]`、`tuned` underpowered（gap > 0）时会同时写出 `cause: "TUNED_AUX_ONLY_FAIL"` 与 `extension_needed: true`；若扩展前遇 `CAP_STOP`，`negative()` 会把非最终门控当最终失败处理。
   - 修复：检查 `assert not g.get("extension_needed", False)`（或统一要求 `gate.json` 含 `extension_needed` 并断言其为 `False`）。

5. **P1 mismatch：prereg 与 docstring 中 `tuned` 分组未列 `C_at_B_tuned_aux`**
   - 位置：[stage1_prereg.md](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L211) 与 [readout.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L50) 写 `tuned {A_tuned, B_tuned}`，但 [readout.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L487) 将 `"C_at_B_tuned_aux"` 归入 `"tuned"`；[stage1_prereg.md](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/prereg/stage1_prereg.md#L249) 写 `+ n runs of C_at_B_tuned_aux when the tuned cells differ`（当 `B_tuned` aux 等于 `AUX_MAIN` 时实为 0）。
   - 修复：同步补全 `C_at_B_tuned_aux` 到 `tuned` 分组，并注明仅在 `B_tuned` aux 异于 `AUX_MAIN` 时新增 `n` 次运行。

6. **P2 nit：`readout.py` 模块 docstring 残留旧式且 `negative` 段落插在 `full` 中间**
   - 位置：[readout.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L42) 仍写 `f_C_tuned = (C - B_tuned)/(A_tuned - B_tuned)`，且 [readout.py](file:///home/zzg5107/orca/workspaces/muon_step_graft/phase2-rev/scripts/readout.py#L65-L67) 的 `negative` 说明插在 `full` 的 `Norm-allocation sub-verdict` 之前。
   - 修复：第 42 行改为 `C_at_B_tuned_aux`，并将 `negative` 说明移至 `full` 段末（`Sensitivity` 之后）。
