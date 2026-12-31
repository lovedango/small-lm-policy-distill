# 甲乙交接与小试 Go/No-Go 门控清单（对齐 V2 方案）

> 每次跨阶段交接前，甲乙双方共同核对以下打勾项，并把通过记录附在 PR 描述中。

## 阶段 0：开工契约核对
- [x] 甲提交 `data/samples/sample_12.jsonl` 12 道样题及模板隔离生成器 `src/data/generate_synth.py`。
- [x] 甲提交 `src/eval/score.py` 及 6 类对抗单元测试（`tests/test_score.py`），`pytest` 100% 通过。
- [x] 乙提交师生词表校验脚本 `src/train/verify_vocab.py`（本机 `--mock` 已通过；上云端 L40S 后执行真模型 `Qwen2.5-7B-Instruct` vs `Qwen2.5-1.5B-Instruct` 复验）。
- [x] 乙提交分块 KL 核心 `src/train/losses.py` 与端到端冒烟入口 `src/train/smoke_distill.py`（本机 `--mock` 已完整串通 `采样 → 教师打分 → 分块 KL 更新 → 导出 predictions.jsonl & cost.csv → score.py 验收`）。
- [x] 搭建一键安全同步云端脚本（`scripts/sync_github.py` / `sync_to_github.bat`）与 GitHub Actions CI（`.github/workflows/ci.yml`）。

## 阶段 1：小试校准（64–128 题）定量 Go/No-Go 门控
- [x] 已完成公开基准加载器 `src/data/load_public.py`（SVAMP / GSM8K + 256 题公开 `bad_prefix` 构造）。
- [x] 已完成小试自动门控脚本 `src/eval/pilot_audit.py` 与配对统计检验 `src/eval/stats.py`（McNemar + 10,000 次按种子与题目交叉配对 bootstrap）。
- [x] 已完成阶段 1 离线采样器 `src/train/generate_trajectories.py`、五路线蒸馏主程序 `src/train/run_distill.py` 及云端实操手册 `docs/CLOUD_RUNBOOK.md`。
- [ ] **教师能力**（上云端 L40S 实跑）：合成小试题 `Final-Acc >= 85%`，截断率 `<= 3%`。
- [ ] **学生区分度**（上云端 L40S 实跑）：初始学生 `Final-Acc` 落在 **25%–65%**，截断率不高于 5%。
- [ ] **输出长度**（三状态小试）：教师和学生分别核对全部 192 条及无前缀 64 条，最近秩 P95 均不超过 240 token。缺失或非法长度不可放行。
- [ ] **教师错误前缀行为审计**（上云端 L40S 实跑）：64 题 `bad_prefix` 下，教师 `Final-Acc >= 70%`，显式纠错并答对的比例至少 50% 且不低于隐式重算答对比例，`Error-Prop <= 20%`，截断率不高于 5%。
- [ ] **评分器人工抽检**：30 题人工抽检与 `score.py` 自动判定一致率 `>= 98%`。
- [ ] **显存与预算闭环**：C 组在线流程连续 10 步无 OOM，另通过 C 组和 RLVR 压测，各记录峰值显存均大于 0 且不超过 42 GiB，`cost.csv` 6 个核心指标齐全。

## 阶段 2：数据与配置冻结（看正式测试集前必做）
- [x] 甲已按固定种子 `42` 生成并冻结正式合成题库 `data/frozen/synth_v3/` 及 SHA-256 清单 `data/frozen/synth_v3/manifest.json`。
- [x] 已完成第二阶段无 Critic 短程 RLVR 模块 `src/rlvr/run_rlvr.py`（Dr. GRPO / REINFORCE++ + 错题转对/遗忘分桶）。
- [x] 已完成论文一键出表 `src/eval/build_paper_tables.py`（Markdown + IEEE LaTeX）与出图 `src/eval/plot_paper_figures.py`（300 DPI PNG + 矢量 PDF）。
- [ ] 双方在小试 Go 后冻结 `configs/base.yaml` 中的 `target_supervised_tokens`、`max_new_tokens_*`、`prefix_mode` 与 3 个预注册种子（`42, 123, 2026`）。

## 每次 `git push` 前强制动作
- [ ] 运行 `python scripts/check_repo.py`，显示 `[PASS]` 后再推送至 GitHub。
