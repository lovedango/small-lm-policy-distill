# 科研代码与 GitHub 公开仓库规范手册（非科班友好·轻量防呆版）

> 本手册专为 **《小模型策略蒸馏与短程 RLVR》** 课题组（甲：数据与评测；乙：训练与算力）制定，面向**从第一天起即设为公开（Public）的 GitHub 仓库**与后续 **IEEE 会议论文复现**。

---

## 一、公开仓库（Public）必须死守的 5 条红线

因为仓库从第一天就是 **Public（全世界任何人可见）**，只要曾经 `git push` 过一次，哪怕后来删除，Git 历史记录里依然留底。请务必守住以下 5 条底线：

| 红线 | ❌ 绝对禁止的做法 | ✅ 正确做法 | 仓库已内置的防呆保护 |
| :--- | :--- | :--- | :--- |
| **1. 严禁上传任何密钥** | 把 HuggingFace Token (`hf_...`)、API Key、算力平台密码写进 `.py` 或 `.yaml` | 统一放进本机 `.env` 文件，代码用 `os.getenv("HF_TOKEN")` 读取；只提交脱敏模板 `.env.example` | `.gitignore` 已忽略 `.env`；`check_repo.py` 推送前自动扫描泄露 |
| **2. 严禁上传大模型权重与超大文件** | 把几 GB 的 `.safetensors`/`.pt`/`.bin` 权重或几百 MB 原始日志直接 `git add .` | 权重、原始预测、中间轨迹一律保存在 `outputs/` 或 `checkpoints/`，需要公开权重时传 **HuggingFace Hub**，GitHub 只放代码、YAML 配置和小体积汇总表（单文件 ≤ 5 MB） | `.gitignore` 已屏蔽所有权重后缀与 `outputs/`；`check_repo.py` 拦截 >5 MB 文件 |
| **3. 严禁写死个人电脑路径** | 代码里写 `C:\Users\张三\Desktop\train.jsonl` | 一律使用相对于仓库根目录的相对路径（如 `data/frozen/test.jsonl`）或从 `configs/*.yaml` 读入，并用 `pathlib.Path` 拼接 | `check_repo.py` 自动拦截 `src/` 和 `configs/` 里的本机绝对路径 |
| **4. 严禁公开私人账单与敏感笔记** | 把云平台账号、人民币充值截图、个人吐槽草稿传到 GitHub | 公开仓库的 `results/cost.csv` 只记录客观算力指标（`gpu_seconds`、`gen_tokens`、`sup_tokens`、`peak_vram_gb`）；私人费用台账放进本地 `local_notes/` | `.gitignore` 已屏蔽 `local_notes/` |
| **5. 严禁静默覆盖已冻结数据** | 发现 bug 后直接把 `data/frozen/test.jsonl` 覆盖掉且不留记录 | 每次冻结题库后运行 `scripts/make_manifest.py` 生成 SHA-256 指纹；若必须修正，新建版本目录（如 `v2_1/`）并在交接清单登记 | 提供一键指纹工具 `scripts/make_manifest.py` |

---

## 二、目录分工：如何让甲乙几乎不遇到 Git 冲突？

按文件夹划定主要负责区，减少两人修改同一文件的概率：

```text
small-lm-policy-distill/
├── src/
│   ├── data/          ← 【甲专属】合成算术题生成器、SVAMP/GSM8K 读取脚本
│   ├── eval/          ← 【甲专属】score.py 三层评分器、McNemar/Bootstrap 统计脚本
│   ├── train/         ← 【乙专属】SFT / A / B / B_div / C 策略蒸馏训练与分块 KL
│   ├── rlvr/          ← 【乙专属】第二阶段 Dr. GRPO / REINFORCE++ 短程 RLVR
│   └── common/        ← 【公共契约区】随机种子、UTF-8 读写、甲乙字段定义（改动须两人沟通）
├── data/
│   ├── samples/       ← 【甲主责】12 道手算样题与格式示范（可进 Git）
│   ├── frozen/        ← 【甲主责】冻结数据集 SHA-256 清单与轻量题库（单文件 ≤ 5MB）
│   └── raw/           ← 【本地缓存，不进 Git】下载的原始公开数据集
├── configs/           ← 【乙主责，甲复核】base.yaml 与每次实验的不可变 run.yaml
├── tests/             ← 【甲主责，共用】pytest 单元测试（含 score.py 6 类对抗单测）
├── results/
│   ├── tables/        ← 【共用】最终论文汇总 CSV/Markdown 表格（进 Git）
│   └── figures/       ← 【共用】最终论文配图（进 Git）
├── scripts/           ← 【共用】check_repo.py 推送体检器、make_manifest.py 指纹器
└── outputs/           ← 【本地/云端产出，不进 Git】LoRA 权重、原始预测 predictions.jsonl、训练日志
```

---

## 三、Python 写作极简 8 条军规

1. **命名说人话，全英文小写加下划线（`snake_case`）**：文件/函数/变量用 `lower_snake_case`，常量用 `UPPER_CASE`，类用 `PascalCase`。
2. **代码里不写死超参数**：学习率、温度、KL 权重、最大长度、种子、模型名全部进 `configs/*.yaml`。
3. **文件读写统一用 `pathlib.Path` + `encoding="utf-8"`**：直接调用 `src/common/io_utils.py`。
4. **任何带随机性的脚本必须接 `--seed` 并调用 `set_seed(seed)`**。
5. **一个脚本只干一件事**：正式流程全部用纯 `.py` 脚本 + `if __name__ == "__main__":`，避免用零散 Notebook 跑正式实验。
6. **每个函数写 1 句清晰 Docstring**，说明输入与输出。
7. **用 `ruff` 自动整理格式**：
   ```bash
   ruff check --fix src scripts tests
   ruff format src scripts tests
   ```
8. **核心模块配 `pytest` 单元测试**（尤其是 `score.py` 的 6 类对抗用例）。

---

## 四、实验运行 ID 与文件命名契约

统一 `run_id` 格式：

```text
{stage}_{group}_{loss}_{dataset}_s{seed}_{YYYYMMDD}
```

示例：`s1_Bdiv_fkl_synth_s42_20261221`、`s2_Bdiv_drgrpo_synth_s42_20261225`。
云端以各任务目录内的 run.yaml 为准。需要导出时，使用 --export-config-dir 将配置写入 `configs/runs/<run_id>.yaml`（含 `git_commit_sha` 与 `dataset_manifest_sha256`），将算力开销追加至 `results/tables/cost_ledger.csv`。

---

## 五、极简 GitHub 协作 4 步法

- `main` 永远保持稳定可跑；甲在 `jia/...` 分支开发，乙在 `yi/...` 分支开发，通过 GitHub PR 合入 `main`。
- 每天固定 4 步：
  ```bash
  git checkout main && git pull origin main
  git checkout -b jia/my-task
  python scripts/check_repo.py          # 必须显示 [PASS]
  git add src/eval tests
  git commit -m "feat(eval): add 3-layer scorer and adversarial tests"
  git push -u origin jia/my-task
  ```
- Commit 前缀统一使用：`feat:`（新功能）、`fix:`（修 Bug）、`exp:`（实验配置/结果）、`docs:`（文档）、`chore:`（工程杂项）。

---

## 六、本地电脑 ↔ 云端 Linux GPU 同步规范

1. 代码只通过 GitHub 同步，不在算力机私自魔改不提交。
2. 合成数据通过固定种子脚本在云端复现并用 `manifest.json` 校验 SHA-256；大权重与原始预测放 `outputs/`，不推 GitHub。
3. 释放算力机前按云端手册下载备份并核对 SHA-256。只在开发机复核后发布脱敏配置、算力台账和汇总表。
