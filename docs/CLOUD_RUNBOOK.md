# 云端 Linux 48GB GPU（L40S）阶段 1 实操手册（乙专用）

> 按顺序复制粘贴执行即可，无需手动修改 Python 代码。所有大权重与原始预测均输出到 `outputs/`（已被 `.gitignore` 忽略，不会污染 GitHub 公开库）。

---

## Step 1：拉取仓库与配置 GPU 环境

```bash
git clone https://github.com/lovedango/small-lm-policy-distill.git
cd small-lm-policy-distill

# 建议使用 Python 3.10–3.12 虚拟环境
pip install -r requirements.txt
pip install torch transformers datasets peft accelerate trl

# 配置 HuggingFace Token（如需镜像可加 HF_ENDPOINT=https://hf-mirror.com）
cp .env.example .env
# 用 nano .env 填入你的 HF_TOKEN（绝不提交 .env！）
```

---

## Step 2：词表与聊天模板一致性硬校验（必过）

```bash
python -m src.train.verify_vocab \
  --teacher Qwen/Qwen2.5-7B-Instruct \
  --student Qwen/Qwen2.5-1.5B-Instruct \
  --out results/tables/vocab_audit_qwen25.json
```
确认输出 `"passed": true` 后再继续。

---

## Step 3：小试校准（64 题 `pilot.jsonl`）与 Go/No-Go 门控

```bash
# 1. 下载公开基准到 data/raw/public/（不进 Git）
python -m src.data.load_public --benchmark all --out-dir data/raw/public --n-bad-prefix 256 --seed 42

# 2. 用小试 64 题分别测教师与初始学生（或调用 smoke_distill --mode hf 测 C 组 10 步显存峰值）
python -m src.train.smoke_distill \
  --mode hf \
  --config configs/base.yaml \
  --dataset data/frozen/synth_v2/pilot.jsonl \
  --out-dir outputs/pilot_smoke_hf \
  --seed 42

# 3. 将教师和初始学生对 pilot.jsonl 的预测交给甲的自动门控审计脚本
python -m src.eval.pilot_audit \
  --dataset data/frozen/synth_v2/pilot.jsonl \
  --teacher-preds outputs/pilot_teacher/predictions.jsonl \
  --student-preds outputs/pilot_student/predictions.jsonl \
  --peak-vram-gb 32.0 \
  --out-md results/tables/pilot_gonogo_report.md \
  --out-json results/tables/pilot_gonogo_report.json
```

> **只有看到 `GO` 结论后**，才冻结 `configs/base.yaml` 中的 `target_supervised_tokens` 并进入 Step 4。

---

## Step 4：离线轨迹采样（A / SFT / B / B_div）

```bash
# A 组（教师离线 1 条）与 SFT（仅保留最终答案正确的教师轨迹）
python -m src.train.generate_trajectories --mode hf --config configs/base.yaml \
  --group A --num-samples 1 --dataset data/frozen/synth_v2/train.jsonl \
  --out outputs/trajectories/traj_A_s42.jsonl --seed 42

python -m src.train.generate_trajectories --mode hf --config configs/base.yaml \
  --group SFT --num-samples 1 --filter-correct --dataset data/frozen/synth_v2/train.jsonl \
  --out outputs/trajectories/traj_SFT_s42.jsonl --seed 42

# B 组（冻结初始学生离线 1 条）与 B_div 组（冻结初始学生离线 4 条，对齐 C 组多样性）
python -m src.train.generate_trajectories --mode hf --config configs/base.yaml \
  --group B --num-samples 1 --dataset data/frozen/synth_v2/train.jsonl \
  --out outputs/trajectories/traj_B_s42.jsonl --seed 42

python -m src.train.generate_trajectories --mode hf --config configs/base.yaml \
  --group B_div --num-samples 4 --dataset data/frozen/synth_v2/train.jsonl \
  --out outputs/trajectories/traj_Bdiv_s42.jsonl --seed 42
```

---

## Step 5：第一阶段 5 路线等预算蒸馏（3 种子：`42, 123, 2026`）

以种子 `42` 为例（其余种子替换 `--seed 123`、`--seed 2026`；散度消融替换 `--loss-type reverse_kl` 或 `jsd`）：

```bash
TARGET_TOKENS=150000  # 按 Step 3 小试冻结值填写

for GROUP in SFT A B B_div; do
  TRAJ="outputs/trajectories/traj_${GROUP/B_div/Bdiv}_s42.jsonl"
  python -m src.train.run_distill --mode hf --config configs/base.yaml \
    --group "$GROUP" --loss-type forward_kl \
    --train-dataset data/frozen/synth_v2/train.jsonl \
    --eval-dataset data/frozen/synth_v2/test.jsonl \
    --trajectories "$TRAJ" \
    --target-sup-tokens "$TARGET_TOKENS" \
    --out-dir "outputs/s1_${GROUP}_fkl_s42" \
    --seed 42
done

# C 组（在线学生周期刷新，无需 --trajectories）
python -m src.train.run_distill --mode hf --config configs/base.yaml \
  --group C --loss-type forward_kl \
  --train-dataset data/frozen/synth_v2/train.jsonl \
  --eval-dataset data/frozen/synth_v2/test.jsonl \
  --target-sup-tokens "$TARGET_TOKENS" \
  --refresh-interval-steps 16 \
  --out-dir outputs/s1_C_fkl_s42 \
  --seed 42
```

---

## Step 6：评分汇总并安全回传 GitHub（关机前必做）

```bash
# 1. 对任意运行跑三层无偏评分
python -m src.eval.score \
  --dataset data/frozen/synth_v2/test.jsonl \
  --predictions outputs/s1_B_div_fkl_s42/predictions.jsonl \
  --out-summary results/tables/s1_B_div_fkl_s42_summary.json

# 2. 复制不可变 run.yaml 到 configs/runs/ 并运行一键安全同步
mkdir -p configs/runs
cp outputs/s1_*_s42/run.yaml configs/runs/ 2>/dev/null || true
python scripts/sync_github.py -m "exp(s1): upload seed 42 run configs and summary tables"
```

> 关机释放 GPU 前，别忘了把 `outputs/` 下的 LoRA 权重与 `predictions.jsonl` 备份到网盘或 HuggingFace Hub！

---

## Step 7：第二阶段短程 RLVR（无 Critic Dr. GRPO，模板族隔离）

从初始学生 `U` 及第一阶段各终点（`SFT / A / B / B_div / C`）出发，在同一模板族隔离题库 `rlvr_train.jsonl` 与相同 rollout 预算下运行：

```bash
# U 直接 RLVR 基线（不加载第一阶段 adapter）
python -m src.rlvr.run_rlvr --mode hf \
  --config configs/rlvr_drgrpo_template.yaml \
  --base-config configs/base.yaml \
  --algorithm dr_grpo --init-group U \
  --rlvr-dataset data/frozen/synth_v2/rlvr_train.jsonl \
  --eval-dataset data/frozen/synth_v2/test.jsonl \
  --out-dir outputs/s2_U_drgrpo_s42 --seed 42

# 从第一阶段各蒸馏终点出发（以 B_div 为例，其余替换 GROUP）
for GROUP in SFT A B B_div C; do
  python -m src.rlvr.run_rlvr --mode hf \
    --config configs/rlvr_drgrpo_template.yaml \
    --base-config configs/base.yaml \
    --algorithm dr_grpo --init-group "$GROUP" \
    --init-adapter "outputs/s1_${GROUP}_fkl_s42/adapter" \
    --rlvr-dataset data/frozen/synth_v2/rlvr_train.jsonl \
    --eval-dataset data/frozen/synth_v2/test.jsonl \
    --out-dir "outputs/s2_${GROUP}_drgrpo_s42" --seed 42
done
```

---

## Step 8：一键生成 IEEE 论文主表（Markdown + LaTeX）与 300 DPI 高清配图

将各组 3 种子的 `scored.jsonl`、`cost.csv` 和 `plasticity.json` 路径写入 `results/tables/runs_manifest.json` 后运行：

```bash
# 1. 一键生成 Table II (Markdown + IEEE LaTeX)、配对统计表、Table III 与 plot_data.json
python -m src.eval.build_paper_tables \
  --manifest results/tables/runs_manifest.json \
  --out-dir results/tables

# 2. 一键绘制 Fig. 2（错误前缀三层指标分解）与 Fig. 3（RLVR 可塑性 + 单卡 Pareto 前沿）
python -m src.eval.plot_paper_figures \
  --plot-data results/tables/plot_data.json \
  --out-dir results/figures

# 3. 一键安全同步论文表格与图表回 GitHub
python scripts/sync_github.py -m "exp(paper): generate IEEE tables and 300-DPI figures"
```
