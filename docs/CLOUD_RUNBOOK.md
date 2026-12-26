# 云端 Linux 48GB GPU（L40S）全流程实操手册（V2.1 加固版）

> 已根据 5 路多 Agent 预演审计全部加固：杜绝 OOM、词表维度报错、配置覆盖、漏计离线算力与断链。
> 按顺序复制粘贴即可跑通全套 3 种子实验（48GB L40S 预计总计 **30–43 卡时**，完全控制在百元预算内）。

---

## Step 1：拉取仓库、保护预装 CUDA 环境与配置认证

```bash
set -euo pipefail
git clone https://github.com/lovedango/small-lm-policy-distill.git
cd small-lm-policy-distill

# 1. 先检查云镜像预装的 CUDA PyTorch（切勿裸跑 pip install torch 覆盖 CUDA！）
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# 2. 安装锁定版本的轻依赖与 HuggingFace 训练库（不含未使用的 trl）
pip install -r requirements.txt
pip install "transformers>=4.45.0,<5.0.0" "datasets>=3.0.0" "peft>=0.13.0" "accelerate>=0.34.0" hf_transfer

# 3. 配置 HuggingFace Token 与国内镜像（.env 已被 .gitignore 屏蔽，且 src/__init__.py 自动加载）
cp .env.example .env
# 用 nano .env 填入 HF_TOKEN（国内机器可取消注释 HF_ENDPOINT=https://hf-mirror.com）
set -a && source .env && set +a

# 4. 配置云端容器 Git 提交身份（确保 Step 6/8 能一键同步回 GitHub）
git config user.name "lovedango"
git config user.email "200917707+lovedango@users.noreply.github.com"
# 如需推送回 GitHub，请提前配置 gh auth login 或 SSH key / PAT
```

---

## Step 2：词表 + `lm_head` 维度一致性硬校验（必过）

`Qwen2.5-7B-Instruct`（`lm_head=152,064`）与 `Qwen2.5-1.5B-Instruct`（`lm_head=151,936`）共享 `151,665` 有效词表；代码已自动切片至 `151,665`：

```bash
python -m src.train.verify_vocab \
  --teacher Qwen/Qwen2.5-7B-Instruct \
  --student Qwen/Qwen2.5-1.5B-Instruct \
  --out results/tables/vocab_audit_qwen25.json
```
确认输出 `"passed": true` 后继续。

---

## Step 3：小试校准（优先测 `synth_v3` 防天花板）与 Go/No-Go 门控

```bash
DATA_DIR="data/frozen/synth_v3"   # 默认用 4-6 步状态链防 1.5B 天花板；若过难可切回 synth_v2

# 1. 下载公开基准（GSM8K 1,319 + SVAMP 1,000 + 配对 256 题 GSM8K prefix）到 data/raw/public/
python -m src.data.load_public --benchmark all --svamp-split "train+test" \
  --out-dir data/raw/public --n-bad-prefix 256 --seed 42

# 2. 独立高速评测：分别跑教师 (T) 与初始学生 (U) 在 64 题 pilot.jsonl 上的预测
python -m src.eval.run_eval --mode hf --config configs/base.yaml \
  --role teacher --group T --dataset "${DATA_DIR}/pilot.jsonl" \
  --out-dir outputs/pilot_teacher

python -m src.eval.run_eval --mode hf --config configs/base.yaml \
  --role student --group U --dataset "${DATA_DIR}/pilot.jsonl" \
  --out-dir outputs/pilot_student

# 3. 10 步最坏显存压力测试（C 组 + JSD + 320 token + 真隐藏态分块 KL）
python -m src.train.smoke_distill --mode hf --config configs/base.yaml \
  --loss-type jsd --steps 10 --batch-size 4 --max-new-tokens 320 \
  --dataset "${DATA_DIR}/pilot.jsonl" --out-dir outputs/pilot_smoke_hf --seed 42

# 4. 自动 Go/No-Go 门控审计（直接读取真实测得的 peak_vram_gb！）
python -m src.eval.pilot_audit \
  --dataset "${DATA_DIR}/pilot.jsonl" \
  --teacher-preds outputs/pilot_teacher/predictions.jsonl \
  --student-preds outputs/pilot_student/predictions.jsonl \
  --smoke-cost-csv outputs/pilot_smoke_hf/cost.csv \
  --out-md results/tables/pilot_gonogo_report.md \
  --out-json results/tables/pilot_gonogo_report.json
```

> **只有看到 `GO` 结论后**，才冻结 `configs/base.yaml` 中的 `prefix_mode` 和 `target_supervised_tokens` 并进入 Step 4。

---

## Step 4：评测基线 `U`/`T` + 离线轨迹采样（SFT 零 GPU 成本 CPU 过滤）

```bash
DATA_DIR="data/frozen/synth_v3"

# 1. 评测基线初始学生 U 与冻结教师 T 在正式 test.jsonl 上的基准表现（作为 Stage-2 U 起点与论文对照）
python -m src.eval.run_eval --mode hf --config configs/base.yaml \
  --role student --group U --dataset "${DATA_DIR}/test.jsonl" \
  --out-dir outputs/eval_U_test --export-config-dir configs/runs

python -m src.eval.run_eval --mode hf --config configs/base.yaml \
  --role teacher --group T --dataset "${DATA_DIR}/test.jsonl" \
  --out-dir outputs/eval_T_test --export-config-dir configs/runs

# 2. 为 3 个预注册种子生成离线轨迹（A 用 7B 采 1 次 -> SFT 直接在 CPU 0.1 秒从 A 过滤，不重复跑 7B！）
for SEED in 42 123 2026; do
  python -m src.train.generate_trajectories --mode hf --config configs/base.yaml \
    --group A --num-samples 1 --dataset "${DATA_DIR}/train.jsonl" \
    --out "outputs/trajectories/traj_A_s${SEED}.jsonl" --seed "${SEED}"

  python -m src.train.generate_trajectories --group SFT \
    --filter-from "outputs/trajectories/traj_A_s${SEED}.jsonl" \
    --out "outputs/trajectories/traj_SFT_s${SEED}.jsonl"

  python -m src.train.generate_trajectories --mode hf --config configs/base.yaml \
    --group B --num-samples 1 --dataset "${DATA_DIR}/train.jsonl" \
    --out "outputs/trajectories/traj_B_s${SEED}.jsonl" --seed "${SEED}"

  python -m src.train.generate_trajectories --mode hf --config configs/base.yaml \
    --group B_div --num-samples 4 --dataset "${DATA_DIR}/train.jsonl" \
    --out "outputs/trajectories/traj_Bdiv_s${SEED}.jsonl" --seed "${SEED}"
done
```

---

## Step 5：第一阶段 5 路线等预算蒸馏（3 种子：`42, 123, 2026`）

```bash
DATA_DIR="data/frozen/synth_v3"
TARGET_TOKENS=150000  # 按 Step 3 小试冻结值填写

for SEED in 42 123 2026; do
  for GROUP in SFT A B B_div; do
    TRAJ_TAG="${GROUP/B_div/Bdiv}"
    python -m src.train.run_distill --mode hf --config configs/base.yaml \
      --group "${GROUP}" --loss-type forward_kl \
      --train-dataset "${DATA_DIR}/train.jsonl" \
      --eval-dataset "${DATA_DIR}/test.jsonl" \
      --trajectories "outputs/trajectories/traj_${TRAJ_TAG}_s${SEED}.jsonl" \
      --target-sup-tokens "${TARGET_TOKENS}" \
      --export-config-dir configs/runs \
      --out-dir "outputs/s1_${GROUP}_fkl_s${SEED}" \
      --seed "${SEED}"
  done

  # C 组：真正每 16 步周期刷新 64 条轨迹，自动记录完整审计日志与 scored.jsonl
  python -m src.train.run_distill --mode hf --config configs/base.yaml \
    --group C --loss-type forward_kl \
    --train-dataset "${DATA_DIR}/train.jsonl" \
    --eval-dataset "${DATA_DIR}/test.jsonl" \
    --target-sup-tokens "${TARGET_TOKENS}" \
    --refresh-interval-steps 16 \
    --export-config-dir configs/runs \
    --out-dir "outputs/s1_C_fkl_s${SEED}" \
    --seed "${SEED}"
done
```

*(散度消融只需把 `--loss-type forward_kl` 改为 `reverse_kl` 或 `jsd`，输出到 `outputs/s1_B_div_rkl_s42` 等目录。)*

---

## Step 6：公开基准外推评测（SVAMP 1,000 + GSM8K 1,319 + 公开错前缀 256×3）

```bash
for PUB in gsm8k_test svamp_test gsm8k_bad_prefix; do
  python -m src.eval.run_eval --mode hf --config configs/base.yaml \
    --role student --group U --dataset "data/raw/public/${PUB}.jsonl" \
    --out-dir "outputs/eval_U_${PUB}"

  for GROUP in SFT A B B_div C; do
    python -m src.eval.run_eval --mode hf --config configs/base.yaml \
      --role student --group "${GROUP}" \
      --adapter-dir "outputs/s1_${GROUP}_fkl_s42/adapter" \
      --dataset "data/raw/public/${PUB}.jsonl" \
      --out-dir "outputs/eval_s1_${GROUP}_${PUB}_s42"
  done
done
```

---

## Step 7：第二阶段短程 RLVR（无 Critic Dr. GRPO，微批防 OOM ~10–13 GiB）

```bash
DATA_DIR="data/frozen/synth_v3"

for SEED in 42 123 2026; do
  # U 直接 RLVR 基线（传入 Stage-1 U 的预测文件以自动产出 plasticity.json）
  python -m src.rlvr.run_rlvr --mode hf \
    --config configs/rlvr_drgrpo_template.yaml \
    --base-config configs/base.yaml \
    --algorithm dr_grpo --init-group U \
    --pre-predictions outputs/eval_U_test/predictions.jsonl \
    --rlvr-dataset "${DATA_DIR}/rlvr_train.jsonl" \
    --eval-dataset "${DATA_DIR}/test.jsonl" \
    --export-config-dir configs/runs \
    --out-dir "outputs/s2_U_drgrpo_s${SEED}" --seed "${SEED}"

  # 从第一阶段各蒸馏终点续训（自包含 LoRA adapter，自动输出 scored.jsonl + plasticity.json + run.yaml）
  for GROUP in SFT A B B_div C; do
    python -m src.rlvr.run_rlvr --mode hf \
      --config configs/rlvr_drgrpo_template.yaml \
      --base-config configs/base.yaml \
      --algorithm dr_grpo --init-group "${GROUP}" \
      --init-adapter "outputs/s1_${GROUP}_fkl_s${SEED}/adapter" \
      --pre-predictions "outputs/s1_${GROUP}_fkl_s${SEED}/predictions.jsonl" \
      --rlvr-dataset "${DATA_DIR}/rlvr_train.jsonl" \
      --eval-dataset "${DATA_DIR}/test.jsonl" \
      --export-config-dir configs/runs \
      --out-dir "outputs/s2_${GROUP}_drgrpo_s${SEED}" --seed "${SEED}"
  done
done
```

---

## Step 8：自动汇总 Manifest、成本台账、IEEE 论文主表与 300 DPI 高清配图并回传 GitHub

```bash
# 1. 自动扫描 outputs/ 生成 runs_manifest.json 与 cost_ledger.csv（零手工填路径）
python scripts/build_runs_manifest.py --outputs-dir outputs --eval-stem test --out results/tables/runs_manifest.json
python scripts/aggregate_cost_ledger.py --outputs-dir outputs --out results/tables/cost_ledger.csv

# 2. 一键生成 Table II（含 ID/OOD 分层与 Holm-Bonferroni 配对检验）、Table III（RLVR）与 plot_data.json
python -m src.eval.build_paper_tables \
  --manifest results/tables/runs_manifest.json \
  --out-dir results/tables

# 3. 一键绘制 Fig. 2 与 Fig. 3（300 DPI PNG + 矢量 PDF）
python -m src.eval.plot_paper_figures \
  --plot-data results/tables/plot_data.json \
  --out-dir results/figures

# 4. 一键安全同步配置、台账、表格与高清配图回 GitHub
python scripts/sync_github.py -m "exp(paper): upload configs, cost ledger, IEEE tables, and 300-DPI figures"
```

> 关机释放 GPU 前，别忘了把 `outputs/` 下的 LoRA 权重与 `predictions.jsonl` 备份到网盘或 HuggingFace Hub！
