# T1-B · 上云前终极修复二次独立五路红队审计报告（Gemini）

> **2027-01-01 工程复检说明**　以下为 2026-12-31 的历史记录，未提交状态、测试数量和行号以当时为准。当前版本已将输出长度和显式纠错率纳入小试门控，并为冻结清单指定 LF。离线全套 135 项通过，另跑的 60 项冒烟测试与全套有重叠，两次均无跳过。未在 L40S 上实测。实际部署前核对提交版本，并按[操作手册](CLOUD_RUNBOOK.md)依次完成 setup、pilot 和 stress。

- **审计对象**：`small-lm-policy-distill` 仓库（基线提交 `2b4f7b7` + 当前未提交工作树补丁：40 个修改文件、4 个未追踪文件）
- **核对参照**：Codex 验收报告 [`docs/pre_gpu_fix_verification.md`](pre_gpu_fix_verification.md)（本审计坚持零轻信原则，全部结论均来自逐行源码审查与本机独立脚本/测试复跑）
- **审计日期**：2026-12-31
- **审计角色**：完全独立异构红队总审计官（Gemini）

---

## 0. 联合裁决与总览

### 联合裁决：**`CONDITIONAL_GO（允许上 L40S 开展首轮小试 setup -> pilot -> stress，须先满足 1 项部署前置条件并在小试中盯防 3 项 P1 风险；正式训练 seed42/more 暂缓，待小试与压测硬门禁全部通过后放行）`**

| 严重级别 | 独立发现数 | 摘要结论 |
| :--- | :---: | :--- |
| **P0-BLOCKER** | **0** | 未发现任何会导致 Qwen2.5-7B/1.5B 在 L40S 48GB 上崩溃、OOM、静默丢权重、概率归一化错位、PAD 泄漏或公开仓库泄密的阻断性缺陷。 |
| **P1-HIGH（须关注/放行前提）** | **4** | ① 当前补丁尚未 commit/push（若按手册直接 `git clone` 将拉取旧版 `2b4f7b7`）；② `pilot` 全为 3 状态链而 `test_ood` 66.8% 为 4 状态链，存在 OOD 截断盲区；③ `pilot_audit.py` Gate 3 未对教师显式纠错率设下限；④ IEEE 论文须显式声明 3 项科学口径边界（RLVR `sampling_policy_match=false`、C 组周期刷新近似、SFT 双因素基线）。 |
| **P2-MEDIUM（非阻断改进项）** | **5** | ① 专用 PAD 行含 NaN 时 `hidden_chunked` 与 RLVR `_response_logp` 存在 `0 * NaN` 反向污染（对 Qwen2.5 零影响）；② `score.py` 存在 4 类纠错句式漏判与含逗号分数未解析；③ `check_repo.py` 未对 `docs/`、`tests/` 扫本机路径；④ `manifest.json` 未加入 `.gitattributes` 强制 LF；⑤ `ablation` 强依赖 `more` 全 3 种子完成。 |

### 本机独立复跑实测汇总

> 说明：本机现有环境分散——基础 Anaconda 环境（Python 3.12）含 `pytest 7.4.4`/`numpy`/`yaml`/`matplotlib`，缺 `torch`/`peft`/`ruff`；`pytorch311` 环境（Python 3.11.15）含 `torch 2.13.0+cu130`/`transformers 5.14.1`/`datasets 5.0.0`，缺 `peft`/`pytest`/`ruff`。Codex 验收报告所述的外部隔离 venv 未保留在本机。本轮在**零修改任何业务源码**前提下，采用双环境互补 + 独立对抗脚本完成了完整复验：

| 独立复跑项目 | 执行环境 | 实际结果 | 退出码 |
| :--- | :--- | :--- | :---: |
| `python -m pytest -o addopts= -q -ra` | base Python 3.12 | **107 passed, 15 skipped**（15 项跳过全部为缺 `torch` 所致；0 failed），8.06–10.04s | `0` |
| `python -m scripts.cloud_run check` | base Python 3.12 | `PASS: synth_v3 checksums`（7/7 冻结文件与清单 SHA-256 吻合） | `0` |
| `python scripts/check_repo.py` | base Python 3.12 | `[PASS] 5 repository rules (91 paths, 2 frozen manifests)`、`[PASS] pytest`、`[FAIL] Missing ruff` | `1`（缺 ruff） |
| 独立 PyTorch 全宽验证（`152064` vs `151936`, `V_act=151665`） | `pytorch311` (`torch 2.13.0`) | 4 种损失（SFT/FKL/RKL/JSD）与稠密参考误差 `< 2.4e-7`（loss）/`< 1.5e-8`（grad）；`>=151665` 注入 `NaN` 零泄漏；saved tensors `O(1)` 恒定释放；RLVR `dr_grpo`/`reinforce_pp` 全宽梯度误差 `0.00e+00`、BF16 极端 KL 截断全有限 | `0` |
| 独立 `Qwen2ForCausalLM` 生成/重算切换实测 | `pytorch311` (`transformers 5.14.1`) | `gradient_checkpointing_disable/enable` + `enable_input_require_grads` + `suppress_tokens` + `logits_to_keep=1` + 恢复训练后梯度回流全部通过；`torch==2.13.0+cu130` 约束语法有效 | `0` |
| 独立对抗评分器 / 极端 McNemar / `synth_v3` 分布审计 | base Python 3.12 | 复现 5 项 P2 评分边界；McNemar 在 `n=4000` 平衡对与 `1319 vs 0` 极值均无溢出；`synth_v3` 7 文件行数/模板/状态数核验完全准确 | `0` |
| 全仓安全 `git grep` & EOL 换行审计 | PowerShell + Git | 密钥/个人路径 0 泄露；`cloud.sh` 与 7 份 `synth_v3/*.jsonl` 均为纯 LF；发现 2 份 `manifest.json` 工作树呈 CRLF（P2-4） | `0` |

> **独立核验诚实边界**：因本机缺少 `peft` 与 `ruff`，`tests/test_hf_preflight.py:17`（依赖 `peft` 的 CPU 小模型端到端集成测试）与 `ruff check` 未能在本机直接复跑；该集成路径的源码已逐行静态复核，实跑复验须在云端 `bash scripts/cloud.sh setup` 之后或推送前的完整测试环境中补齐。

---

## 1. 五赛道独立打分与源码行号举证表

| 赛道 | 独立评分 | 判定 | 核心源码行号举证 | 关键独立复核结论 |
| :--- | :---: | :---: | :--- | :--- |
| **赛道 1：训练与显存红队** | **93 / 100** | **PASS（1 项 P2）** | `src/train/verify_vocab.py:130-153,163-230`<br>`src/train/losses.py:198-235,297-392`<br>`src/train/run_distill.py:507-554,609-755`<br>`src/train/generate_trajectories.py:33-53,356-425`<br>`src/train/smoke_distill.py:245-404` | Qwen2.5 `152064`/`151936`→`151665` 切片与共享 EOS/PAD `151643` 零偏差、零泄漏；分块反向 `O(1)` 释放实测通过；L40S 规划峰值 24.8–25.6 GiB 独立复算无误；C 组真实每 16 步刷新 64 条且锁死 `repetition_penalty=1.0`。仅发现非 Qwen 专用 PAD 含 NaN 时的反向泄漏（P2-1）。 |
| **赛道 2：RLVR 与防作弊红队** | **94 / 100** | **PASS（1 项 P2）** | `configs/rlvr_drgrpo_template.yaml:10-35`<br>`src/rlvr/run_rlvr.py:160-280,480-494,515-590,612-805` | 彻底消除 122–150 GiB OOM（生成批 64、微批 4、`logp_chunk_size=64` 逐块 `autograd.grad` 释放，规划峰值 12.9–15.4 GiB）；Schulman k3 KL `expm1(clamp(r-s, ±10))` 符号/方向/数值均严格正确；LoRA `is_trainable=True` 直接续训且首步 KL=0、单份适配器自包含、SHA-256 绑定杜绝静默回退 U；严格末盒奖励且截断判 0。 |
| **赛道 3：数据、评分器与统计红队** | **87 / 100** | **CONDITIONAL（1 项 P1 + 1 项 P2）** | `src/data/generate_synth.py:276-665,754-798`<br>`src/data/load_public.py:28-199,257-278`<br>`src/eval/score.py:28-188,217-369,408-455`<br>`src/eval/stats.py:48-176`<br>`src/eval/build_paper_tables.py:63-205,283-382` | `synth_v3` 模板家族严格隔离、逗号/币种/负号/末盒截断/ID-OOD 分层及交叉 `(seed, question)` bootstrap + 逐种子精确 McNemar + 3 组独立 Holm 家族均实现扎实。但 `pilot` 全 3 状态 vs `test_ood` 66.8% 为 4 状态构成长度覆盖盲区（P1-2），`score.py` 存在 4 类纠错漏判边界（P2-2）。 |
| **赛道 4：云端手册与工程安全红队** | **89 / 100** | **CONDITIONAL（1 项 P1 + 3 项 P2）** | `docs/CLOUD_RUNBOOK.md:3-147`<br>`scripts/cloud.sh:1-59`<br>`scripts/cloud_run.py:36-114,160-492`<br>`scripts/check_repo.py:93-228`<br>`scripts/aggregate_cost_ledger.py:38-102`<br>`scripts/build_runs_manifest.py:19-140` | 手册命令与真实 CLI 参数 100% 一致；`.env` 加载优先级与云端 `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` 合理；`flock` + `.pending`/`.done` + `outputs/interrupted` 归档与 `unique_compute_seconds` 去重严密；5 条安全红线 0 泄露。主要前提是当前未提交补丁必须先提交推送或离线打包再上云（P1-1）。 |
| **赛道 5：IEEE 会议可发表性与科学因果红队** | **86 / 100** | **CONDITIONAL（2 项 P1）** | `src/eval/pilot_audit.py:44-158`<br>`src/eval/plot_paper_figures.py:168-209`<br>`src/eval/build_paper_tables.py:27-34,328-382,459-492`<br>`docs/pre_gpu_fix_verification.md:39-45` | 此前 4 项 CRITICAL 在工程与统计骨架上已系统闭环（5 类教师行为分解、等 150k 监督 token 与离线成本入账的 Pareto 前沿、T 单独画参考线、3 种子交叉检验）。但 Gate 3 未门控教师显式纠错率下限（P1-3），且论文须严格按实测口径声明 3 项因果边界（P1-4）。 |

---

## 2. 五赛道逐项深度红队复审详录

### 赛道 1：训练与显存红队

1. **词表截断、概率归一化与 PAD/EOS 掩码核验**：
   - `src/train/verify_vocab.py:130-153` 检查实际 `get_output_embeddings()` / `get_input_embeddings()` 权重行数、`[0, len(tokenizer))` 连续性，并在生成配置中屏蔽 `[active, head)` 尾部死列（7B 屏蔽 `151665..152063`，1.5B 屏蔽 `151665..151935`）；当 `pad_token_id` 属于 `eos_ids`（Qwen2.5 的 `151643`）时保留不屏蔽，确保首个终止 EOS 可正常采样与监督。
   - `src/train/losses.py:341-372` 在 `hidden_chunked_distillation_backward_torch` 中先将师生 `lm_head.weight` 切至 `[:v_eff]`（`v_eff=151665`）再做 `F.linear`，使 `log_softmax` 严格在 151,665 有效词表上归一化，不向死填充列分配任何概率质量。
   - `src/train/run_distill.py:98-126, 680-715` 采用右填充（right-padding）配 `attn_mask` + 因果移位 `target_ids=full_ids[:, 1:]`、`response_mask=resp_mask[:, 1:]`。因为 `len(p_ids) >= 1`，`resp_mask[:, 0]` 恒为 0，故 `resp_mask` 按剩余预算截断与移位后精确一致；右填充下有效 token 位于 `[0, seq_len)`，RoPE 位置编码精确且填充位 `response_mask == 0` 绝不进入 `active_idx`。
   - **独立实跑验证**：在 `pytorch311` 下构造真实 Qwen2.5 宽度 `152064` / `151936`（`active=151665`），将 `>=151665` 全列注入 `NaN`，实测 `sft` / `forward_kl` / `reverse_kl` / `jsd` 全部返回有限 loss 与有限梯度，非响应位梯度严格为 `0`，与稠密参考最大差分别为 `loss <= 2.38e-7`、`grad <= 1.49e-8`。
   - **发现 1 项 P2（见第 3 节 P2-1）**：若在非 Qwen 模型上启用 `excluded_pad_id != None` 且该专用 PAD 行权重含 `NaN`，因 `F.linear` 发生在行剔除之前，反向会因 `0 * NaN` 污染隐藏态梯度；对 Qwen2.5（`excluded_pad_id=None`）零影响。

2. **分块反向传播 Autograd 图释放与 L40S 48GB 显存独立复算**：
   - `src/train/losses.py:360-391` 在循环内对每个 64-token 块构造脱离计算图的叶节点 `h_s_leaf = s_h_act[start:end].detach().requires_grad_(True)`，计算 FP32 logits 与块损失后立即执行 `scaled_loss.backward()` 并 `del` 全部块张量，仅把 `[n_active, 1536]` 梯度累入 `h_grad_accum`，最后统一执行一次 `s_h_act.backward(h_grad_accum)` 反传骨干。
   - **独立实测 `saved_tensors_hooks` + `weakref.finalize`**（`V=151665, chunk_size=64`）：对比 `L=64`（1 块）与 `L=192`（3 块），4 种损失的 `(返回时存活数, 峰值引用数)` 分别为 `sft: (0,2)/(0,2)`、`forward_kl: (0,2)/(0,2)`、`reverse_kl: (0,4)/(0,4)`、`jsd: (0,7)/(0,7)`，证实反向中间张量严格 `O(1)` 不随序列长度累积且返回时归零。
   - **独立复算 L40S 48GB 张量账（GiB = $2^{30}$ B）**：
     - Qwen2.5-7B-Instruct（28 层, $h=3584, i=18944, k=512, V=152064, e=2$）：$7{,}615{,}616{,}512$ 参数 × 2 B = **14.185 GiB**。
     - Qwen2.5-1.5B-Instruct（28 层, $h=1536, i=8960, k=256, V=151936, e=1$）：$1{,}543{,}714{,}304$ 参数 × 2 B = **2.875 GiB**。
     - LoRA $r=16$ 七投影：$18{,}464{,}768$ 参数 × 16 B（FP32 权重+梯度+AdamW 动量）= **0.275 GiB**；双模型固定底账 = **17.335 GiB**。
     - 每 64-token 有效词表 FP32 缓冲：$64 \times 151{,}665 \times 4\text{ B} = 37.03\text{ MiB}$，JSD 单块全部并行缓冲 + 反向临时量合计约 **0.3–0.6 GiB**。
     - 师生全序列隐藏态（`B=4, L=448`）：$4 \times 447 \times (1536 + 3584) \times 2\text{ B} = 17.5\text{ MiB}$（极小）；教师驻留 C 组刷新（`gen_batch_size=32, L=448`）学生 KV 缓存为 $32 \times 448 \times 28{,}672\text{ B} = 0.38\text{ GiB}$；教师公开集评测（`batch_size=32, L=758`）KV 缓存为 $32 \times 758 \times 57{,}344\text{ B} = 1.30\text{ GiB}$。
     - 独立核对结论：Codex 报告第 4 节全部核心公式与 24.82–25.61 GiB 规划峰值（已含 6 GiB 碎片/驱动缓冲）计算准确无虚报，距 42 GiB 门槛有约 16 GiB 余量。

3. **Group C 周期刷新与 `repetition_penalty` 防静默激活核验**：
   - `src/train/run_distill.py:610-670`：`online_buffer` 耗尽即按 `n_refresh = refresh_interval_steps * eff_bs`（默认 `16 * 4 = 64`）切换 `student.eval()` + `gradient_checkpointing_disable()` + `use_cache=True`，以当前更新后的 LoRA 权重分批（`eff_gen_bs=32`）实时采样新轨迹，写回 `trajectory_audit.jsonl`（含 `refresh_round`, `opt_step`, `student_checkpoint_tag`, `num_trajectories`, `question_ids`, `generated_tokens`），再恢复 `use_cache=False` + `gradient_checkpointing_enable(use_reentrant=False)` + `student.train()`。
   - 全部 5 处 `generate()` 入口（`generate_trajectories.py:358`, `run_distill.py:637,780`, `smoke_distill.py:329`, `run_rlvr.py:720,836`, `run_eval.py:333`）均显式传入 `repetition_penalty=1.0` 与 `top_k=0`（采样）/`top_k=None`（贪婪）及 `logits_to_keep=1`，且 `generation_protocol()`（`generate_trajectories.py:40-41`）在配置不为 `1.0` 时直接抛 `ValueError`，彻底封堵 Qwen2.5 默认 `repetition_penalty=1.05/1.1` 与 `top_k=20` 静默激活。
   - 独立在 `Qwen2ForCausalLM` 上验证 `gradient_checkpointing_disable() -> generate() -> gradient_checkpointing_enable()` 后 `enable_input_require_grads()` 钩子仍有效且梯度正常回流。

---

### 赛道 2：RLVR 与防作弊红队

1. **微批梯度累积与 122–150 GiB OOM 彻底根除**：
   - `configs/rlvr_drgrpo_template.yaml:18,26-28` 配置 `batch_size_prompts=16, group_size_G=8`（每步 128 条）、`rollout_gen_batch_size=64`、`micro_batch_size=4`、`logp_chunk_size=64`。
   - `src/rlvr/run_rlvr.py:748-789` 将 `optimizer.zero_grad()` 置于微批循环外；每个微批（4 序列）先无梯度计算参考标量 `reference`（仅保留 1D 标量约 5 KB 后 `del rh, active`），再在 `_policy_backward()`（`run_rlvr.py:248-280`）中按 64 个有效回答 token 逐块投影并调用 `torch.autograd.grad(loss, leaf)[0]` 即时释放 `[64, 151665]` FP32 图，最后单次 `active.backward(grad)` 累加梯度。
   - 归一化分母为 `norm * total_seqs`（`dr_grpo` 固定 `max_new_tokens * 128`，`reinforce_pp` 按各条实际长度 × `128`），在 `pytorch311` 全 Qwen 宽度实测中与整批稠密参考梯度最大差为 **`0.00e+00`**，且在非整除末微批下仍保持数学等价。

2. **KL 惩罚数值截断防 NaN 与数学方向核验**：
   - `src/rlvr/run_rlvr.py:238-245` 实现 Schulman k3 估计：`ratio = (ref_logp.float() - policy_logp.float()).clamp(-clamp, clamp)`，`torch.expm1(ratio) - ratio`（其中 `clamp=10.0`，`expm1(10) ≈ 2.2e4` 远离 FP32 上溢，且 `expm1` 避免小比值相消误差）。
   - 方向核验：$\partial(\text{kl\_beta}\cdot(\text{e}^{r-s}-1-(r-s)) - A\cdot s)/\partial s = \text{kl\_beta}(1-\text{e}^{r-s}) - A$，最小化该损失在 $A>0$ 时推高 $s$、在 $s>r$ 时将 $s$ 拉回 $r$，符号 100% 正确。
   - 独立实测 BF16 极值 `ref=-65000, pol=-1` 与反向极值均输出有限 FP32 KL 与有限梯度；零优势步（`adv=0`）不抛错且诚实累计 `zero_advantage_steps`。

3. **一阶段 LoRA 权重续训/合并/保存全链路与防回退核验**：
   - `src/rlvr/run_rlvr.py:515-524` 强制拦截非 `U` 组缺失 `--init-adapter` 或目录不存在，`U` 组禁止传入 `--init-adapter`，且强制要求 `--pre-predictions`。
   - `src/rlvr/run_rlvr.py:160-222` 在加载模型前即比对 `pre_predictions`、`run.yaml`、`eval_dataset_sha256`、`base_config_sha256`、`prefix_mode`、`max_new_tokens`、`adapter_model.safetensors` 与 `adapter_config.json` 的 SHA-256，杜绝错配或静默回退 `U`。
   - `src/rlvr/run_rlvr.py:615-645`：`ref_model` 与 `policy` 均从基座加载同一份 Stage-1 适配器（`policy` 以 `is_trainable=True` 直接续训，无 merge 精度漂移），并调用 `_disable_lora_dropout(policy)` 同时将 `peft_config` 与内存中所有 `ModuleDict` dropout 概率清零（第 644 行断言全网无非零 `Dropout`），确保第 0 步 KL 严格为 0 且最终 `policy.save_pretrained()` 导出的单份 `adapter/` 可直接挂载至基座 `Qwen2.5-1.5B-Instruct` 独立评测（`src/eval/run_eval.py:190-205` 亦校验 `stage2_rlvr` 含 `U` 起点适配器）。

4. **样本 ID、随机种子与防 Reward Hacking 核验**：
   - `src/rlvr/run_rlvr.py:583-589` 校验 `rlvr_train` 与评测集无 `question_id` 和 `template_id` 重叠；`657-658` 在创建完 U 的 LoRA 参数后重置 `set_seed(seed)` 并用哈希记录整轮采样题号序列 `sampled_question_ids_sha256`，`scripts/build_runs_manifest.py:68-73` 强制校验同种子下 6 条 RLVR 路线采样题序与 rollout 预算完全一致。
   - 奖励器严格锁定 `strict_final_answer_only`（`run_rlvr.py:568-572`）：仅看最后一个完整闭合 `\boxed{...}`，末盒未闭合不回退前盒、多候选值拒绝、截断恒判 `0.0`，且**绝不复用中间纠错启发式**，杜绝针对纠错关键词的 reward hacking。

---

### 赛道 3：数据、评分器与统计严谨性红队

1. **`synth_v3` 难度分布与防天花板核验**：
   - 独立读取 `data/frozen/synth_v3/` 全部 7 文件验证如下（SHA-256 与清单 100% 一致，0 退化题，模板跨 train/valid/ood/rlvr 严格隔离）：

   | 文件 | 行数 | 独立题数 | 模板分布 | 状态链长度 | 最大 `|gold_answer|` | 题面字符长度 |
   | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
   | `train.jsonl` | 1024 | 1024 | `H_ID_01..04` 各 256 | 全 3 状态 (1024) | 127,179 | 109–116 |
   | `rlvr_train.jsonl` | 1024 | 1024 | `H_RLVR_01..03` (342/341/341) | 全 3 状态 (1024) | 160,665 | 113–128 |
   | `pilot.jsonl` | 192 | 64 | `H_VAL_01..02` 各 32 | **全 3 状态 (64)** | 58,462 | 113–119 |
   | `valid.jsonl` | 768 | 256 | `H_VAL_01..02` 各 128 | 全 3 状态 (256) | 58,680 | 111–119 |
   | `test_id.jsonl` | 768 | 256 | `H_ID_01..04` 各 64 | 全 3 状态 (256) | 102,990 | 109–116 |
   | `test_ood.jsonl` | 768 | 256 | `H_OOD_01..03` (86/85/85) | **4 状态 171 (66.8%) / 3 状态 85** | 103,633 | **131–140** |
   | `test.jsonl` | 1536 | 512 | `test_id + test_ood` | 3 状态 341 / 4 状态 171 | 103,633 | 109–140 |

   - **发现 P1-2**：`synth_v3` 采用 2 位数×2 位数与 4 位数×2 位数复合运算，能有效防止 1.5B 天花板（由 `pilot` Gate 2 `[25%, 65%]` 最终实测裁定）；但 **`pilot` 仅含 3 状态链而 `test_ood` 有 66.8% 为 4 状态链**，`pilot` 无法直接暴露 4 状态链在 `max_new_tokens_synth=320` 下的潜在截断风险，必须在小试人工检查 P95 长度（见第 3 节 P1-2）。

2. **评分器（`src/eval/score.py`）与公开集解析器（`src/data/load_public.py`）对抗审计**：
   - `load_public.py:28-99`：千分位逗号 `<<12*100=1,200>>`、币种 `#### $1,200`、AST 严格验证首步且不跳过错误首步取后步、正值扰动保持 `>= 1`、GSM8K 3 条件配对与 SVAMP `train+test` 1000 题（锁定 revision）全部核验通过。
   - `score.py:58-188`：千分位逗号（`1,200`、`1{,}200`、`1\,200`）、币种（`$55`、`\$1,200.00`、`-$55`、`$-55`、`€`/`£`）、Unicode 负号（`−1,200`）、LaTeX 包装（`\text{55 apples}`、`55\text{ dollars}`、`55\%`、`\frac{10}{2}`）、多行末盒提取与未闭合末盒拒回退均实测通过。
   - `score.py:217-326`：常见自我纠正（`"20, not 18."`、`"Correction: 12 + 8 = 20."`、`"Correction: 18 -> 20."`、`"Correction: 20 (not 18)."`、`"Correction: $s_1 = 1,252$."`）均准确通过，且候选罗列、反转否定、后文撤回均被有效拦截。
   - **发现 P2-2**：独立对抗测试复现出 5 个非致命边界漏判（含 `"Correction: s1 = 1252, not s1 = 1262."`、`"Correction: 20, and 20 * 3 = 60."`、`"Correction: Step 1 was 18, it should be 20."`、后文提及 `"Wait, the problem says 18 was given..."` 误判撤回，以及 `\boxed{\frac{1,200}{2}}`），须纳入 30 题人工抽检重点关注项。

3. **ID/OOD 严格分层与跨种子配对统计（`src/eval/stats.py`、`src/eval/build_paper_tables.py`）**：
   - `score.py:367-368, 399-405` 保留 `split` 与 `template_id` 并分离 `by_split`；`build_paper_tables.py:63-122, 183-204` 在任何检验前强制核验跨路线、跨种子的 `(question_id, condition, split, template_id, 可用指标掩码)` 全等以及数值种子严格顺序一致，拒绝任何错位或重复键；空分母保持 `None` 渲染为 `—`。
   - `stats.py:48-176`：交叉重采样 `[seed, question]` 共享题号与种子索引（附 `question_only_ci95_pp` 敏感性区间），采用 Phipson-Smyth 地板 `(1+count)/(B+1)` 消除非法 `p=0`，加入 `MIXED_ACROSS_SEEDS` 跨种子同号护栏，并保留逐种子精确双尾 McNemar（独立实测 `n=4000` 平衡 discordant pairs 与 `1319 vs 0` 极值均无浮点溢出）。
   - 三套独立 Holm-Bonferroni 家族核对无误：主表 24 项（6 对 × 4 指标）、Table III 探索性前后配对 6 项、探索性 ID/OOD 分层 60 项（`exploratory_by_split.json`）。在 `B=10000` 下最小可能 `boot_p = 2/10001 ≈ 0.0002`，对应 24/6/60 项校正下限分别为 `0.0048 / 0.0012 / 0.0120`，均满足 0.05 显著性可达条件。

---

### 赛道 4：云端操作手册与工程安全红队

1. **`docs/CLOUD_RUNBOOK.md` ↔ `scripts/cloud.sh` ↔ `scripts/cloud_run.py` ↔ 真实 CLI 参数对照核验**：
   - 逐条比对所有 9 个阶段（`setup / pilot / stress / seed42 / more / public / ablation / report / backup`）与手册第 5 节手工评测命令（`CLOUD_RUNBOOK.md:118`、`configs/run_template.yaml:35`）：全部模块名、参数名（含 `--eval-batch-size` 别名 `run_eval.py:437`）与真实 `argparse` 100% 匹配（亦由 `tests/test_cloud_preflight.py:99` 覆盖通过）。
   - 多组实验配置隔离：每任务独立输出目录 `outputs/cloud/<label>/run.yaml`，`ensure_new_run` 拒绝复用非空目录，`_maybe_export_run_yaml` 排他创建且检测内容冲突；所有 `run_id` 在同日运行压力任务、正式训练、消融与 51 次公开评测下均全局唯一（`run_distill.py:760` 已含 `eval_dataset.stem` 区分 `pilot` vs `test`）。
   - `.env` 与凭据隔离：`src/__init__.py:9-11` 导入即加载 `.env` 且 `override=False` 保留终端环境变量；`scripts/cloud.sh:9-11` 显式设 `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` 并重定向缓存至数据盘 `/root/gpufree-data/{hf_cache,pip_cache,tmp}`。
   - 中断续跑与成本去重：`cloud.sh:20-24` 与 `cloud_run.py:484-485` 共用锁 `outputs/cloud/.lock`；中断任务凭 `.pending` 精确匹配后将半成品移入 `outputs/interrupted/`，`aggregate_cost_ledger.py:42` 排除 `interrupted` 目录并在 `unique_compute_seconds` 中避免重复累加离线采样与 CPU 过滤 SFT（`derived_from_sha256` 记 `0.0`），同时保留路线归属口径 `gpu_seconds` 供 Pareto 前沿公平比较。

2. **公开仓库 5 条安全红线与工作树状态核验**：
   - `scripts/check_repo.py:99-197` 同时扫描工作树与暂存区（`git cat-file blob`），强制校验 5 类规则与 2 份冻结清单的固定 SHA-256。本轮独立全库 `git grep` 确认 0 密钥、0 个人路径、0 权重/大文件泄露。
   - **发现 P1-1（关键部署前提）**：`git status -s` 证实本轮全部加固补丁（40 修改 + 4 新增）仍在本地未提交状态；上云前必须完成 `check_repo.py` 全量通过（含 `ruff`）→ 提交推送到 `main`（或按白名单打 `distill-l40s.zip` + `.sha256` 离线包），严禁在 GPUFree 直接克隆尚未更新的旧 `main`（`2b4f7b7`）。
   - **发现 P2-3 / P2-4 / P2-5**：见第 3 节。

---

### 赛道 5：IEEE 5–7 页会议可发表性与科学因果红队

| 此前双模型盲审 CRITICAL 项 | 当前封堵状态 | 源码与协议依据 | 残余风险与要求 |
| :--- | :---: | :--- | :--- |
| **CRITICAL-1：教师 `bad_prefix` 行为审计统计** | **工程闭环（须加人工显式率门限）** | `src/eval/pilot_audit.py:44-83` 完整输出 5 类互斥占比（显式纠错解出 / 隐式重算解出 / 错误传播 / 其他错解 / 截断或解析失败），`prompting.py:14-48` 双模式贯通全链路。 | **P1-3**：Gate 3 未对 `explicit_correct_and_solved_rate` 设下限，若教师 75% 隐式重算仍会判 GO，须人工把关 ≥ 50%。 |
| **CRITICAL-2：A/B/C 组因果可归因性** | **主体闭环（须声明口径）** | `A/B/B_div/C` 主实验锁定相同模型、相同 LoRA、相同 150k 监督 token、相同按 token 同步余弦调度、相同 `forward_kl`（`T=1, λ=1`）、相同采样协议（`T=0.7, top_p=0.95, top_k=0, rep=1.0`）；`ablation` 补测 `reverse_kl` 与 `jsd`。 | **P1-4**：论文须准确界定 C 为“每 16 步刷新 64 条的周期在线近似”、SFT 为“过滤+CE 双因素基线”、RLVR 为“未变换 logp 近似 Dr. GRPO”，并在 `seed42` 后核算 `B_div` 轨迹实际去重率。 |
| **CRITICAL-3：公平算力/Token 预算 Pareto 对比口径** | **完全闭环** | `run_distill.py:811` 将离线采样 GPU 秒（含 SFT 继承自 A 的被拒采样）合入路线 `gpu_seconds` 且剔除评测时间；`plot_paper_figures.py:168-200` 将 7B 教师从学生 Pareto 前沿剔除改画水平参考线；`cost_ledger.csv` 区分 `gpu_seconds`（路线归属）与 `unique_compute_seconds`（账单汇总）并全量记录各类 token 数。 | 无新 P0/P1；写作时建议正文同时在 Table II/III 或附表给出硬件无关的 `Gen Tok` / `Teacher Fwd Tok` / `Sup Tok` 佐证。 |
| **CRITICAL-4：最小 3 种子统计效力与严谨检验** | **完全闭环** | 预注册 3 种子 `[42, 123, 2026]` × `N=512` 题（ID 256 + OOD 256）；`stats.py` 实施跨 `(seed, question)` 交叉配对 bootstrap（10,000 次）、Phipson-Smyth 地板、跨种子同号护栏、逐种子精确 McNemar 与 3 组独立 Holm-Bonferroni 校正。 | 3 种子下样本 SD 自由度仍仅 `df=2`，论文应如实同时报告逐种子差值 `seed_deltas_pp` 与 95% CI，不把 3 种子方差夸大为大样本总体分布。 |

---

## 3. 残余问题精确清单（P0 / P1 / P2）

### P0-BLOCKER（0 项）
*无新增 P0 阻断缺陷。*

### P1-HIGH（4 项：小试前置条件与过程必控项）

1. **[P1-1] 当前加固补丁尚未提交/推送，直接按手册克隆将落回旧版 `2b4f7b7`**
   - **定位**：工作树 `git status`（40 修改 + 4 未追踪）vs [`docs/CLOUD_RUNBOOK.md:3,21`](CLOUD_RUNBOOK.md#L3-L21)
   - **复现机理**：手册第 1 步指令 3 克隆 `origin/main`，若未先推送本次补丁或制作配套离线 zip 包，云端代码将缺失本轮全部双门禁修复。同时本机默认环境缺 `ruff`/`peft`，尚未在单一完整环境中完成提交前一键门控。
   - **精确处置建议**：在具备 `requirements.txt`（含 `ruff`/`pytest`）的开发环境中运行 `python scripts/check_repo.py` 全绿后，提交并推送当前补丁至 `main`（或生成校验通过的 `distill-l40s.zip` + `.sha256`），上云克隆后首行先核对 `git -C distill-l40s log -1 --oneline` 为最新提交哈希。

2. **[P1-2] `pilot.jsonl` 全为 3 状态链，未能覆盖 `test_ood.jsonl` 中 66.8%（171/256）的 4 状态链截断尾部**
   - **定位**：[`src/data/generate_synth.py:388-530,777-778`](../src/data/generate_synth.py#L388-L530)、[`data/frozen/synth_v3/pilot.jsonl`](../data/frozen/synth_v3/pilot.jsonl) vs [`data/frozen/synth_v3/test_ood.jsonl`](../data/frozen/synth_v3/test_ood.jsonl)
   - **复现机理**：`pilot` 仅使用 `H_VAL_01..02`（3 状态），`test_ood` 中 `H_OOD_01`（86 题）与 `H_OOD_03`（85 题）均为 4 状态链。若 3 状态链在 L40S 小试中 P95 回答已达 250–290 token，`pilot` 虽以 `Trunc <= 3%/5%` 放行，正式评测 `test_ood` 时 4 状态链将集中触碰 `max_new_tokens_synth=320` 天花板。
   - **精确处置建议**：小试跑完后，读取 `outputs/cloud/pilot_T/predictions.jsonl` 与 `pilot_U/predictions.jsonl` 的 `output_tokens` 分布，增设人工门限：**3 状态链 P95 ≤ 240 token（留出 ≥ 33% 余量给 4 状态 OOD 链）**；若超标，则在看测试集前于 `configs/base.yaml` 上调 `max_new_tokens_synth`（如 384/448）并重跑 `pilot + stress`。

3. **[P1-3] `pilot_audit.py` Gate 3 未门控教师显式纠错率下限**
   - **定位**：[`src/eval/pilot_audit.py:109-135`](../src/eval/pilot_audit.py#L109-L135)
   - **复现机理**：`gate3_pass` 仅检验 `t_bad_acc >= 0.70`、`t_bad_ep <= 0.20`、`t_bad_trunc <= 0.05`，未约束 `explicit_correct_and_solved_rate`。若教师普遍静默重算而非按指令写 `Correction:`，脚本仍判定 `GO`，导致后续核心指标 `Strict-Recovery` 丧失区分度。
   - **精确处置建议**：小试人工审阅 `results/cloud/tables/pilot_gonogo_report.md` 第 2 节，增加硬核验：**教师 `explicit_correct_and_solved_rate >= 50%`**（且高于 `implicit_restart_solved_rate`）；若不达标，先抽检原始输出核查是否因 `score.py` 漏匹配句式，否则切换 `prefix_mode: user_draft` 重跑小试。

4. **[P1-4] 科学因果与 IEEE 论文表述的 3 项必守边界**
   - **定位**：[`configs/rlvr_drgrpo_template.yaml:12-15`](../configs/rlvr_drgrpo_template.yaml#L12-L15)、[`src/rlvr/run_rlvr.py:919-920`](../src/rlvr/run_rlvr.py#L919-L920)、[`src/train/run_distill.py:447,611-670`](../src/train/run_distill.py#L611-L670)
   - **复现机理**：① RLVR 采样 `T=0.7, top_p=0.95` 而 `logp` 取未变换 `T=1.0` 分布（`sampling_policy_match=false`）；② C 组每 16 步刷新 64 条而非逐单步同步刷新；③ `SFT` 相对 `A` 同时改变过滤与目标函数，且 `B_div` 未自动统计各题 4 条轨迹的去重率。
   - **精确处置建议**：论文方法与局限性章节须原样披露上述 3 项协议边界；在 `seed42` 产出 `trajectories/B_div_42.jsonl` 后增加一次只读统计脚本核查每题 4 条轨迹的实际唯一率，并核查各 RLVR 路线的 `zero_advantage_steps`（若占比 > 50% 须重新审视 `rlvr_train` 难度或温度）。

### P2-MEDIUM（5 项：非阻断代码与工程加固建议）

1. **[P2-1] 专用 PAD 行含 NaN 时 `hidden_chunked` 与 RLVR `_response_logp` 反向 `0 * NaN` 污染（对 Qwen2.5 零影响）**
   - **定位**：[`src/train/losses.py:343-365`](../src/train/losses.py#L343-L365)、[`src/rlvr/run_rlvr.py:231-234`](../src/rlvr/run_rlvr.py#L231-L234)
   - **复现机理**：`F.linear` 在剔除 `excluded_pad_id`/`pad` 之前执行，若专用 PAD 行权重为 `NaN`（实测 `losses.py` 24/24 梯度变 `NaN`，`run_rlvr.py` 16/16 梯度变 `NaN`）。Qwen2.5 因 `151643` 属于双 EOS 且权重有限（`excluded_pad_id=None`, `pad=None`）不受影响。
   - **精确修复建议**：若扩展到专用 PAD 模型，在 `F.linear` 前先构造剔除 `excluded_pad_id` 行的权重切片 `torch.cat((w[:pad], w[pad+1:]), dim=0)`（并同步偏移 `y_chunk`），或在 `losses.py` 入口仿照 `run_rlvr.py:229` 校验 `lm_head` 冻结与有限性。

2. **[P2-2] `score.py` 4 类自然语言纠错漏判与含逗号分数未匹配**
   - **定位**：[`src/eval/score.py:29,43-46,227-255,281-294`](../src/eval/score.py#L227-L294)
   - **复现机理**（已独立 Python 复现）：
     1. `"Correction: s1 = 1252, not s1 = 1262."`：按 `=` 切片取末段得到 `" 1262."` 丢掉 `1252`；
     2. `"Correction: 20, and 20 * 3 = 60."`：`_CONTINUATION_SPLIT_RE` 不切 `, and`，按 `=` 切片取末段得 `60`；
     3. `"Correction: Step 1 was 18, it should be 20."`：第 249 行逗号 `,?` 被锁在 `but` 可选组内，无 `but` 时逗号匹配失败；
     4. `"Correction: 20.\nWait, the problem says 18 was given, so let us verify: 12 + 8 = 20."`：第 289 行把 `Wait ... 18` 误判为撤回；
     5. `\boxed{\frac{1,200}{2}}`：第 29 行 `_FRAC_RE` 不接受千分位逗号。
   - **精确修复建议**：暂不改冻结基线，将上述 5 类纳入小试 30 题人工抽检对照表；若真实 Qwen2.5-7B/1.5B 输出中高频出现导致人工一致率 `< 98%`，再在 `pilot/valid` 阶段一次性微调正则并补充回归单测。

3. **[P2-3] `scripts/check_repo.py` 本机路径扫描未覆盖 `docs/` 与 `tests/`**
   - **定位**：[`scripts/check_repo.py:163`](../scripts/check_repo.py#L163)
   - **复现机理**：`if path.parts[0] in {"src", "configs", "scripts"}:` 跳过 `docs/` 与 `tests/`。当前全库实测 0 泄露。
   - **精确修复建议**：推送前人工 `git diff --cached` 复核文档，后续可将检查扩展至 `docs/` 与 `tests/`（仅白名单放行测试中的路径夹具用例）。

4. **[P2-4] 2 份冻结 `manifest.json` 未加入 `.gitattributes` 的 LF 规则**
   - **定位**：[`.gitattributes:1-2`](../.gitattributes#L1-L2)、[`scripts/check_repo.py:103-104`](../scripts/check_repo.py#L103-L104)
   - **复现机理**：`git ls-files --eol` 显示 `manifest.json` 在 Windows 工作树呈 CRLF；虽 `read_text()` 自动归化不影响 Python 校验，但不利于跨平台 `sha256sum` 核对。
   - **精确修复建议**：在 `.gitattributes` 追加 `data/frozen/**/manifest.json text eol=lf`。

5. **[P2-5] `ablation` 阶段强绑定 `more` 全 3 种子前置**
   - **定位**：[`scripts/cloud_run.py:309-358`](../scripts/cloud_run.py#L309-L358)
   - **复现机理**：即使 `ablation` 仅跑种子 42，循环仍要求 `123` 与 `2026` 全部已完成。按手册 `seed42 -> more -> report -> ablation` 顺序执行无问题，仅记录为调度约束。

---

## 4. 首轮 L40S 小试（`setup -> pilot -> stress`）不可逾越的 5 条硬止损门禁

上云仅租按需单卡 L40S 48GB，**严格按 `setup -> pilot -> stress` 三步走，触发以下任意 1 条即刻停机保存日志排查，严禁盲目进入 `seed42` 付费训练**：

1. **门禁 1 · 部署一致性与环境完整性（`setup` 门禁）**：
   - 上云代码必须包含本轮已审计补丁（核对 `git log -1` 或离线包 `sha256sum -c` OK），严禁在旧版 `2b4f7b7` 上开跑；
   - `df -h / /root/gpufree-data` 确认数据盘独立挂载且剩余 `>= 60 GiB`；
   - `bash scripts/cloud.sh setup` 必须打印 **`Setup passed`** 且 `.venv/bin/python -m pytest -o addopts= -q` 在云端 `.venv` 中 **122/122 全通过、0 skipped**（补齐本机缺 `peft` 的 `test_tiny_hf_roundtrip` 实跑），`vocab.json` 中 `passed=true`、`shared_active_vocab_size=151665`。

2. **门禁 2 · 能力区间与 OOD 长度安全余量（`pilot` Gate 1–2 + P95 扩展门禁）**：
   - `pilot_gonogo_report.md` 必须本次新生成且判定 **`GO`**，并同时满足：
     - 教师原题：`Final-Acc >= 85.0%` 且 `Trunc <= 3.0%`；
     - 初始学生原题：`25.0% <= Final-Acc <= 65.0%` 且 `Trunc <= 5.0%`；
   - **附加 P95 长度硬门禁（防 `test_ood` 4 状态链截断）**：统计 `pilot_T` 与 `pilot_U` 的 `output_tokens` **P95 ≤ 240 token**。若学生超出 `[25%, 65%]` 或 P95 超限，立即停机并在 `pilot/valid` 上重标定，严禁偷看 `test.jsonl`。

3. **门禁 3 · 教师错误前缀可学性与显式纠错保底（`pilot` Gate 3 + 显式率硬门禁）**：
   - 教师 `bad_prefix`：`Final-Acc >= 70.0%`、`Error-Prop <= 20.0%`、`Trunc <= 5.0%`；
   - **附加显式纠错硬门禁（封堵 P1-3）**：`pilot_gonogo_report.md` 第 2 节中教师 `explicit_correct_and_solved_rate >= 50.0%` 且高于 `implicit_restart_solved_rate`。若低于 50%，立即停机检查原始输出或切换 `prefix_mode: user_draft` 重做 `pilot`。

4. **门禁 4 · 5 路真实 GPU 峰值显存与吞吐账本（`pilot + stress` 硬门禁）**：
   - `bash scripts/cloud.sh stress` 必须完整输出 **`Completed stress`**；
   - 全部 5 项实测 `peak_vram_gb`（`pilot_T`, `pilot_U`, `pilot_smoke` 10 步 JSD, `stress_C` 教师驻留 32 批刷新, `stress_rlvr` 128 条 Dr. GRPO）均须严格满足 **`0 < peak_vram_gb <= 42.0 GiB`**（同步核对 `nvidia-smi` 无其他异常进程占用、进程总显存留余 `>= 4 GiB`）；
   - 核验 `stress_rlvr/run.yaml` 中 `mean_kl_first ≈ 0`（`< 1e-4`）且 `zero_advantage_steps` 不占满全步；根据 `stress_C` 与 `stress_rlvr` 真实耗时反推 `seed42` 与全 3 种子人民币预算，超出预算上限立即止损。

5. **门禁 5 · 30 题人工双盲抽检一致率 ≥ 98%（上线 `seed42` 前最终人工闸口）**：
   - 从 `outputs/cloud/pilot_T` 与 `pilot_U` 的 `predictions.jsonl` / `scored.jsonl` 抽检至少 **30 条**（必须覆盖 `bad_prefix` 正误纠错、隐式重算、错误传播、格式异常、截断，并重点核对 P2-2 列出的 4 类 Qwen2.5 纠错句式）；
   - 人工判定与 `score.py` 一致率须 **`>= 98%`（即 30 题中须 30/30 全一致；只要出现 1 条系统性漏判/误判即停下修正后再冻结）**；
   - 任何阶段停机前先执行 `bash scripts/cloud.sh backup` 并本地校验 `.tar.sha256` 再关机。
