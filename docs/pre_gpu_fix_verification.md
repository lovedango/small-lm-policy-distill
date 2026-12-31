# T1 指令 A · 单卡上云前修复验收

> **2027-01-01 工程复检说明**　以下为 2026-12-31 的历史记录，未提交状态、测试数量和行号以当时为准。当前版本已将输出长度和显式纠错率纳入小试门控，并为冻结清单指定 LF。离线全套 135 项通过，另跑的 60 项冒烟测试与全套有重叠，两次均无跳过。未在 L40S 上实测。实际部署前核对提交版本，并按[操作手册](CLOUD_RUNBOOK.md)依次完成 setup、pilot 和 stress。

2026-12-31 · 基线 `2b4f7b7`，含 `0ff51e6`、`0d5f23d`，加本次工作区补丁。核对依据为原始五路联合报告 `pre_gpu_multi_agent_audit.md` 第二至四节。P1、P2 沿用各节序号。部署以[云端操作手册](CLOUD_RUNBOOK.md)为准。

**结论为本地工程验收通过，正式实验暂缓。** 可进入单卡 pilot，再按门控执行 stress。没有在 L40S 跑 7B/1.5B 全权重，也没有实测账单。现有证据无法保证任何输入下绝不 OOM，无法提前判定学生区分度或代理奖励质量。克隆旧版 main 不会自动获得这份未推送补丁。

## 1　原审计 23 项逐项核验

PASS 表示原有机制在本轮复核中成立。FIXED 表示本轮补修后相关本地测试通过。两者都只覆盖表中证据。云端门控保持独立。行号从 1 开始，按交付工作树定位。测试列采用 `tests/文件名:用例起始行`，同文件内逗号分列用例，参数化覆盖多个分支。下表的 HF 指 `tests/test_hf_preflight.py:17` 的 CPU 小模型全链路，三种子指 `tests/test_acceptance.py:21`。

| 编号 | 原问题与复查结果 | 修复或核验位置 | 对应实跑用例 | 状态 |
|---|---|---|---|---|
| P0-1 | 师生头宽不同。逐 ID 对照、检查连续域和真实头，生成屏蔽空列，SFT 与三种散度统一投影，专用 PAD 排除 | `src/train/verify_vocab.py:97–229`、`src/train/losses.py:25–70,80–179,182–294,297–392`、`src/train/run_distill.py:508–552,702–715`、`src/rlvr/run_rlvr.py:225–236,646–650` | `test_train_invariants.py:47,71,156`、`test_hf_preflight.py:201`、HF | FIXED |
| P0-2 | 128 序列整批反传。生成批 64、训练微批 4，参考先无梯度算标量，策略每 64 个回答 token 反传 | `configs/rlvr_drgrpo_template.yaml:10–29`、`src/rlvr/run_rlvr.py:225–280,682–789` | `test_rlvr.py:89,186`、HF | FIXED |
| P0-3 | 伪分块留图。训练只取末层隐藏态，逐块反传、一次骨干反传，参考接口用 checkpoint | `src/train/losses.py:237–392`、`src/train/run_distill.py:687–715` | `test_train_invariants.py:105`、`test_hf_preflight.py:201` | FIXED |
| P0-4 | 冻结底座无梯度或生成无缓存。非重入重算、输入可求导、采样时切换 cache，检查梯度 | `src/train/run_distill.py:537–550,617–655,724–730,762–764`、`src/train/smoke_distill.py:272–284,317–336,392–398`、`src/rlvr/run_rlvr.py:627–646,701–741,784–790` | HF、`test_rlvr.py:186` | FIXED |
| P0-5 | KL 溢出、LoRA 丢失、错路径退回 U。fp32 截断、有限性与梯度裁剪，校验来源后直接续训，保存单份适配器 | `src/rlvr/run_rlvr.py:160–223,238–280,513–589,616–658,784–805,899–958`、`src/eval/run_eval.py:190–246` | `test_rlvr.py:121,171,186`、`test_run_eval_and_glue.py:87`、HF | FIXED |
| P0-6 | BPE 漂移、截断补 EOS、C 伪刷新。离线按原 ID 拼接并核对解码，右填充后因果移位，C 每 16 步采 64 条并记录题号 | `src/train/generate_trajectories.py:385–427`、`src/train/run_distill.py:98–182,561–582,609–715,745–747` | `test_train_invariants.py:181,195`、`test_train_smoke.py:58`、HF 多轮刷新 | FIXED |
| P0-7 | 前缀死配置与 None 文本。两种前缀布局共用模板，错误模式报错并绑定运行配置 | `src/common/prompting.py:14–48`、`src/train/run_distill.py:586–593,840–860`、`src/rlvr/run_rlvr.py:660–667,901–909`、`src/eval/run_eval.py:310–322,388–403` | `test_cloud_preflight.py:265`、HF | FIXED |
| P0-8 | 天花板、ID/OOD 混算、数字与纠错、GSM8K。冻结 v3 重建和陷阱复算通过，层次及难度限制见下节 | `src/data/generate_synth.py:276–615,635–665,754–798`、`src/eval/score.py:50–187,217–455`、`src/data/load_public.py:28–99`、`src/eval/build_paper_tables.py:258–277,354–370,420–436` | `test_generate_synth.py:40,97`、`test_score.py:135,141,158,179,199,203,217`、`test_load_public.py:24,64`、三种子 | FIXED |
| P0-9 | 漏记拒采或重复计费。路线含离线采样，训练和评测分时，台账单列独立计算秒数 | `src/train/generate_trajectories.py:64–83,109–174,425–475`、`src/train/run_distill.py:738–756,808–829,877–880`、`scripts/aggregate_cost_ledger.py:38–102` | `test_train_invariants.py:245`、`test_run_eval_and_glue.py:21`、三种子 | FIXED |
| P0-10 | 独立评测缺失。T、U、两个阶段的适配器支持按角色和来源校验，输出五件套，支持两种批量参数拼法 | `src/eval/run_eval.py:190–421,426–470`、`docs/CLOUD_RUNBOOK.md:113–119` | HF、`test_cloud_preflight.py:99`、`test_run_eval_and_glue.py:35` | FIXED |
| P0-11 | 同名覆盖、前后表与汇总断链。非空目录保护、导出排他创建、匹配的中断任务先归档，校验完成产物 | `src/common/io_utils.py:11–14`、`src/train/run_distill.py:185–198,808–898`、`src/rlvr/run_rlvr.py:862–965`、`scripts/cloud_run.py:61–114,160–178,346–412` | `test_train_invariants.py:262`、`test_cloud_preflight.py:78,185`、三种子 | FIXED |
| P0-12 | .env 加载顺序。导入 src 先读根目录，保留终端值，云端禁隐式令牌 | `src/__init__.py:9–11`、`src/common/env.py:11–38`、`scripts/cloud.sh:9–11`、`docs/CLOUD_RUNBOOK.md:44–48` | `test_cloud_preflight.py:265` | PASS |
| P1-1 | 推理批量小、教师重复生成。64/32 评测、32 刷新，SFT 复用 A；仅有 HF 后端 | `configs/base.yaml:40–44`、`scripts/cloud_run.py:307–343`、`src/train/generate_trajectories.py:109–174,313–326`、`src/eval/run_eval.py:261–278` | `test_run_eval_and_glue.py:21`、`test_cloud_preflight.py:99`、HF | PASS |
| P1-2 | 隐式重复惩罚。所有生成入口显式传 1.0，抽样关闭默认 top-k | `src/train/generate_trajectories.py:33–53,354–367`、`src/train/run_distill.py:630–641,773–784`、`src/train/smoke_distill.py:322–333`、`src/rlvr/run_rlvr.py:712–724,828–839`、`src/eval/run_eval.py:272–277,325–337` | `test_train_invariants.py:30`、HF | FIXED |
| P1-3 | RLVR dropout 引入首步漂移。策略模块与导出配置同时清零，参考为 eval | `src/rlvr/run_rlvr.py:480–493,616–648,929–940`、`configs/rlvr_drgrpo_template.yaml:29` | HF，检查首步 KL 与导出配置 | FIXED |
| P1-4 | 抹掉种子方差、零 p、空值、错配及多重比较。交叉重采样、逐种子精确 McNemar、独立 Holm 家族 | `src/eval/stats.py:48–176`、`src/eval/build_paper_tables.py:63–204,283–381,438–468`、`scripts/build_runs_manifest.py:59–139` | `test_pilot_and_stats.py:60,81,96,106`、`test_acceptance.py:21,118` | FIXED |
| P1-5 | SVAMP 漏集、负扰动、缺 good。合并两划分、正值保持正、同题三条件与版本锁定 | `src/data/load_public.py:101–225,257–315`、`scripts/cloud_run.py:359–379` | `test_load_public.py:24,31,38,64,79,85` | FIXED |
| P1-6 | 重复抽样、伪 smoke、学生截断缺门控。轮内无放回、真实 10 步、限定烟测 CSV 与五类行为 | `src/train/run_distill.py:75–95`、`src/train/smoke_distill.py:213–251,305–448`、`src/eval/pilot_audit.py:36–157,194–222`、`scripts/cloud_run.py:195–246` | `test_train_invariants.py:181`、`test_pilot_and_stats.py:33`、`test_cloud_preflight.py:20,252`、HF | FIXED |
| P1-7 | JSD 数值与双 EOS，云端 Git 身份。logaddexp、先认 EOS 再裁 PAD，公开克隆无需 PAT | `src/train/losses.py:165,225`、`src/common/prompting.py:51–91`、`src/train/verify_vocab.py:130–153`、`docs/CLOUD_RUNBOOK.md:44–48` | `test_train_smoke.py:33,58`、`test_train_invariants.py:47,71` | PASS |
| P2-1 | 教师支配前沿、SD 及标题。T 单独参考线，缺值不画零值，标题 pad 22 | `src/eval/plot_paper_figures.py:40–45,102–117,134–155,168–203` | `test_paper_artifacts.py:60,66`、`test_run_eval_and_glue.py:35`，PNG/PDF 各两张 | FIXED |
| P2-2 | 依赖覆盖、静默长循环。先核 CUDA/BF16 并约束 torch，锁定依赖，无 trl，SDPA 与进度输出 | `scripts/cloud.sh:40–52`、`scripts/check_cloud_deps.py:10–33`、`requirements-cloud.txt:1–5`、`configs/base.yaml:8–13`、`src/train/generate_trajectories.py:339–369`、`src/train/run_distill.py:607,767`、`src/rlvr/run_rlvr.py:681,822` | HF、`test_cloud_preflight.py:99`、依赖和 Bash 语法实测 | PASS |
| P2-3 | 清单、台账、示例。补齐示例的二阶段三种子，汇总前核对来源与成本 | `scripts/build_runs_manifest.py:19–140`、`scripts/aggregate_cost_ledger.py:38–102`、`results/tables/runs_manifest.example.json:1–52` | `test_cloud_preflight.py:44,156`、三种子 | FIXED |
| P2-4 | 漏测真实宽度及反传、KL、评分、分层。新增数值、对象生命周期、负例、保存重载及完整矩阵 | `tests/test_train_invariants.py:30–284`、`tests/test_rlvr.py:89–235`、`tests/test_score.py:135–229`、`tests/test_acceptance.py:21–173` | 上述文件及 `test_hf_preflight.py:17,201` 全部执行 | FIXED |

## 2　本轮二次隐患与实验边界

- **训练路径**。原有针对尾部填充列的切片未充分约束真实头宽、稀疏 ID、专用 PAD 和监督标签。真实宽度测试在无效列注入 NaN，覆盖四种损失、掩码位置和梯度。专用 PAD 从有效支持集剔除。真实 Qwen 的 151643 同时是终止符，保留首个 EOS 的监督，屏蔽后续批填充。生成限制为最后位置投影，防止提示阶段形成全时序 logits。
- **数据和采样**。训练入口拒绝已知留出划分、另一阶段的划分、空题号及重复题号。轨迹校验数据和文件 SHA、来源模型、提示与采样协议、索引、解码、EOS 和成本。SFT 复核答案，B_div 检查多个独立采样索引，不保证文本互异。C 是周期刷新近似，池内后续步骤可使用较早策略，末轮未消费部分照记成本。
- **续训与重载**。按权重、配置、评测集和预测指纹绑定来源，修复 U 经 RLVR 后不能单独评测的问题。U 的确定性基线只在 42 跑一次，训练种子仍分别为 42、123、2026。重新设种子后记录采样题号序列摘要。非 U 逐组逐种子配对。直接更新一阶段适配器，原目录保持不变。仅支持阶段间续训，任务中断没有优化器级恢复。
- **RLVR 科学口径**。保留既定采样温度 0.7、top-p 0.95，显式关闭 top-k。logp 仍取未变换分布，`sampling_policy_match=false`，不可声称严格同策略无偏。首步检查 KL，禁用继承的 LoRA dropout 与 RLVR 隐式 AdamW 衰减。零优势组没有策略信号，须同时审阅 `zero_advantage_steps` 和奖励。奖励只看最后完整盒装答案且截断给零。最后一个框未闭合不回退，保留百分数按数值读数的既有约定。
- **合成集**。冻结文件零修改。按种子 42 和 hard 重建七文件，逐字节相同。排除汇总 test 重复视图，共 4,544 行、2,880 题。独立 AST 重算末值、首值与 832 个陷阱值，并对交换运算归一化去重。2,709 题为三状态、171 题为四状态，每状态含复合运算。原报告建议的 4–6 个状态没有原样实现。依约保留 v3，天花板风险交给 pilot 判定。训练与 ID 共享模板是设计要求，OOD 与 RLVR 隔离。无法据此排除预训练污染。
- **公开集与统计**。拒绝将后续合法算式替代首个错误或非整数步骤。公开配对子集重建后可能与旧输出不同，不可混用。修复裸纠错、千分位与币种、反向否定、数值前缀误判和撤回。空分母保留 null，表中显示破折号。按题号、条件、split、模板和指标可用性对齐，路由顺序不能替代种子身份。正式重采样 10,000 次，两路线共享按题与按种子的抽样索引，给出百分位 95% CI，另存仅抽题的条件区间。双尾估计 `min(1,2×min((1+n≤0)/(B+1),(1+n≥0)/(B+1)))`。三种子不能可靠刻画总体种子分布，逐种子差和精确 McNemar 仅作辅助，不把重复题堆成独立样本。主表 24 项、探索性前后 6 项、探索性分层 60 项分别做 Holm 校正。
- **云端与公开仓库**。拒绝复用未知非空目录。恢复只归档匹配 .pending 的中间结果，已完成任务校验命令、代码、依赖和文件。修正模板中不存在的 --run-yaml，扩展报告复验任务，启动和备份使用同一锁。`scripts/check_repo.py:99–197,208–227` 扫工作树和暂存内容、敏感文件与令牌特征、权重和 5 MiB 限额、个人路径、账单和笔记路径、冻结清单与内容。`tests/test_cloud_preflight.py:219,236` 覆盖暂存后工作树恢复的情况。`scripts/make_manifest.py:34–68` 拒绝覆盖，`.gitattributes:1–2` 约束 LF。该扫描不能识别所有自定义秘密、截图内容或历史泄露，仍须人工检查发布差异。

## 3　实跑记录

Windows，Python 3.11.15。默认 Anaconda 3.12.7 缺少 torch、PEFT 和 Ruff。另建仓库外测试环境，复用 pytorch311 的 PyTorch 2.13.0+cu130，安装 `requirements-cloud.txt`，含 Transformers 4.57.3、PEFT 0.18.0、Accelerate 1.12.0、datasets 3.6.0。pytest 9.2.0、Ruff 0.17.8。仅在有权限创建临时目录的进程执行回归。测试设 `HF_HUB_OFFLINE=1`、`CUDA_VISIBLE_DEVICES=-1`、`OMP_NUM_THREADS=1` 和 `MPLBACKEND=Agg`。临时权重、模型元数据、公开集和图均未写入仓库。

| 检查 | 实际结果 | 退出码 |
|---|---|---|
| `python -m pytest -o addopts= -q -ra` | 122 通过，0 失败、0 错误、0 跳过，1 警告，19.28 s | 0 |
| `python -m ruff check` | All checks passed! | 0 |
| `python scripts/check_repo.py` | 90 路径、2 份冻结清单，5 项规则通过。内嵌 Ruff 通过，pytest 122 通过、0 跳过、1 警告，29.97 s | 0 |
| `python -m scripts.check_cloud_deps` | Validated project dependencies: 51 | 0 |
| `python -m scripts.cloud_run check` | PASS: synth_v3 checksums | 0 |
| `bash -n scripts/cloud.sh` | Git Bash 语法检查通过，无标准输出。pytest 另用各模块真实解析器核对阶段参数 | 0 |
| 下方离线 smoke | 60 通过，0 失败、0 错误、0 跳过，1 警告，16.14 s | 0 |
| `git diff --quiet -- data/frozen`、`git diff --check` | 冻结区无差异，补丁无空白错误 | 0 |

三次 pytest 的同一条警告来自外部 anyio 4.14.2 的 pytest 插件第 14 行，内容为 `PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.`。未过滤警告。各次运行存在测试重叠，不能累加用例数。开发中一次回归为 118 通过、1 失败，复现空目录误判，已修复并纳入最终结果。

**终端原文摘录**，省略重复进度刷新、绝对路径和上文已列警告。最后四行是独立执行仓库检查的输出节选。

~~~text
PASS: synth_v3 checksums
Distill SFT/sft: 100%|██████████| 5/5 [00:00<00:00, 312.38tok/s]
Distill A/forward_kl: 100%|██████████| 5/5 [00:00<00:00, 227.25tok/s]
Distill B/forward_kl: 100%|██████████| 5/5 [00:00<00:00, 324.71tok/s]
Distill B_div/jsd: 100%|██████████| 5/5 [00:00<00:00, 138.89tok/s]
Distill C/reverse_kl: 100%|██████████| 17/17 [00:00<00:00, 251.70tok/s]
RLVR C/dr_grpo: 100%|██████████| 4/4 [00:00<00:00, 28.76rollout/s]
RLVR U/dr_grpo: 100%|██████████| 4/4 [00:00<00:00, 80.80rollout/s]
PASS: 3 seeds, 2 baselines, 12 pools, 15 Stage-1, 18 RLVR, 47 cost rows, 24+6 comparisons, 60 ID/OOD tests
60 passed, 1 warning in 16.14s
[PASS] 5 repository rules (90 paths, 2 frozen manifests)
[PASS] ruff
[PASS] pytest
[PASS] Repository checks passed.
~~~

- **真实 API，随机小模型**。1 层 Qwen2，隐藏宽 32，教师和学生头宽 13/11，有效词表 10。用序列偏置固定玩具教师输出 `\boxed{4}` 和 EOS，确保 SFT 过滤链可测。10 步 JSD 的批量为 4、回答上限 4。另跑五路线，C 以两步间隔跨轮刷新。C 来源种子 42 与 U 来源种子 123 各采 4 条，验证首步 KL 近零、保存的 dropout 为零、重载后正文、长度与截断一致。仅验证实现，不能推断能力提升。
- **三种子 mock**。每条蒸馏 129 个监督 token，每条 RLVR 64 次，分层每层 4 题，bootstrap 500 次，验证清单、台账、配对、空分母、错位拒绝。另用独立用例实绘 4 个文件。没有用模拟分数通过正式门控。
- **独立真实输入检查**。匿名读取锁定版本的模型配置、生成配置、分词器及公开 Parquet 后在临时目录执行转换。`src/common/revisions.py:3–6` 指定的两套词表用 `python -m src.train.verify_vocab --teacher <本地教师目录> --student <本地学生目录>` 检查，输出 `vocab_dict_exact_match=true`、`contiguous_ids=true`、`special_tokens_match=true`、`chat_boundary_match=true`、`requires_logit_slicing=true`、`passed=true`。两套生成配置均为 EOS [151645,151643]、PAD 151643。GSM8K 1,319，配对 256×3，SVAMP 700+300。SVAMP 按全量零样本单报，配对 768 行不得作为独立新题加到 GSM8K 准确率分母。这项核查未覆盖目标镜像的 datasets 网络链路。

## 4　L40S 48 GB 显存复算

容量单位均为 GiB（2³⁰ 字节）。以 `configs/base.yaml:8–50` 与 `configs/rlvr_drgrpo_template.yaml:10–35` 为准。BF16 权重与 KV、FP32 适配器和散度、SDPA、非重入重算。按[教师配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json)与[学生配置](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json)的维度核算，实际读取的固定快照见上一节。

| 实测提示长度范围，token | train | rlvr_train | pilot | valid | test | GSM8K | GSM8K 配对 | SVAMP |
|---|---|---|---|---|---|---|---|---|
| 默认 assistant_prefill | 122–128 | 126–137 | 126–164 | 124–164 | 122–175 | 81–246 | 84–220 | 79–131 |

按同一模板分词，禁用重复添加特殊 token。默认上限相加后，主训练 448、RLVR 457、合成测试 495、公开评测 758。user_draft 下合成测试提示最大 214，若换模式须重新验收。压力任务并未强制每个样本生成满 320。

**确定性张量账。** 两模型均 28 层，每头宽 128。设隐藏宽 h、MLP 宽 i、KV 投影宽 k、模型头宽 V，嵌入份数 e 为教师 2、学生 1。参数量为 `eVh + 28(2h²+2hk+3hi+h+2k+2h)+h`。教师取 (3584,18944,512,152064)，7,615,616,512 个参数占 14.185；学生取 (1536,8960,256,151936)，1,543,714,304 个占 2.875。七投影 r=16 的 LoRA 有 `28×16×[4h+2(h+k)+3(h+i)] = 18,464,768` 个参数。训练权重、梯度、Adam 两个状态按 16 B/参数计 0.275。RLVR 增加冻结适配器后按 20 B 计 0.344。教师不建优化器。学生与教师 KV 每序列每 token 为 `2×28×k×2` 字节，即 28,672 与 57,344。

**反向图实测。** 若全展开，`4×448×V×4` 每个师生 FP32 副本分别 1.015/1.014，`128×457×151936×4` 每份 33.109，四份已 132.44。当前训练不保留这些矩阵。每个 64×151665 FP32 块 37.03 MiB。RLVR 单微批参考 logp 最多 4×320×4 = 5,120 B。CPU 另以 seed 99、冻结 Linear(5,151936) 与 Linear(7,152064)、T=λ=1、64 分块，用 `saved_tensors_hooks` 和 `weakref.finalize` 跟踪形状 [64,151665] 的反向保存对象。两列为 64/128 个有效 token 下的（峰值引用数，返回时引用数，梯度有限）。

~~~text
sft (2, 0, True) (2, 0, True)
forward_kl (2, 0, True) (2, 0, True)
reverse_kl (4, 0, True) (4, 0, True)
jsd (7, 0, True) (7, 0, True)
~~~

这能验证反向保存对象没有随块数累积。引用数与独立存储量不同，未计临时 kernel 工作区，不能由此承诺 JSD 总峰值低于 0.4 GB。参考 logits 接口仍需要已有完整输入，生产训练调用 hidden 路径。

**规划峰值**按各阶段分开取值，避免把互斥阶段相加。固定项含权重和适用的 LoRA 状态。训练重算输入按 `29×B×L×1536×2`，生成按最大 KV。另为当前层运算预留 `12×B×P×i×2` 字节，训练 P 取总长，生成取最长提示。教师驻留的蒸馏步按更大的教师 MLP 宽度估计。头部临时量按 JSD 16 块、RLVR 8 块、生成预留 0.8 GiB。各行再加 6 GiB 作为其他激活、驱动、分配器碎片和算子工作区的假设。12、16、8 和 6 均为预算系数，无法构成理论上界。

| 相位 | 批×最大总长 | 固定 | 重算或 KV | 层临时量 | 头部 | 含额外 6 的规划峰值 | 距 42 门槛 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 蒸馏含 JSD | 4×448 | 17.34 | 0.15 | 0.76 | 0.58 | 24.82 | 17.18 |
| C 刷新，教师驻留 | 32×448 | 17.34 | 0.38 | 0.82 | 0.80 | 25.34 | 16.66 |
| RLVR 微批 | 4×457 | 6.10 | 0.15 | 0.37 | 0.29 | 12.90 | 29.10 |
| RLVR rollout | 64×457 | 6.10 | 0.78 | 1.76 | 0.80 | 15.43 | 26.57 |
| 公开集教师 | 32×758 | 14.19 | 1.30 | 3.33 | 0.80 | 25.61 | 16.39 |
| 公开集学生含适配器 | 64×758 | 2.95 | 1.30 | 3.15 | 0.80 | 14.19 | 27.81 |

SFT 不载入教师，低于表中双模型估算。总数按未舍入数计算。若生成退回全提示投影，学生 64×246×151936 的 FP32 副本会额外占约 8.91 GiB，故明确指定 `logits_to_keep=1`。硬件容量读取 `torch.cuda.get_device_properties(0).total_memory`，不按标签直接等同 48 GiB。`peak_vram_gb` 实为 PyTorch max_memory_allocated 除以 2³⁰；另观察 nvidia-smi 的进程占用与剩余空间。若 SDPA 回退、环境变化、存在其他租户或长输入超出以上假设，须重新测量。

## 5　三种子卡时与人民币情景预算

**预算敏感性分析，未询价、未测速。** 单价取原审计隐含的示例 ¥5 与 ¥8 每卡时，非平台报价。仅计算一张卡，下载、启动和报告占用以固定预留 H 加计算时间的 15% 粗估，不含闲置、磁盘、失败重跑或人工等待。正式结算用控制台单价和真实占用时长。没有实现 vLLM，不能套用其加速倍数。

| 工作量 | 可复算口径 |
|---|---|
| 正式训练 | 3 种子 × 5 路线 × 150,000 = 2,250,000 监督 token。A 生成 3,072 条，SFT 过滤同一池，B 与 B_div 共 15,360 条。C 每种子按 `ceil(150000/(64L))×64L` 估算生成 token，L 为合成平均生成长度 |
| 强化学习 | 6 路线 × 3 种子 × 8,192 = 147,456 条。每次 16×8 条，每条路线 64 次优化，合计 1,152 步。每条既要生成，又要参考打分和策略更新 |
| 正式合成评测 | U/T 各一次，15 次蒸馏、18 次 RLVR，各 1,536 行。教师 1,536、学生 52,224，共 53,760 行 |
| 可选扩展 | 公开集 3,087 行 × 17 端点，共 52,479 行，51 次独立评测。消融固定种子 42，两种损失各跑 B_div 和 C，共 600,000 监督 token、6,144 行评测，复用 B_div 池，新增两次 C 刷新训练 |

设 P 为公开集平均生成长度，S/T/C 为学生、教师、C 驻留生成的**整卡有效** token/s，A 为一阶段监督 token/s，R 为二阶段含参考打分与反传的回答 token/s。吞吐量按有效 token 定义，含提示、填充和批内等待。T 与 S 对采样和贪婪解码作同速简化。设 `G=ceil(150000/(64L))×64L`，下列各式单位为秒。

~~~text
main = L×(3072/T + 15360/S) + 3G/C + 2250000/A
     + L×(1536/T + 52224/S) + 147456L×(1/S + 1/R)
public = 3087P×(1/T + 16/S)
ablation = 600000/A + 2G/C + 6144L/S
hours = H + 1.15×(所选各项秒数之和)/3600
~~~

| 情景 | L/P | S/T/C | A/R | H、单价 | 仅主实验卡时 / 元 | 公开集 / 消融净卡时 | 含扩展总卡时 / 元 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 较短回答、较快 | 140/180 | 900/350/650 | 750/1500 | 1 h、¥5 | 17.85 / 89.27 | 3.19 / 0.62 | 22.23 / 111.14 |
| 较长回答、较慢 | 240/320 | 400/150/300 | 300/700 | 2 h、¥8 | 64.61 / 516.86 | 12.81 / 1.86 | 81.48 / 651.82 |
| 全部生成至上限的压力情景 | 320/512 | 400/150/300 | 300/700 | 2 h、¥8 | 84.55 / 676.38 | 20.49 / 2.22 | 110.67 / 885.34 |

第三行仅用于预算压力计算，全截断会被门控拦截。它也不是耗时上界。以第二行为例，RLVR 生成加训练约 38.62 净卡时，占主实验净计算的约 71%。应优先用 stress 的实际 128 条样本耗时和生成长度复核，再用 seed42 取代假设。若已用单次 RLVR 总耗时外推，不要再加同批 rollout 时间。完整目录可汇总 `unique_compute_seconds`，不可相加路线 `gpu_seconds` 估账单。SFT 继承 A 的完整生成成本用于单路线 Pareto，物理采样只做一次。

## 6　一键检查与 Gemini 五路复审清单

在仓库根、已安装兼容 torch 与 `requirements-cloud.txt` 的环境执行以下单条命令。该命令先确认关键包可导入，再跑冻结校验、仓库五条规则、Ruff 与全量 pytest。小模型依赖缺失或 pytest 有 skip 时不能签署本地全量验收。

~~~bash
python -c "import torch, transformers, peft, accelerate, datasets, matplotlib, subprocess, sys; subprocess.run([sys.executable, '-m', 'scripts.cloud_run', 'check'], check=True); subprocess.run([sys.executable, 'scripts/check_repo.py'], check=True)"
~~~

单独复跑本轮 60 项离线冒烟时，在同一环境关闭 HF 网络与 CUDA，执行以下两条命令。

~~~bash
python -m scripts.cloud_run check
python -m pytest -o addopts= -q -s --tb=short tests/test_generate_synth.py::test_frozen_v3_reproduction_and_semantics tests/test_score.py tests/test_train_invariants.py tests/test_hf_preflight.py tests/test_acceptance.py tests/test_run_eval_and_glue.py::test_full_pipeline_manifest_ledger_tables_and_figures
~~~

- [ ] **训练与显存**。核对模型 revision、151665 有效域、双 EOS、LoRA 首步梯度、C 刷新记录和每次 150000 监督 token。原生 HF 的 smoke 才能作为 GPU 证据。记录最长实际回答与完整序列，并对照第 4 节。
- [ ] **RLVR 与防作弊**。查配置与适配器 SHA、同种子题号摘要、128 条 stress、整组预算、首步 KL、零优势步数、截断奖励、重载输出。确认参考为本路线起点，六路线各三种子，不能用 U 填补缺失权重。
- [ ] **数据与统计**。检查 v3 七个哈希、ID/OOD 各 256 题×3 条件。抽 30 条覆盖终止、纠错、陷阱、格式异常，至少 98% 一致意味着 30 条全对。查逐种子 McNemar、95% CI、空值与 24/6/60 三组校正。只用 pilot/valid 调整。
- [ ] **部署与恢复**。按[手册](CLOUD_RUNBOOK.md)核对部署树、CUDA/BF16、数据盘余量、镜像版本和日志。依次执行 `bash scripts/cloud.sh setup`、`bash scripts/cloud.sh pilot`。教师原题 ≥85% 且截断 ≤3%，学生 25%–65% 且截断 ≤5%，教师错误前缀 ≥70%、错误传播 ≤20% 且截断 ≤5%，真实 10 步 JSD 峰值在 (0,42] GiB。只有报告 GO 且命令成功才执行 `bash scripts/cloud.sh stress`。五个峰值均须在 (0,42] GiB。失败时先停机排查。
- [ ] **独立红队与费用**。确认此次补丁随部署版本发布，核查暂存内容无密钥、无私人账单、无模型和大文件。核对吞吐与实际单价，预算及人工抽检通过后再跑 seed42，复算后才跑 more 和 report。扩展 public、ablation 分开计费，完成后重跑 report。释放前下载并验签备份。

所有未勾项留给独立复审或目标实例签署。本次未执行外部推送、租卡、云端训练或付费操作。
