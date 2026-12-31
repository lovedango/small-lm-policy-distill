# 在算力自由用一张 L40S 跑蒸馏实验

**先核对[本轮验收记录](pre_gpu_fix_verification.md)与实际部署版本。** 本轮修复需随发布版本或配套包上云。单独克隆旧版 2b4f7b7 缺少本轮检查。正式启动前在本机装好测试依赖，运行验收记录末尾的一键检查。公开仓库禁止上传密钥、权重或超过 5 MiB 的文件、个人路径、私人账单与笔记，禁止覆盖已冻结版本。运行 python scripts/check_repo.py 核查五条红线和 Ruff、pytest，提交前另查暂存差异。脚本无法识别图片内的凭据，也不扫描全部历史。

**第一次只做到第 3 步。** 先看预实验，再决定是否继续付费。首次使用建议从 GitHub 克隆仓库。已有配套离线包时也可使用第 3 项的离线方式。

## 1　选机器、放文件

1. 在[算力自由](https://www.gpufree.cn/docs/guide/instance/)选按需使用、单张 L40S 48 GB。选带 CUDA PyTorch、Python 3.11 的 Linux 镜像，建议 PyTorch 2.6 或更新的兼容版本。先看控制台价格，记录开始时间和预算上限。没有实测总价或时长保证。
2. 打开控制台的 Jupyter，点 **Terminal**。输入下面的命令。确认数据盘单独挂载，有至少 60 GiB 可用空间。若没有，先关机核对，别把模型放到系统盘。

```bash
df -h / /root/gpufree-data
```

3. **获取代码，两种方式任选一种。** 如果数据盘已有 `distill-l40s` 目录，请先确认里面是否有实验结果。已有实验按第 6 步恢复。

**从 GitHub 克隆**。确认显示提交编号和标题后，直接去第 4 项。请保留目录名 `distill-l40s`，运行脚本会检查路径。

```bash
cd /root/gpufree-data && test ! -e distill-l40s && git clone --branch main --single-branch https://github.com/lovedango/small-lm-policy-distill.git distill-l40s && git -C distill-l40s log -1 --oneline
```

**使用配套离线包**。此方式需要已提供的压缩包和校验文件，GitHub 的 Download ZIP 目录结构不同。在 Jupyter 文件栏进入 `/root/gpufree-data`，上传 **distill-l40s.zip** 和 **distill-l40s.zip.sha256** 两个文件。不要上传密钥、令牌、整个电脑目录或旧 outputs。下面每块单独复制，回车。只有显示校验 OK 且成功解压才继续。已有同名目录就停，避免覆盖实验。

```bash
cd /root/gpufree-data && sha256sum -c distill-l40s.zip.sha256 && test ! -e distill-l40s && python -m zipfile -e distill-l40s.zip .
```

4. 开一个断网后仍能运行的终端。若提示缺少 tmux，在有权限的 Ubuntu 镜像内用 `apt-get update && apt-get install -y tmux` 安装。如果提示同名会话已存在，用第 6 步的重连命令。

```bash
tmux new -s distill
```

## 2　安装与检查

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh setup
```

看到 **Setup passed** 再继续。脚本在项目内创建 .venv，复用镜像里的 PyTorch，并用版本约束阻止安装程序换掉它。它会检查依赖、分词器所需库和 7 个合成数据文件。项目依赖不兼容时会停下。镜像中其他包的检查记录在 results/cloud/pip-check.txt。安装失败请保存末尾报错，先关机排查。运行中遇到冲突不要强行重装 torch。

Linux 镜像需有 util-linux 的 flock、tmux 和 nvidia-smi。安装使用 requirements-cloud.txt 锁定 Transformers 4.57.3、PEFT 0.18.0、Accelerate 1.12.0、datasets 3.6.0。云端只读拉取公开仓库，无需设置 Git 提交身份或 PAT。若另行发布，请在自己的开发机配置仓库级 user.name 与 user.email，通过凭据管理器登录，避免把令牌写入 Git URL、历史或备份。

Python 导入 src 时先读根目录 .env，终端中已有值优先。无需 source 文件。cloud.sh 会设置缓存目录和 HF_HUB_DISABLE_IMPLICIT_TOKEN=1。公开资源无需私钥，默认不随读取请求发送本地令牌。不要把含账号或密码的 URL 写入配置、日志或 .env.example。

默认从 Hugging Face 下载。若服务器无法访问，按平台指导选择你信任的下载源，设置当前终端的 HF_ENDPOINT 后再运行。不要向第三方镜像传令牌。缓存放在数据盘 hf_cache，不改个人 .bashrc。不要在同一实验中切换模型版本或下载源。

## 3　预实验，第一次在这里停

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh pilot
```

首次 pilot 会下载两个模型。程序先比较词表，再让两个模型各答 64 道题，每道有无前缀、正确前缀、错误前缀三种版本，共 192 条。随后做 10 步 JSD 训练。查看本次报告。

```bash
cat /root/gpufree-data/distill-l40s/results/cloud/tables/pilot_gonogo_report.md
```

| 检查 | 通过条件 |
| --- | --- |
| 教师原题 | 正确率至少 85%，截断率至多 3%，3 状态输出 P95 ≤ 240 token（为 4 状态 OOD 留余量） |
| 学生原题 | 正确率 25% 至 65%，截断率至多 5%，3 状态输出 P95 ≤ 240 token |
| 教师错误前缀 | 正确率至少 70%，显式纠错解出率至少 50%（且不低于隐式重算率），错误传播至多 20%，截断率至多 5% |
| 10 步训练峰值 | 大于 0 且不高于 42 GiB |

教师与学生各自检查 192 条完整记录和其中 64 条无前缀原题，两个集合的输出长度 P95 均须 ≤ 240 token。P95 取从小到大第 ⌈0.95 × n⌉ 个值。每条预测必须有非负整数 `output_tokens`，缺失、非法或数量不符均判 NO-GO。默认上限 320 token，240 到 320 还差 80 token。三状态小试只能预警，不能代替四状态 OOD 的实测。显式纠错解出率以全部教师错误前缀题为分母，分子须同时显式修正中间值且最终答对。

必须同时看到 **Completed pilot** 和本次报告的 **GO**。NO-GO、报错、缺文件或只有旧报告都要停下，保留日志。不要为通过而降低门槛。下载报告后可先关机。

## 4　额外压力测试与人工抽检

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh stress
```

这里额外跑一次教师驻留的 C 路线生成和短训练，再从保存的适配器启动 128 次 RLVR 采样。只用预实验题评测。看到 **Completed stress** 才表示本次 5 条路径记录的显存峰值均在门槛内。记录值是 PyTorch 分配峰值，不能覆盖全部驱动开销和未来的最长输入。

在 Jupyter 打开 `outputs/cloud/pilot_T` 与 `pilot_U` 下的 predictions.jsonl、scored.jsonl，按 question_id 和 condition 对照 `data/frozen/synth_v3/pilot.jsonl`。按交接清单抽查至少 30 条，包含正误前缀、格式异常和截断。核对最终答案、明确纠错、错误传播。30 条中有 1 条不一致就低于 98%，先排查。确认预算与方案后才进入下一步。不要看完正式测试分数再挑种子或调参。

## 5　正式实验，每段完成后再启动下一段

**第一批**包含 U、T 基线，42 号种子的 SFT、A、B、B_div、C 和六条 RLVR 路线。先检查训练日志和磁盘。每条主训练监督预算 150000 token，每条正式 RLVR 预算 8192 次采样。

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh seed42
```

**第二批**补齐 123 和 2026。每批结束先备份。若预算不足，不要把单种子结果当作三种子结论。

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh more
```

**主结果**在三种子完成后生成。只做主实验时可以到这里结束。

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh report
```

**扩展实验**按预算分开启动。第一条跑 [GSM8K](https://huggingface.co/datasets/openai/gsm8k)、[SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP) 和 GSM8K 配对前缀，共 51 次评测，含 U、T 和全部三种子的 Stage 1 适配器。SVAMP 合并 train 和 test 共 1000 题，只做零样本评测，不能标为官方 test-only。第二条只跑种子 42 的 B_div、C 两种额外损失，共四次。需要完整方案时两项都做。

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh public
```

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh ablation
```

每次扩展完成后重跑 report。看 `results/cloud/tables` 下的 table2_main_distill.md、table2_by_split.md、table2_paired_stats.md、table3_rlvr_and_cost.md 和 supplement.csv。扩展结果按任务单列，supplement_summary.csv 另报跨种子均值与样本标准差，数值为 0 到 1 的比例。Table III 的同路线前后比较是探索性分析，与主表分开做 Holm 校正。检查两个扩展阶段都显示 Completed 后再引用完整结果。图在 `results/cloud/figures`。cost_ledger.csv 的离线生成已分摊进路线，不能整列求和估账单。以平台账单为准。

### 评测与成本口径

当前加速路径是 Hugging Face generate、SDPA、KV cache 和仅最后位置投影。学生评测批量 64、教师 32、C 刷新生成 32、RLVR 生成 64、训练微批 4。没有 vLLM 后端，传 --backend vllm 将报错。单独评估可用下面的命令，必须使用新目录。示例适用于完成 seed42 之后，手动评测不要放进 outputs/cloud。适配器上级目录须有配套 run.yaml，并保留原始配置、种子和组别。评估 U 出发的二阶段适配器时传 --group U 与对应 --adapter-dir，省略适配器才是 U 基线。

~~~bash
.venv/bin/python -m src.eval.run_eval --mode hf --config configs/base.yaml --role student --group B_div --seed 42 --adapter-dir outputs/cloud/s1_B_div_42/adapter --dataset data/frozen/synth_v3/valid.jsonl --eval-batch-size 64 --out-dir outputs/manual/valid_B_div_42
~~~

主表按题目与训练种子交叉配对重采样，逐种子 McNemar 仅供描述。主比较 24 项、探索性前后 6 项、探索性分层 60 项分别校正，分层明细见 exploratory_by_split.json。Dr. GRPO 沿用温度 0.7、top-p 0.95、top-k 关闭，训练用原模型 logp，属于近似目标。报告 zero_advantage_steps，若全程无优势信号，不得把该运行解释为有效学习。检查各路线首步 KL、同种子采样指纹和抽检结果。

cost_ledger.csv 中 gpu_seconds 是路线归属口径。完整目录下 unique_compute_seconds 用于估算已记录的独立计算耗时，包含内部评测，过滤自 A 的 SFT 生成行计零。加载、下载、等待、重试等仍按实例时间计费。配置在每个 outputs/cloud/<任务>/run.yaml 独立保存，手工导出到 configs/runs 时传 --export-config-dir configs/runs。禁止批量复制为同名文件。

## 6　断网、报错和恢复

- 网页断开时先重连，不要重复启动。主动离开用 Ctrl+B，松手后按 D。tmux 不能跨关机保活。
- 关机后重新开机，先回到第 1 步第 4 项新建会话，再执行中断的那一段。无需重新解压。每次只运行一段。
- 显示 Verified 表示完成记录与文件校验相符。中断时 .pending 保存命令与指纹。匹配时已有半成品归档到 outputs/interrupted 再从头重做，没有优化器步级续训。来源不明的非空输出目录会拒绝覆盖。源代码、配置或已完成结果改变时程序停止。不要手动伪造完成记录。
- CUDA out of memory 时先排查其他进程。保留旧目录和日志，在新解压的干净副本中降低对应评测或生成批量，再从预实验开始。训练批量变化会影响可比性，需记录并重新冻结方案。
- 每次失败查看 `results/cloud/logs` 最新日志。没有解决前不要放着实例空转。

```bash
tmux attach -t distill
```

## 7　先备份，后关机，最后才考虑释放

停止训练，确认没有任务写文件，并查看剩余空间。下面生成未压缩备份，需要额外空间。包含适配器、预测、轨迹、配置、脚本、公开集处理结果和日志，不含模型缓存或虚拟环境。

```bash
cd /root/gpufree-data/distill-l40s && bash scripts/cloud.sh backup
```

看到 **Backup ready** 后，在数据盘下载同名 .tar 和 .tar.sha256 到自己电脑。用 PowerShell 在下载目录运行 `Get-FileHash -Algorithm SHA256 -LiteralPath '实际文件名.tar'`，对照 .sha256 的第一串字符，并打开压缩包检查内容。不要把原始数据、凭据或适配器直接推送到公共仓库。

在控制台点击关机并确认已关机。根据[平台常见问题](https://www.gpufree.cn/docs/guide/instance/qa.html)，关机后 GPU 停费，扩容盘可能继续计费，按需实例关机后通常 7 天自动释放。以控制台倒计时为准。释放会删除数据，无法恢复。关闭网页不会关机。
