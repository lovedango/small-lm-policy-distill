# Small-Model Policy Distillation: Offline vs. Online Student Trajectories & Short-Horizon RLVR

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Controlled empirical & diagnostic codebase for studying **offline teacher trajectories (`A`)**, **offline student trajectories (`B` / `B_div`)**, and **online refreshed student trajectories (`C`)** in small-model policy distillation (`Qwen2.5-7B-Instruct` → `Qwen2.5-1.5B-Instruct`), together with error-prefix recovery diagnostics and Stage-2 short-horizon RLVR plasticity.

> **For Team Members (甲 & 乙)**: Before writing your first line of code or running `git push`, please read [`docs/CODING_STANDARDS.md`](docs/CODING_STANDARDS.md) and [`docs/HANDOFF_CHECKLIST.md`](docs/HANDOFF_CHECKLIST.md).

---

## GPUFree L40S

Use the [staged cloud guide](docs/CLOUD_RUNBOOK.md) to clone the repository or use the matching offline archive. See the [pre-GPU verification](docs/pre_gpu_fix_verification.md) for validation results and limitations. Start with the pilot and the separate memory stress test. CPU mock results cannot validate GPU readiness.

## Repository Layout & Ownership

To prevent Git merge conflicts between the two experimenters, directories have clear primary owners:

```text
small-lm-policy-distill/
├── configs/                 # [Shared / 乙] YAML configs for distillation & RLVR runs
├── data/
│   ├── frozen/              # [甲] Frozen dataset metadata & SHA-256 manifests (no giant files)
│   ├── raw/                 # [Ignored] Downloaded raw benchmarks (GSM8K, SVAMP)
│   └── samples/             # [甲] Small 12-item smoke samples & schema examples
├── docs/                    # [Shared] Coding standards & handoff Go/No-Go checklists
├── results/
│   ├── figures/             # [Shared] Paper-ready figures
│   ├── tables/              # [Shared] Aggregated evaluation & statistical tables
│   └── cost_template.csv    # [乙] Standardized compute ledger schema (tokens & GPU seconds)
├── scripts/                 # [Shared] Repo pre-push checker & SHA-256 manifest tool
├── src/
│   ├── common/              # [Shared] Seed, UTF-8 I/O, and data/prediction schemas
│   ├── data/                # [甲] Synthetic arithmetic generator & public dataset loaders
│   ├── eval/                # [甲] score.py (3-layer recovery metrics) & paired bootstrap/McNemar
│   ├── train/               # [乙] SFT / A / B / B_div / C distillation runners
│   └── rlvr/                # [乙] Stage-2 short-horizon Dr. GRPO / REINFORCE++ runners
└── tests/                   # [Shared / 甲] Unit tests (including 6 adversarial score.py tests)
```

---

## Quick Start

### 1. Environment Setup

```bash
# Create Python 3.10+ virtual environment (conda or venv)
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
# Optional on a fresh checkout only. Existing shell values take priority over .env.
# cp .env.example .env
```

### 2. Stage-0 End-to-End Verification (Local CPU, fresh output directory)

```bash
# 1. Generate 12-item Stage-0 paired smoke dataset
python -m src.data.generate_synth --mode sample12 --out-dir data/samples --seed 42

# 2. Verify teacher/student vocab alignment (use --teacher/--student on cloud GPU)
python -m src.train.verify_vocab --mock

# 3. Run end-to-end mock distillation smoke pipeline (generate -> teacher score -> chunked KL -> export)
python -m src.train.smoke_distill --mock --dataset data/samples/sample_12.jsonl --out-dir outputs/smoke_mock

# 4. Score exported predictions with 3-layer unbiased recovery metrics
python -m src.eval.score --dataset data/samples/sample_12.jsonl --predictions outputs/smoke_mock/predictions.jsonl
```

### 3. One-Click Safe Sync to GitHub (Mandatory Before Every Push)

```bash
# Runs check_repo.py (secrets, >5MB files, ruff, pytest) -> git commit -> pull --rebase -> push
python scripts/sync_github.py -m "feat: describe your update"
# On Windows, you can also double-click `sync_to_github.bat`
```

---

## Reproducibility Policy (Public Repo)

- **No weights or private billing in Git**: Model checkpoints are hosted separately (e.g., HuggingFace Hub / archival storage); `cost.csv` logs hardware-neutral metrics (`gen_tokens`, `teacher_fwd_tokens`, `sup_tokens`, `opt_steps`, `peak_vram_gb`, `gpu_seconds`).
- **Frozen datasets**: Every official dataset split is frozen prior to hyperparameter tuning and recorded via `scripts/make_manifest.py` (SHA-256 hashes).
- **Pre-registered seeds**: Main results use 3 fixed seeds (`42`, `123`, `2026`) with paired statistical tests (`McNemar` + 10,000-resample crossed seed/question paired bootstrap).

---

## Citation

*(To be updated upon paper acceptance/arXiv release.)*
