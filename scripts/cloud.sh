#!/usr/bin/env bash
# Run with bash, never source. Errors stop only this process.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
root=/root/gpufree-data
[[ "$PWD" == "$root"/distill-l40s ]] || { echo "Expected $root/distill-l40s"; exit 1; }
[[ "$(stat -c %d "$root")" != "$(stat -c %d /)" ]] || { echo 'Check data mount'; exit 1; }
export HF_HOME="$root/hf_cache" PIP_CACHE_DIR="$root/pip_cache" TMPDIR="$root/tmp"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 MPLBACKEND=Agg
unset HF_HUB_ENABLE_HF_TRANSFER
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR" results/cloud/logs
phase=${1:?Expected setup, pilot, stress, seed42, more, public, ablation, report or backup}
case "$phase" in
  setup|pilot|stress|seed42|more|public|ablation|report|backup) ;;
  *) echo "Unknown phase"; exit 2 ;;
esac
stamp=$(date +%Y%m%d-%H%M%S)
df -h "$root"
if [[ "$phase" == backup || "$phase" == setup ]]; then
  mkdir -p outputs/cloud
  exec 9>outputs/cloud/.lock
  flock -n 9 || { echo "Another cloud process is active"; exit 1; }
fi
if [[ "$phase" == backup ]]; then
  # Include completed steps, audit records, inputs and adapters. Omit caches and credentials.
  paths=(src scripts configs docs tests data/frozen data/samples requirements.txt requirements-cloud.txt pyproject.toml results/cloud)
  for p in outputs/cloud outputs/interrupted data/raw/public; do
    if [[ -d "$p" ]]; then paths+=("$p"); fi
  done
  name="distill-backup-$stamp.tar"
  [[ ! -e "$root/$name" ]] || exit 1
  tar --exclude=__pycache__ --exclude='.env*' --exclude='*.pem' --exclude='*.key' --exclude=local_notes -cf "$root/$name" "${paths[@]}"
  cd "$root"
  tar -tf "$name" >/dev/null
  sha256sum "$name" | tee "$name.sha256"
  echo "Backup ready: $name"
  exit 0
fi
if [[ "$phase" == setup ]]; then
  [[ $(df -Pk "$root" | awk 'END {print $4}') -ge 62914560 ]] || { echo "Need 60 GiB free"; exit 1; }
  python -c 'import sys,torch; print(torch.__version__,torch.version.cuda); sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) and torch.version.cuda and torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "Require Python 3.10-3.12 and CUDA BF16")'
  python -m venv --system-site-packages .venv
  py=.venv/bin/python
  "$py" -c 'import torch; print("torch=="+str(torch.__version__))' > results/cloud/torch-constraint.txt
  "$py" -m pip install -c results/cloud/torch-constraint.txt -r requirements-cloud.txt
  "$py" -m pip check > results/cloud/pip-check.txt || echo "Check environment warnings in results/cloud/pip-check.txt"
  "$py" -m scripts.check_cloud_deps
  "$py" -c 'import torch,transformers,peft,accelerate,datasets; from transformers import Qwen2ForCausalLM; print(torch.__version__,transformers.__version__,peft.__version__,accelerate.__version__,datasets.__version__)'
  "$py" -m pip list --format=freeze > results/cloud/versions.txt
  "$py" -m scripts.cloud_run check
  echo "Setup passed"
  exit 0
fi
[[ -x .venv/bin/python ]] || { echo 'Run setup first'; exit 1; }
if [[ "$phase" != report ]]; then
  nvidia-smi
fi
.venv/bin/python -u -m scripts.cloud_run "$phase" 2>&1 | tee "results/cloud/logs/$phase-$stamp.log"
