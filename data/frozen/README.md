# Frozen Dataset Directory (`data/frozen/`)

1. **Freeze Rule**: 甲 must finalize and freeze `train.jsonl`, `valid.jsonl`, `test.jsonl`, and `rlvr_train.jsonl` **before** viewing any official test results or tuning hyperparameters.
2. **Hash Verification**: Whenever a dataset version is frozen, run:
   ```bash
   python scripts/make_manifest.py --dir data/frozen --out data/frozen/manifest.json
   ```
3. **Never Overwrite Frozen Files**: If a bug is discovered after freezing, create a new version folder (e.g. `data/frozen/v2_1/`) and record the reason in `docs/HANDOFF_CHECKLIST.md`.
4. **Public Repo Size Rule**: Keep individual committed JSONL files under `5 MB`. If a benchmark file exceeds `5 MB`, store only the deterministic generator script, fixed sample IDs, and `manifest.json` in Git.
