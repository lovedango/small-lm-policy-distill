"""Offline integration covering the frozen contracts and the three-seed report matrix."""

import csv
import json

import pytest
import yaml

from scripts.aggregate_cost_ledger import aggregate_costs
from scripts.build_runs_manifest import build_manifest
from scripts.cloud_run import GROUPS
from src.common.io_utils import read_jsonl, write_jsonl
from src.data.generate_synth import generate_full_suite
from src.eval.build_paper_tables import build_tables_from_manifest
from src.eval.run_eval import run_mock_eval
from src.rlvr.run_rlvr import run_mock_rlvr
from src.train.generate_trajectories import filter_trajectories_cpu, generate_mock_trajectories
from src.train.run_distill import run_mock_distill


def test_three_seed_offline_smoke(tmp_path):
    data = generate_full_suite(
        tmp_path / "mini",
        seed=42,
        difficulty="hard",
        n_train=8,
        n_test_id=4,
        n_test_ood=4,
        n_valid=2,
        n_pilot=2,
        n_rlvr=8,
    )
    root = tmp_path / "output"
    tables = tmp_path / "tables"
    for role, group in [("student", "U"), ("teacher", "T")]:
        run_mock_eval(role=role, group=group, dataset_path=data["test"], out_dir=root / group)
    with pytest.raises(FileExistsError):
        run_mock_eval(dataset_path=data["test"], out_dir=root / "U")

    for seed in [42, 123, 2026]:
        pool = {g: root / "trajectories" / f"{g}_{seed}.jsonl" for g in GROUPS if g != "C"}
        for group in ("A", "B", "B_div"):
            generate_mock_trajectories(
                data["train"],
                pool[group],
                group=group,
                seed=seed,
                num_samples=4 if group == "B_div" else 1,
            )
        filter_trajectories_cpu(pool["A"], pool["SFT"], seed=seed)
        for group in ("U", *GROUPS):
            source = root / "U" if group == "U" else root / f"s1_{group}_{seed}"
            if group != "U":
                run_mock_distill(
                    group=group,
                    loss_type="forward_kl",
                    train_dataset=data["train"],
                    eval_dataset=data["test"],
                    seed=seed,
                    target_sup_tokens=129,
                    trajectories_path=pool.get(group),
                    out_dir=source,
                )
            run_mock_rlvr(
                algorithm="dr_grpo",
                init_group=group,
                seed=seed,
                rlvr_dataset=data["rlvr_train"],
                eval_dataset=data["test"],
                out_dir=root / f"s2_{group}_{seed}",
                pre_predictions=source / "predictions.jsonl",
                total_rollout_budget=64,
            )

    manifest = build_manifest(root)
    assert len(manifest["routes"]) == 7
    payload = build_tables_from_manifest(manifest, tables, n_resamples=500)
    assert set(payload["by_split"]) == {"test_id", "test_ood"}
    assert len(payload["paired_stats"]) == 24
    assert all(
        p["seeds"] == [42, 123, 2026] and len(p["mcnemar_p_values_by_seed"]) == 3
        for p in payload["paired_stats"]
    )
    stage2 = json.loads((tables / "table3_exploratory_paired.json").read_text())
    assert len(stage2) == 6
    strata = json.loads((tables / "exploratory_by_split.json").read_text())
    assert len(strata) == 60
    assert {r["split"] for r in strata} == {"test_id", "test_ood"}
    assert all(r["n_questions"] == 4 and "holm_adjusted_p" in r for r in strata)
    ledger = tables / "ledger.csv"
    assert aggregate_costs(root, ledger) == 47
    with ledger.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    inherited = [r for r in rows if r["stage"] == "stage1_offline_gen" and r["group"] == "SFT"]
    assert len(inherited) == 3 and all(float(r["unique_compute_seconds"]) == 0 for r in inherited)
    print(
        "PASS: 3 seeds, 2 baselines, 12 pools, 15 Stage-1, 18 RLVR, 47 cost rows, 24+6 comparisons, 60 ID/OOD tests"
    )

    # Deliberately reorder a complete route including its cost files.
    spec = manifest["routes"]["B"]
    for field in ("stage1_scored", "stage1_cost"):
        spec[field].reverse()
    with pytest.raises(ValueError, match="seeds"):
        build_tables_from_manifest(manifest, tables, n_resamples=20)
    rec_path = root / "s2_B_42" / "run.yaml"
    rec = yaml.safe_load(rec_path.read_text(encoding="utf-8"))
    rec["pre_rlvr"]["run_id"] = "wrong"
    rec_path.write_text(yaml.safe_dump(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="source"):
        build_manifest(root)
    rec["rlvr"]["sampled_question_ids_sha256"] = "wrong"
    rec_path.write_text(yaml.safe_dump(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="prompts"):
        build_manifest(root)


def test_null_metrics_and_split_alignment(tmp_path):
    data = generate_full_suite(
        tmp_path / "mini",
        seed=42,
        difficulty="hard",
        n_train=4,
        n_test_id=2,
        n_test_ood=2,
        n_valid=2,
        n_pilot=2,
        n_rlvr=4,
    )
    root = tmp_path / "outputs"
    for role, group in [("student", "U"), ("teacher", "T")]:
        run_mock_eval(role=role, group=group, dataset_path=data["test"], out_dir=root / group)
        path = root / group / "scored.jsonl"
        rows = read_jsonl(path)
        for r in rows:
            r["error_propagated"] = None
        write_jsonl(path, rows)
    manifest = build_manifest(root)
    payload = build_tables_from_manifest(manifest, tmp_path)
    assert all(r["bad_error_prop"] is None for r in payload["routes"])
    assert "—" in (tmp_path / "table2_main_distill.md").read_text(encoding="utf-8")
    rows[0]["split"] = "bogus"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="strata"):
        build_tables_from_manifest(manifest, tmp_path)
    write_jsonl(path, rows + [rows[1]])
    with pytest.raises(ValueError, match="Duplicate"):
        build_tables_from_manifest(manifest, tmp_path)


def test_held_out_rows_and_frozen_overwrites_blocked(tmp_path):
    from src.common.io_utils import training_rows

    data = tmp_path / "v"
    path = data / "train.jsonl"
    for split in (
        "pilot",
        "test_id",
        "test_ood",
        "valid",
        "rlvr_train",
        "gsm8k_test",
        "svamp_test",
    ):
        write_jsonl(path, [dict(question_id="one", condition="q_only", split=split)])
        with pytest.raises(ValueError, match="Evaluation splits"):
            training_rows(path, stage="train")
    (data / "manifest.json").write_text("{}")
    with pytest.raises(FileExistsError):
        generate_full_suite(data, seed=42)
    with pytest.raises(FileExistsError):
        write_jsonl(path, [])
    assert len(read_jsonl(path)) == 1
