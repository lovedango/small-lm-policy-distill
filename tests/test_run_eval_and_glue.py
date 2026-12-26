"""End-to-end tests for run_eval.py, CPU SFT filtering, manifest/ledger builders, and RLVR guards."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from scripts.aggregate_cost_ledger import aggregate_costs
from scripts.build_runs_manifest import build_manifest
from src.data.generate_synth import generate_full_suite
from src.eval.build_paper_tables import build_tables_from_manifest
from src.eval.plot_paper_figures import render_figures
from src.eval.run_eval import run_mock_eval
from src.rlvr.run_rlvr import run_hf_rlvr, run_mock_rlvr
from src.train.generate_trajectories import filter_trajectories_cpu, generate_mock_trajectories
from src.train.run_distill import run_mock_distill


def test_cpu_sft_filtering_from_route_a_trajectories(tmp_path: Path) -> None:
    suite = generate_full_suite(tmp_path / "synth", seed=42, difficulty="hard", n_train=8, n_valid=4, n_test_id=4, n_test_ood=4, n_rlvr=8, n_pilot=4)
    traj_a = tmp_path / "traj_A.jsonl"
    meta_a = generate_mock_trajectories(suite["train"], traj_a, group="A", num_samples=1, seed=42)
    assert (tmp_path / "traj_A.cost.csv").is_file()
    assert meta_a["attempted_gen_tokens"] > 0

    traj_sft = tmp_path / "traj_SFT.jsonl"
    meta_sft = filter_trajectories_cpu(traj_a, traj_sft, group="SFT")
    assert meta_sft["num_trajectories"] == 8
    assert meta_sft["attempted_gen_tokens"] == meta_a["attempted_gen_tokens"]
    assert (tmp_path / "traj_SFT.cost.csv").is_file()


def test_full_pipeline_manifest_ledger_tables_and_figures(tmp_path: Path) -> None:
    suite = generate_full_suite(tmp_path / "synth", seed=42, difficulty="hard", n_train=8, n_valid=4, n_test_id=4, n_test_ood=4, n_rlvr=8, n_pilot=4)
    outputs_dir = tmp_path / "outputs"
    cfg_dir = tmp_path / "configs_runs"

    # Evaluate baselines U & T via standalone run_eval
    eval_u = run_mock_eval(dataset_path=suite["test"], out_dir=outputs_dir / "eval_U_test", role="student", group="U", export_config_dir=cfg_dir)
    run_mock_eval(dataset_path=suite["test"], out_dir=outputs_dir / "eval_T_test", role="teacher", group="T", export_config_dir=cfg_dir)

    # Run Stage-1 A, B, B_div, C
    s1_b = run_mock_distill(
        group="B", loss_type="forward_kl", train_dataset=suite["train"], eval_dataset=suite["test"],
        out_dir=outputs_dir / "s1_B_fkl_s42", export_config_dir=cfg_dir, seed=42, target_sup_tokens=128,
    )
    run_mock_distill(
        group="A", loss_type="forward_kl", train_dataset=suite["train"], eval_dataset=suite["test"],
        out_dir=outputs_dir / "s1_A_fkl_s42", export_config_dir=cfg_dir, seed=42, target_sup_tokens=128,
    )

    # Run Stage-2 RLVR for U & B with pre-predictions
    run_mock_rlvr(
        algorithm="dr_grpo", init_group="U", rlvr_dataset=suite["rlvr_train"], eval_dataset=suite["test"],
        out_dir=outputs_dir / "s2_U_drgrpo_s42", pre_predictions=Path(eval_u["predictions_path"]), export_config_dir=cfg_dir,
    )
    run_mock_rlvr(
        algorithm="dr_grpo", init_group="B", rlvr_dataset=suite["rlvr_train"], eval_dataset=suite["test"],
        out_dir=outputs_dir / "s2_B_drgrpo_s42", pre_predictions=Path(s1_b["predictions_path"]), export_config_dir=cfg_dir,
    )

    # Verify unique run_id YAML export (no overwrite!)
    exported_yamls = list(cfg_dir.glob("*.yaml"))
    assert len(exported_yamls) == 6

    # Auto-build manifest & cost ledger
    manifest = build_manifest(outputs_dir, eval_stem="test")
    assert {"U", "T", "A", "B"}.issubset(set(manifest["routes"].keys()))

    ledger_csv = tmp_path / "tables" / "cost_ledger.csv"
    n_cost = aggregate_costs(outputs_dir, ledger_csv)
    assert n_cost == 6
    assert ledger_csv.is_file()

    # Build IEEE tables (including test_id vs test_ood split table) & render figures with Teacher T present
    payload = build_tables_from_manifest(manifest, tmp_path / "tables", n_resamples=300, seed=42)
    assert (tmp_path / "tables" / "table2_by_split.md").is_file()
    assert (tmp_path / "tables" / "table3_rlvr_and_cost.tex").is_file()

    if importlib.util.find_spec("matplotlib") is not None:
        saved = render_figures(payload, tmp_path / "figures")
        assert len(saved) == 4


def test_run_hf_rlvr_rejects_missing_adapter_strictly(tmp_path: Path) -> None:
    dummy = tmp_path / "d.jsonl"
    dummy.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MUST specify --init-adapter"):
        run_hf_rlvr(
            config_path=Path("configs/rlvr_drgrpo_template.yaml"),
            base_config_path=Path("configs/base.yaml"),
            algorithm="dr_grpo",
            init_group="B_div",
            init_adapter_dir=None,
            pre_predictions=None,
            export_config_dir=None,
            rlvr_dataset=dummy,
            eval_dataset=dummy,
            out_dir=tmp_path / "out",
            seed=42,
        )
    with pytest.raises(FileNotFoundError, match="not found"):
        run_hf_rlvr(
            config_path=Path("configs/rlvr_drgrpo_template.yaml"),
            base_config_path=Path("configs/base.yaml"),
            algorithm="dr_grpo",
            init_group="B_div",
            init_adapter_dir=tmp_path / "nonexistent_adapter",
            pre_predictions=None,
            export_config_dir=None,
            rlvr_dataset=dummy,
            eval_dataset=dummy,
            out_dir=tmp_path / "out",
            seed=42,
        )
