"""Preflight regression tests and offline validation of the Linux runner's command graph."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts import cloud_run as cloud
from scripts.build_runs_manifest import build_manifest
from src.eval.pilot_audit import evaluate_pilot_gates
from src.eval.score import detect_explicit_correction
from src.train.run_distill import _token_lr_scale


def test_gate_requires_positive_gpu_memory():
    t = dict(
        q_only=dict(final_acc=0.9, trunc_rate=0),
        bad_prefix=dict(final_acc=0.9, trunc_rate=0, error_prop_rate=0.1),
    )
    s = dict(q_only=dict(final_acc=0.5, trunc_rate=0))
    for peak in (None, -1, 0, 42.1, float("nan")):
        assert evaluate_pilot_gates([], t, s, peak_vram_gb=peak)["decision"] == "NO-GO"


def test_warmup_and_decay():
    assert _token_lr_scale(0.025, 0.05) == pytest.approx(0.5)
    assert _token_lr_scale(0.05, 0.05) == 1
    assert _token_lr_scale(0.5, 0.05) > _token_lr_scale(0.95, 0.05) > _token_lr_scale(1, 0.05) == 0


def test_contrast_alone_is_not_a_correction():
    assert detect_explicit_correction("1,198 -> 1,200", 1200, 1198)
    assert detect_explicit_correction("Correction: 1,200, not 1,198.", 1200, 1198)
    assert not detect_explicit_correction(
        "He had 30, but gave away 10, leaving 30 - 10 = 20.", 20, 18
    )


def test_ablation_is_separate_and_seeds_paired(tmp_path):
    def add(name, group, seed, loss="forward_kl"):
        d = tmp_path / name
        d.mkdir()
        (d / "run.yaml").write_text(
            yaml.safe_dump(
                dict(
                    stage="stage1_distill",
                    group=group,
                    seed=seed,
                    eval_dataset="test.jsonl",
                    loss_type=loss,
                )
            ),
            encoding="utf-8",
        )
        for f in ("scored.jsonl", "cost.csv"):
            (d / f).touch()

    add("first", "C", 123)
    add("second", "C", 42)
    add("third", "C", 42, "jsd")
    add("fourth", "C", 42, "reverse_kl")
    assert [
        Path(p).parent.name for p in build_manifest(tmp_path)["routes"]["C"]["stage1_scored"]
    ] == ["second", "first"]
    add("fifth", "B", 42)
    with pytest.raises(ValueError, match="Unpaired"):
        build_manifest(tmp_path)
    add("repeat", "C", 42)
    with pytest.raises(ValueError, match="duplicate"):
        build_manifest(tmp_path)


def test_marker_restart_and_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "OUT", tmp_path)
    monkeypatch.setattr(cloud, "fingerprint", lambda: "test")
    f = tmp_path / "result"
    calls = []

    def run(cmd, check):
        calls.append(cmd)
        f.write_text("ok", encoding="utf-8")

    monkeypatch.setattr(cloud.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="prerequisite"):
        cloud.run_step("x", "fake", [], [f], require=True)
    cloud.run_step("x", "fake", [], [f])
    cloud.run_step("x", "fake", [], [f])
    assert len(calls) == 1
    f.write_text("bad", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Changed"):
        cloud.run_step("x", "fake", [], [f])


def test_cloud_commands_parse_and_cover_all_routes(tmp_path, monkeypatch):
    cloud.check_data()
    calls = {}

    class Parsed(Exception):
        pass

    parse = argparse.ArgumentParser.parse_args

    def validate(label, module, args, artifacts, *, require=False):
        if require:
            assert label in calls
            return
        assert label not in calls
        calls[label] = module

        def stop(parser):
            parsed = parse(parser, list(map(str, args)))
            if hasattr(parsed, "mode") and not getattr(parsed, "filter_from", None):
                assert parsed.mode == "hf"
            raise Parsed

        with monkeypatch.context() as context:
            context.setattr(argparse.ArgumentParser, "parse_args", stop)
            with pytest.raises(Parsed):
                importlib.import_module(module).main()
        for p in artifacts:
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.name == "cost.csv":
                p.write_text("peak_vram_gb\n24\n", encoding="utf-8")
            if p.name == "pilot_gonogo_report.json":
                p.write_text(
                    json.dumps(dict(decision="GO", gates=[dict(passed=True)] * 4)), encoding="utf-8"
                )

    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        get_device_name=lambda i: "fixture",
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, __version__="fixture"))
    monkeypatch.setattr(cloud, "OUT", tmp_path / "o")
    monkeypatch.setattr(cloud, "TABLE", tmp_path / "t")
    monkeypatch.setattr(cloud, "PUBLIC", tmp_path / "p")
    monkeypatch.setattr(cloud, "run_step", validate)
    monkeypatch.setattr(
        cloud,
        "read_jsonl",
        lambda p: range(dict(zip(cloud.BENCHMARKS, [1319, 1000, 768], strict=True))[p.stem]),
    )
    monkeypatch.setattr(cloud, "report", lambda: None)
    for phase in cloud.PHASES:
        cloud.execute(phase)
    for prefix, count in [("pub_", 51), ("s1_", 15), ("s2_", 18), ("ablation_", 4), ("traj_", 12)]:
        assert sum(label.startswith(prefix) for label in calls) == count


def test_supplement_by_seed_and_split(tmp_path, monkeypatch):
    import csv

    monkeypatch.setattr(cloud, "TABLE", tmp_path)
    monkeypatch.setattr(cloud, "OUT", tmp_path)
    monkeypatch.setattr(cloud, "fingerprint", lambda: "test")
    markers = tmp_path / ".done"
    markers.mkdir()
    for seed, acc in [(42, 0.5), (123, 0.4), (2026, 0.6)]:
        d = tmp_path / f"pub_svamp_test_A_{seed}"
        d.mkdir()
        record = dict(group="A", eval_dataset="svamp_test.jsonl", seed=seed)
        metrics = {"q_only": {"n": 10, "final_acc": acc, "parse_fail_rate": 0}}
        summary = dict(metrics, by_split={"example": metrics})
        (d / "run.yaml").write_text(yaml.safe_dump(record), encoding="utf-8")
        (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        marker = {"source": "test", "outputs": cloud.signature(d.iterdir())}
        (markers / (d.name + ".json")).write_text(json.dumps(marker), encoding="utf-8")
    cloud.write_supplement()
    with (tmp_path / "supplement_summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["split"] for r in rows} == {"all", "example"}
    assert all(
        float(r["final_acc_mean"]) == 0.5 and float(r["final_acc_sd"]) == pytest.approx(0.1)
        for r in rows
    )
    assert all(r["error_prop_rate_mean"] == "" for r in rows)


def test_interrupted_job_archives_only_its_own_artifacts(tmp_path, monkeypatch):
    out = tmp_path / "cloud"
    monkeypatch.setattr(cloud, "OUT", out)
    monkeypatch.setattr(cloud, "fingerprint", lambda: "fixed")
    job = out / "pilot_U"
    job.mkdir(parents=True)
    path = job / "run.yaml"
    path.write_text("unowned")
    with pytest.raises(FileExistsError):
        cloud.run_step("pilot_U", "fake", [], [path])
    assert path.read_text() == "unowned"
    path.unlink()

    def fail(cmd, check):
        job.mkdir(exist_ok=True)
        path.write_text("partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(cloud.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        cloud.run_step("pilot_U", "fake", [], [path])
    with pytest.raises(RuntimeError, match="Changed"):
        cloud.run_step("pilot_U", "fake", ["new"], [path])

    def succeed(cmd, check):
        job.mkdir()
        path.write_text("done")

    monkeypatch.setattr(cloud.subprocess, "run", succeed)
    cloud.run_step("pilot_U", "fake", [], [path])
    assert path.read_text() == "done"
    assert [p.read_text() for p in (tmp_path / "interrupted").rglob("run.yaml")] == ["partial"]


def test_five_repo_rules_and_frozen_manifest_pin(tmp_path):
    from scripts.check_repo import MAX_FILE_BYTES, _inspect, frozen_checksums

    assert _inspect("configs/runs/x.yaml", 40, lambda: b"hf_" + b"x" * 30)
    assert _inspect("nested/.env.local", 0, bytes)
    assert _inspect("outputs/ckpt.bin", 0, bytes)
    assert _inspect("big", MAX_FILE_BYTES + 1, bytes)
    assert _inspect("src/x.py", 32, lambda: b"C:" + b"/Users/name/x")
    assert _inspect("local_notes/cost.csv", 1, bytes)
    assert _inspect("billing.png", 1, bytes)
    folder = tmp_path / "data/frozen/synth_v3"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text('{"files":[]}')
    with pytest.raises(ValueError, match="manifest"):
        frozen_checksums(tmp_path, "synth_v3")


def test_staged_secrets_checked_even_if_worktree_clean(tmp_path, monkeypatch):
    import subprocess

    from scripts import check_repo as guardian

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    sample = tmp_path / "settings.ini"
    sample.write_text("hf_" + "x" * 30)
    subprocess.run(["git", "add", "settings.ini"], check=True, cwd=tmp_path)
    sample.write_text("safe")
    monkeypatch.setattr(guardian, "ROOT", tmp_path)
    assert guardian.check_files_and_secrets(guardian.iter_repo_files()) == []
    issues = guardian.check_staged()
    assert len(issues) == 1 and "settings.ini" in issues[0] and "xxxx" not in issues[0]


def test_smoke_csv_rejects_wrong_stage_or_steps(tmp_path):
    from src.eval.pilot_audit import _read_peak_vram_from_cost_csv

    path = tmp_path / "cost.csv"
    for stage, steps in [("eval", 10), ("stage0_smoke_hf", 1), ("stage0_smoke_hf", 10)]:
        path.write_text(f"stage,loss_type,opt_steps,peak_vram_gb\n{stage},jsd,{steps},24.1\n")
        if steps == 10 and stage == "stage0_smoke_hf":
            assert _read_peak_vram_from_cost_csv(path) == 24.1
        else:
            with pytest.raises(ValueError):
                _read_peak_vram_from_cost_csv(path)


def test_dotenv_precedence_and_prefix_mode(tmp_path, monkeypatch):
    import os

    from src.common import env
    from src.common.prompting import format_chat_prompt

    monkeypatch.setattr(env, "_LOADED", False)
    monkeypatch.setenv("EXISTING_FOR_TEST", "shell")
    monkeypatch.delenv("NEW_FOR_TEST", raising=False)
    (tmp_path / ".env").write_text("NEW_FOR_TEST=fromfile\nEXISTING_FOR_TEST=file\n")
    try:
        assert env.load_project_env(tmp_path)
        assert os.environ["NEW_FOR_TEST"] == "fromfile"
        assert os.environ["EXISTING_FOR_TEST"] == "shell"
    finally:
        os.environ.pop("NEW_FOR_TEST", None)

    tok = SimpleNamespace(
        apply_chat_template=lambda msgs, **kw: msgs[-1]["content"] + "<assistant>"
    )
    opts = dict(tokenizer=tok, system_prompt="solve", question="q")
    assert format_chat_prompt(**opts, prefix_text=None) == "q<assistant>"
    assert format_chat_prompt(**opts, prefix_text="step").endswith("<assistant>step\n")
    assert (
        "step"
        in format_chat_prompt(**opts, prefix_text="step", prefix_mode="user_draft").split(
            "<assistant>"
        )[0]
    )
    with pytest.raises(ValueError, match="prefix_mode"):
        format_chat_prompt(**opts, prefix_mode="typo")
