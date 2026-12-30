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
