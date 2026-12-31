"""GPUFree staged runner. Run from the project root via python -m scripts.cloud_run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import yaml

from scripts.aggregate_cost_ledger import aggregate_costs
from scripts.build_runs_manifest import build_manifest
from scripts.check_repo import frozen_checksums
from src.common.io_utils import read_jsonl, sha256_file
from src.eval.build_paper_tables import build_tables_from_manifest
from src.eval.plot_paper_figures import render_figures

DATA = Path("data/frozen/synth_v3")
PUBLIC = Path("data/raw/public")
OUT = Path("outputs/cloud")
TABLE = Path("results/cloud/tables")
GROUPS = ("SFT", "A", "B", "B_div", "C")
BENCHMARKS = ("gsm8k_test", "svamp_test", "gsm8k_bad_prefix")
PHASES = ("check", "pilot", "stress", "seed42", "more", "public", "ablation", "report")
BASE = Path("configs/base.yaml")
RL = Path("configs/rlvr_drgrpo_template.yaml")


def fingerprint():
    files = [
        BASE,
        RL,
        DATA / "manifest.json",
        Path("requirements-cloud.txt"),
        Path("requirements.txt"),
        Path(__file__),
    ]
    # Command arguments are recorded separately. Formatting a table must not invalidate training.
    reporting = {"plot_paper_figures.py", "build_paper_tables.py", "stats.py"}
    files += sorted(p for p in Path("src").rglob("*.py") if p.name not in reporting)
    deps = [version(k) for k in ("torch", "transformers", "peft", "accelerate", "datasets")]
    return hashlib.sha256(("".join(sha256_file(p) for p in files) + str(deps)).encode()).hexdigest()


def check_data():
    frozen_checksums(Path("."), "synth_v3")
    print("PASS: synth_v3 checksums")


def signature(paths):
    return {p.as_posix(): sha256_file(p) for p in paths}


def run_step(label, module, args, artifacts, *, require=False):
    """A failed run never creates a completion marker. Never skip changed artifacts."""
    marker = OUT / ".done" / (label + ".json")
    cmd = [sys.executable, "-m", module, *map(str, args)]
    info = {"command": cmd, "source": fingerprint()}
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved != dict(info, outputs=signature(artifacts)):
            raise RuntimeError(
                f"Changed inputs or outputs: {label}. Use a fresh project directory."
            )
        (OUT / ".pending" / marker.name).unlink(missing_ok=True)
        print("Verified", label, flush=True)
        return
    if require:
        raise RuntimeError(f"Missing successful prerequisite: {label}")
    # Only a matching pending job may archive its partial outputs on retry.
    # Unowned paths, completed jobs and changed inputs are never overwritten.
    pending = OUT / ".pending" / (label + ".json")
    pending.parent.mkdir(parents=True, exist_ok=True)
    expected = dict(info, artifacts=[p.as_posix() for p in artifacts])
    targets = [OUT / label] if (OUT / label / "run.yaml") in artifacts else artifacts
    existing = [
        p
        for p in targets
        if p.is_symlink() or (p.exists() and (not p.is_dir() or any(p.iterdir())))
    ]
    if any(p.is_symlink() for p in existing):
        raise ValueError("Refusing to reuse linked output")
    if pending.exists():
        if json.loads(pending.read_text(encoding="utf-8")) != expected:
            raise RuntimeError(f"Changed interrupted job: {label}")
        if existing:
            archive = OUT.parent / "interrupted" / f"{label}-{uuid4().hex}"
            archive.mkdir(parents=True)
            for path in existing:
                path.rename(archive / path.name)
            print("Archived partial artifacts", archive, flush=True)
    else:
        if existing:
            raise FileExistsError(f"Refusing to overwrite unowned artifacts: {existing}")
        tmp = pending.with_suffix(".tmp")
        tmp.write_text(json.dumps(expected, indent=2), encoding="utf-8")
        tmp.replace(pending)
    print("Starting", label, flush=True)
    subprocess.run(cmd, check=True)
    if any(not p.is_file() or not p.stat().st_size for p in artifacts):
        raise RuntimeError(f"Empty or missing artifact: {label}")
    marker.parent.mkdir(parents=True, exist_ok=True)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(info, outputs=signature(artifacts)), indent=2), encoding="utf-8")
    tmp.replace(marker)
    pending.unlink()


def execute(phase):
    check_data()
    if phase == "check":
        return
    if phase != "report":
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 required")
        print(torch.cuda.get_device_name(0), torch.__version__)
    TABLE.mkdir(parents=True, exist_ok=True)
    pilot = DATA / "pilot.jsonl"
    test = DATA / "test.jsonl"
    train = DATA / "train.jsonl"
    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    rl_cfg = yaml.safe_load(RL.read_text(encoding="utf-8"))
    seeds_all = cfg["seeds"]["preregistered_main"]
    if (
        seeds_all != [42, 123, 2026]
        or cfg["seeds"]["pilot_seed"] != 42
        or rl_cfg["seeds"] != seeds_all
        or rl_cfg["init_routes"] != ["U", *GROUPS]
        or rl_cfg["algorithm"] != "dr_grpo"
        or Path(cfg["paths"]["frozen_data_dir"]) != DATA
    ):
        raise ValueError("Cloud protocol and preregistered configuration disagree")
    target = cfg["distillation"]["target_supervised_tokens"]
    prior = phase != "pilot"
    vocab = TABLE / "vocab.json"
    run_step(
        "vocab",
        "src.train.verify_vocab",
        [
            "--teacher",
            cfg["models"]["teacher_id"],
            "--student",
            cfg["models"]["student_id"],
            "--out",
            vocab,
        ],
        [vocab],
        require=prior,
    )

    def job(name, module, args, *, require=False, adapter=False, plasticity=False):
        d = OUT / name
        files = ["run.yaml", "cost.csv", "predictions.jsonl"]
        if module != "src.train.smoke_distill":
            files += ["scored.jsonl", "summary.json"]
        if adapter:
            files += ["adapter/adapter_config.json", "adapter/adapter_model.safetensors"]
        if plasticity:
            files.append("plasticity.json")
        if module == "src.train.run_distill" and args[args.index("--group") + 1] == "C":
            files.append("trajectory_audit.jsonl")
        run_step(
            name,
            module,
            ["--mode", "hf", *args, "--out-dir", d],
            [d / f for f in files],
            require=require,
        )
        return d

    def evaluate(name, group, dataset, seed=42, adapter=None, require=False):
        args = [
            "--config",
            BASE,
            "--group",
            group,
            "--role",
            "teacher" if group == "T" else "student",
            "--dataset",
            dataset,
            "--seed",
            seed,
        ]
        if adapter:
            args += ["--adapter-dir", adapter]
        return job(name, "src.eval.run_eval", args, require=require)

    teacher = evaluate("pilot_T", "T", pilot, require=prior)
    student = evaluate("pilot_U", "U", pilot, require=prior)
    smoke = job(
        "pilot_smoke",
        "src.train.smoke_distill",
        [
            "--config",
            BASE,
            "--loss-type",
            "jsd",
            "--steps",
            10,
            "--batch-size",
            cfg["distillation"]["batch_size"],
            "--max-new-tokens",
            cfg["prompting"]["max_new_tokens_synth"],
            "--dataset",
            pilot,
        ],
        require=prior,
    )
    gate = TABLE / "pilot_gonogo_report.json"
    run_step(
        "pilot_gate",
        "src.eval.pilot_audit",
        [
            "--dataset",
            pilot,
            "--teacher-preds",
            teacher / "predictions.jsonl",
            "--student-preds",
            student / "predictions.jsonl",
            "--smoke-cost-csv",
            smoke / "cost.csv",
            "--out-md",
            gate.with_suffix(".md"),
            "--out-json",
            gate,
        ],
        [gate, gate.with_suffix(".md")],
        require=prior,
    )
    result = json.loads(gate.read_text(encoding="utf-8"))
    if (
        result["decision"] != "GO"
        or len(result["gates"]) != 4
        or not all(g["passed"] for g in result["gates"])
    ):
        raise RuntimeError("NO-GO")
    if phase == "pilot":
        return

    def distill(name, group, seed, loss="forward_kl", traj=None, require=False, stress=False):
        args = [
            "--config",
            BASE,
            "--group",
            group,
            "--loss-type",
            loss,
            "--train-dataset",
            train,
            "--eval-dataset",
            pilot if stress else test,
            "--target-sup-tokens",
            1024 if stress else target,
            "--seed",
            seed,
        ]
        if traj:
            args += ["--trajectories", traj]
        return job(name, "src.train.run_distill", args, adapter=True, require=require)

    def rlvr(name, group, seed, source, require=False, stress=False):
        args = [
            "--config",
            RL,
            "--base-config",
            BASE,
            "--algorithm",
            "dr_grpo",
            "--init-group",
            group,
            "--rlvr-dataset",
            DATA / "rlvr_train.jsonl",
            "--eval-dataset",
            pilot if stress else test,
            "--pre-predictions",
            source / "predictions.jsonl",
            "--seed",
            seed,
        ]
        if group != "U":
            args += ["--init-adapter", source / "adapter"]
        if stress:
            args += ["--total-rollouts", 128]
        return job(name, "src.rlvr.run_rlvr", args, adapter=True, plasticity=True, require=require)

    prior = phase != "stress"
    small = distill("stress_C", "C", 42, stress=True, require=prior)
    small_rl = rlvr("stress_rlvr", "C", 42, small, stress=True, require=prior)
    for d in [teacher, student, smoke, small, small_rl]:
        with (d / "cost.csv").open(encoding="utf-8") as f:
            peak = float(next(csv.DictReader(f))["peak_vram_gb"])
        print(d, peak, "GiB")
        if not 0 < peak <= 42:
            raise RuntimeError(f"NO-GO: {d} VRAM")
    if phase == "stress":
        return

    baseline = evaluate("baseline_U", "U", test, require=phase != "seed42")
    evaluate("baseline_T", "T", test, require=phase != "seed42")
    seeds = [42] if phase == "seed42" else [42, 123, 2026]
    for seed in seeds:
        prior = phase != ("seed42" if seed == 42 else "more")
        pool = {}
        for group in ("A", "SFT", "B", "B_div"):
            path = OUT / "trajectories" / f"{group}_{seed}.jsonl"
            args = ["--group", group, "--out", path, "--seed", seed]
            if group == "SFT":
                args += ["--filter-from", pool["A"]]
            else:
                args += [
                    "--mode",
                    "hf",
                    "--config",
                    BASE,
                    "--dataset",
                    train,
                    "--num-samples",
                    4 if group == "B_div" else 1,
                ]
            run_step(
                f"traj_{group}_{seed}",
                "src.train.generate_trajectories",
                args,
                [path, path.with_suffix(".meta.json"), path.with_suffix(".cost.csv")],
                require=prior,
            )
            pool[group] = path
        sources = {"U": baseline}
        for group in GROUPS:
            sources[group] = distill(
                f"s1_{group}_{seed}", group, seed, traj=pool.get(group), require=prior
            )
        for group, src in sources.items():
            rlvr(f"s2_{group}_{seed}", group, seed, src, require=prior)
    verify_extensions = phase == "report"

    def completed_suite(prefix, size):
        count = len(list((OUT / ".done").glob(prefix + "*.json")))
        if count not in (0, size) or any((OUT / ".pending").glob(prefix + "*.json")):
            raise RuntimeError(f"Partial supplementary suite: {prefix} {count}/{size}")
        return count == size

    if phase == "ablation" or (verify_extensions and completed_suite("ablation_", 4)):
        for group in ("B_div", "C"):
            for loss in ("reverse_kl", "jsd"):
                traj = OUT / "trajectories/B_div_42.jsonl" if group == "B_div" else None
                distill(
                    f"ablation_{group}_{loss}", group, 42, loss, traj, require=verify_extensions
                )
    if phase == "public" or (verify_extensions and completed_suite("pub_", 51)):
        paths = [PUBLIC / f"{b}.jsonl" for b in BENCHMARKS]
        run_step(
            "public_data",
            "src.data.load_public",
            ["--benchmark", "all", "--svamp-split", "train+test", "--out-dir", PUBLIC],
            paths,
            require=verify_extensions,
        )
        for data, expected in zip(paths, [1319, 1000, 768], strict=True):
            if len(read_jsonl(data)) != expected:
                raise ValueError(f"Check dataset version and parsing: {data}")
            for group in ("U", "T"):
                evaluate(f"pub_{data.stem}_{group}", group, data, require=verify_extensions)
            for seed in seeds:
                for group in GROUPS:
                    evaluate(
                        f"pub_{data.stem}_{group}_{seed}",
                        group,
                        data,
                        seed,
                        OUT / f"s1_{group}_{seed}/adapter",
                        require=verify_extensions,
                    )
    if phase == "report":
        report()


def report():
    markers = {p.stem for p in (OUT / ".done").glob("*.json")}
    verified = set()
    for marker in (OUT / ".done").glob("*.json"):
        verified.update(json.loads(marker.read_text(encoding="utf-8"))["outputs"])
    for cost in OUT.rglob("*cost.csv"):
        if cost.as_posix() not in verified:
            raise RuntimeError(f"Unverified cost file: {cost}")
    for config in OUT.rglob("run.yaml"):
        if config.parent.name not in markers or config.parent.parent != OUT:
            raise RuntimeError(f"Unverified result in cloud outputs: {config}")
    manifest = build_manifest(OUT)
    routes = manifest["routes"]
    if set(routes) != {"U", "T", *GROUPS}:
        raise RuntimeError("Incomplete route matrix")
    for group, row in routes.items():
        if len(row["stage1_scored"]) != (1 if group in ("U", "T") else 3):
            raise RuntimeError(f"Missing Stage 1: {group}")
        if group != "T" and len(row.get("stage2_plasticity", [])) != 3:
            raise RuntimeError(f"Missing Stage 2: {group}")
    (TABLE / "runs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    aggregate_costs(OUT, TABLE / "cost_ledger.csv")
    payload = build_tables_from_manifest(manifest, TABLE)
    render_figures(payload, TABLE.parent / "figures")
    write_supplement()


def write_supplement():
    import statistics

    fields = [
        "final_acc",
        "strict_recovery_rate",
        "error_prop_rate",
        "explicit_corr_rate",
        "trunc_rate",
        "parse_fail_rate",
    ]
    rows = []
    groups = {}
    for marker in sorted((OUT / ".done").glob("*.json")):
        if not marker.stem.startswith(("pub_", "ablation_")):
            continue
        d = OUT / marker.stem
        info = json.loads(marker.read_text(encoding="utf-8"))
        if info["source"] != fingerprint() or info["outputs"] != signature(
            map(Path, info["outputs"])
        ):
            raise ValueError(f"Invalid supplementary artifacts: {d}")
        rec = yaml.safe_load((d / "run.yaml").read_text(encoding="utf-8"))
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        splits = summary.pop("by_split", {})
        for split, data in {"all": summary, **splits}.items():
            for cond, metrics in data.items():
                key = (rec["eval_dataset"], split, rec["group"], rec.get("loss_type", "eval"), cond)
                values = [metrics.get(name) for name in fields]
                rows.append([d.name, rec["seed"], *key, metrics["n"], *values])
                by_seed = groups.setdefault(key, {})
                if rec["seed"] in by_seed:
                    raise ValueError(f"Duplicate supplementary seed: {key}")
                by_seed[rec["seed"]] = values
    headers = ["dataset", "split", "group", "loss_type", "condition"]
    with (TABLE / "supplement.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "seed", *headers, "n", *fields])
        writer.writerows(rows)
    with (TABLE / "supplement_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [*headers, "seeds", *[name + suffix for name in fields for suffix in ("_mean", "_sd")]]
        )
        for key, by_seed in sorted(groups.items()):
            expected = {42, 123, 2026} if key[3] == "eval" and key[2] in GROUPS else {42}
            if set(by_seed) != expected:
                raise ValueError(f"Incomplete supplementary seeds: {key}")
            stats = []
            for col in zip(*by_seed.values(), strict=True):
                vals = [v for v in col if v is not None]
                if vals and len(vals) != len(by_seed):
                    raise ValueError(f"Partially missing supplementary metric: {key}")
                stats += [
                    statistics.mean(vals) if vals else None,
                    statistics.stdev(vals) if len(vals) > 1 else None,
                ]
            writer.writerow([*key, len(by_seed), *stats])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    phase = parser.parse_args().phase
    if phase == "check":
        check_data()
        return
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ.setdefault("MPLBACKEND", "Agg")
        execute(phase)
        print("Completed", phase)


if __name__ == "__main__":
    main()
