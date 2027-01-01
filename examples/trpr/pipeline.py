"""Single entry point for the fixed TrpR–melatonin example. Requires Python 3.11+."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.trpr import cofold, runtime
from examples.trpr.af3_jobs import (
    digest,
    json_out,
    load,
    protein_requests,
    run_batch,
    table,
)
from examples.trpr.runtime import HERE

STAGES = ("design", "precursor", "inverse", "final", "geometry", "dna", "report")


def seal(files, root):
    result = {}
    for path in sorted(files):
        if not path.is_file():
            raise ValueError(f"Missing stage output {path}")
        result[str(path.relative_to(root))] = digest(path)
    return result


def stage_files(root, stage):
    if stage in ("design", "inverse"):
        folder = root / ("designed" if stage == "design" else "inverse")
        files = [
            folder / "af3_manifest.json",
            folder / "summary.json",
            *sorted((folder / "af3_inputs").glob("*.json")),
        ]
        if stage == "design":
            files.extend([folder / "selected.json", folder / "scores.json"])
        else:
            files.extend(
                [folder / "products.json", folder / "draws.json", folder / "parent_status.json"]
            )
        return files
    if stage in ("precursor", "final", "dna"):
        folder = root / (stage + "_af3")
        return [
            p
            for pattern in (
                "*/*_data.json",
                "*/*_ranking_scores.csv",
                "*/seed-*_sample-*/*_model.cif",
                "*/seed-*_sample-*/*_summary_confidences.json",
            )
            for p in folder.glob(pattern)
        ]
    if stage == "geometry":
        return [root / "inverse/af3_evaluation" / f for f in ("ranking.csv", "all_metrics.csv")]
    if stage == "report":
        return [
            root / "results" / f
            for f in (
                "summary.json",
                "geometry.csv",
                "comparison.csv",
                "models.csv",
                "paired.csv",
                "leading-pairs.csv",
                "wt.csv",
            )
        ]
    return []


def describe(root):
    data = load(root / "status.json")
    stage = data["stage"]
    if stage in ("precursor", "final", "dna") and data["status"] != "COMPLETED":
        data["ranking_files"] = sum(1 for _ in (root / (stage + "_af3")).glob("*/*_ranking_scores.csv"))
    return data


def archive_partial(root, *paths):
    destination = root / "interrupted" / uuid4().hex
    for relative in paths:
        path = root / relative
        if path.exists():
            destination.mkdir(parents=True, exist_ok=True)
            path.rename(destination / path.name)


def execute(root, cfg, resume):
    """Check provenance before resuming. Only a successful stage is committed."""
    import fcntl

    identity = runtime.signature(cfg)
    if not resume:
        root.mkdir(exist_ok=False, parents=True)
    elif not (root / "run.json").is_file():
        raise ValueError("No run.json found. Resume only a pipeline-created output directory.")
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is using this study directory") from None
        manifest = root / "run.json"
        if resume:
            record = load(manifest)
            if record["signature"] != identity:
                raise ValueError(
                    "Code, data, runtimes or weights changed. Use a fresh output directory."
                )
        else:
            record = dict(signature=identity, completed={})
            json_out(manifest, record)
        done = record["completed"]
        if list(done) != list(STAGES[: len(done)]):
            raise ValueError("Invalid completion order in run.json")
        for stage, info in done.items():
            if seal(stage_files(root, stage), root) != info["files"]:
                raise ValueError(f"Committed output changed in {stage}. Use a new directory.")

        def progress(stage, status="RUNNING", **fields):
            event = dict(
                status=status,
                stage=stage,
                completed=list(done),
                updated_utc=datetime.now(timezone.utc).isoformat(),
                **fields,
            )
            json_out(root / "status.json", event)
            print(f"[{STAGES.index(stage) + 1}/{len(STAGES)}] {stage} {status}", fields, flush=True)

        for stage in STAGES:
            if stage in done:
                continue
            progress(stage)
            try:
                metrics = step(stage, root, cfg, progress)
                done[stage] = dict(metrics=metrics, files=seal(stage_files(root, stage), root))
                json_out(manifest, record)
            except (Exception, KeyboardInterrupt) as exc:
                progress(stage, status="STOPPED", message=str(exc) or type(exc).__name__)
                raise
        progress("report", status="COMPLETED", results=str(root / "results"))
        return load(root / "results/summary.json")


def step(stage, root, cfg, progress):
    if stage == "design":
        archive_partial(root, "designed")
        runtime.run_child(cfg, "hl", [HERE / "run.py", "--output", root / "designed"])
        status = load(root / "designed/summary.json")
        jobs = protein_requests(root / "designed")
        if (
            status.get("status") != "COMPLETED"
            or status.get("candidate_count") != 13
            or len(jobs) != 42
        ):
            raise ValueError("Incomplete TrpR parent cohort")
        return dict(parents=13)
    if stage == "inverse":
        archive_partial(root, "dual_inputs", "inverse")
        runtime.run_child(
            cfg, "laser", [HERE / "inverse/run.py", root, "--lasermpnn", cfg["laser_root"]]
        )
        report = load(root / "inverse/summary.json")
        jobs = protein_requests(root / "inverse")
        if (
            not report["completed"]
            or report["processed_parents"] != 13
            or not report["unique_products"]
            or len(jobs) != 3 * (report["unique_products"] + 1)
        ):
            raise ValueError("Incomplete inverse-folding result")
        return dict(products=report["unique_products"], draws=report["draws"])
    if stage == "geometry":
        archive_partial(root, "inverse/af3_evaluation")
        runtime.run_child(
            cfg,
            "laser",
            [HERE / "refold.py", "evaluate", root / "inverse", "--predictions", root / "final_af3"],
        )
        ranked = table(root / "inverse/af3_evaluation/ranking.csv")
        cofold.select_rows(ranked, load(root / "inverse/products.json"))
        return dict(geometry_leader=ranked[0]["name"])
    if stage == "report":
        archive_partial(root, "results")
        out = root / "results"
        result = cofold.summarize_cases(root, cofold.requests(root), out)
        ranked = table(root / "inverse/af3_evaluation/ranking.csv")
        cofold.save_table(out / "geometry.csv", ranked)
        result.update(
            products=len(ranked),
            geometry_leader=ranked[0]["name"],
            interpretation="ipTM measures predicted interface confidence. The state-specific templates and ligand both change.",
        )
        json_out(out / "summary.json", result)
        return result
    if stage not in ("precursor", "final", "dna"):
        raise ValueError(stage)
    if stage == "dna":
        jobs = {d["name"]: d for _, _, _, d in cofold.requests(root)}
    else:
        jobs = protein_requests(root / ("designed" if stage == "precursor" else "inverse"))
    models = run_batch(
        root,
        stage,
        jobs,
        384 if stage == "dna" else 256,
        lambda source, out, bucket: runtime.predict(cfg, source, out, bucket),
        progress,
    )
    return dict(cases=len(jobs), models=models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "runtime.local.toml")
    parser.add_argument("--output", type=Path, default=Path("runs/trpr"))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--status", action="store_true", help="Read progress without loading a model")
    actions.add_argument(
        "--check", action="store_true", help="Check the three runtimes and study inputs only"
    )
    actions.add_argument(
        "--resume", action="store_true", help="Continue an interrupted run with the same inputs"
    )
    actions.add_argument(
        "--verify-archive",
        action="store_true",
        help="Verify published data without any model installations",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to keep the consistency checks enabled.")
    root = args.output.resolve()
    try:
        if args.status:
            print(json.dumps(describe(root), indent=2))
            return
        if args.verify_archive:
            import runpy

            runpy.run_path(
                str(runtime.REPO / "case-studies/trpr/check_figures.py"), run_name="__main__"
            )
            return
        if not args.check and not args.resume and root.exists():
            parser.error("Output already exists. Use --resume or choose a new --output path.")
        cfg = runtime.config(args.config)
        print(json.dumps(runtime.preflight(cfg), indent=2))
        if not args.check:
            print(json.dumps(execute(root, cfg, args.resume), indent=2))
    except (ValueError, KeyError, RuntimeError, OSError, AssertionError) as exc:
        parser.exit(1, f"TrpR: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
