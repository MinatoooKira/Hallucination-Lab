"""Public TrpR orchestration tests. Only synthetic bookkeeping, no inference."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.trpr import af3_jobs, cofold, pipeline, runtime


def test_settings_preserve_venv_links_and_allow_spaces(tmp_path):
    link = tmp_path / "with spaces" / "bin/python"
    link.parent.mkdir(parents=True)
    link.symlink_to(sys.executable)
    path = tmp_path / "settings.toml"
    path.write_text("\n".join(f'{k} = "with spaces/bin/python"' for k in runtime.KEYS))
    assert runtime.config(path)["hl_python"] == link
    path.write_text('af3_runner = "unknown"\n')
    with pytest.raises(ValueError):
        runtime.config(path)


def test_incomplete_settings_fail_before_output(tmp_path, monkeypatch):
    output = tmp_path / "empty"
    monkeypatch.setattr(
        sys, "argv", ["pipeline.py", "--config", str(tmp_path / "missing"), "--output", str(output)]
    )
    with pytest.raises(SystemExit) as ex:
        pipeline.main()
    assert ex.value.code and not output.exists()


def test_dna_requests_follow_geometry_order(tmp_path):
    # Deliberately unrelated synthetic rank order. No released IDs or sequences are read.
    root = tmp_path
    names = [f"TRP-L{k:02}" for k in [7, 1, 6, 2, 3, 4, 5]]
    products = {name: {"sequence": str(i)} for i, name in enumerate(names)}
    af3_jobs.json_out(root / "inverse/products.json", products)
    geo = root / "inverse/af3_evaluation"
    geo.mkdir()
    rows = [
        dict(rank=i, name=k, ligand="ml1", seed="all", error_3d=i / 10) for i, k in enumerate(names, 1)
    ]
    cofold.save_table(geo / "ranking.csv", rows)
    wt = "".join((cofold.DATA / "wt.fasta").read_text().splitlines()[1:])
    for name in ["WT", *names]:
        for state in ["apo", "trp" if name == "WT" else "ml1"]:
            tag = "trpr_" + name.lower().replace("-", "_") + "_" + state
            entries = [
                {
                    "protein": dict(
                        id=["A", "B"],
                        sequence=wt if name == "WT" else products[name]["sequence"],
                        templates=[cofold.template(state)],
                        pairedMsa="",
                        unpairedMsa="",
                    )
                }
            ]
            if state != "apo":
                entries.append(dict(ligand=dict(id=["C", "D"], ccdCodes=[state.upper()])))
            case = dict(name=tag, sequences=entries, modelSeeds=[42, 137, 2026])
            af3_jobs.json_out(root / "final_af3" / tag / (tag + "_data.json"), case)
    cases = cofold.requests(root)
    assert len(cases) == 14
    assert [k for k, _, st, _ in cases if st == "apo"] == ["WT", *names[:6]]
    for k, rank, state, req in cases:
        assert req["modelSeeds"] == list(cofold.SEEDS)
        assert req["sequences"][1]["dna"]["id"] == ["C", "D"]
        if state != "apo":
            lig = req["sequences"][2]["ligand"]
            assert lig["id"] == ["E", "F"]
            assert lig["ccdCodes"] == (["TRP"] if k == "WT" else ["ML1"])
    with pytest.raises(ValueError):
        cofold.select_rows(rows[::-1], products)


def test_batch_resume_preserves_complete_case_and_quarantines_partial(tmp_path, monkeypatch):
    jobs = {name: {"name": name} for name in ["good", "partial", "new"]}
    target = tmp_path / "final_af3"
    for key in ("good", "partial"):
        (target / key).mkdir(parents=True)
        (target / key / "state").write_text(key)
    calls = []

    def check(path, request):
        if (path / "state").read_text() != "good":
            raise ValueError("Partial case")
        return 15

    monkeypatch.setattr(af3_jobs, "validate_case", check)

    def predict(batch, out, bucket):
        calls.append(sorted(p.stem for p in batch.glob("*.json")))
        assert bucket == 256
        for k in calls[-1]:
            (out / k).mkdir()
            (out / k / "state").write_text("good")

    for _ in range(2):
        assert af3_jobs.run_batch(tmp_path, "final", jobs, 256, predict, lambda **_: None) == 45
    assert calls == [["new", "partial"]]
    assert next((tmp_path / "interrupted").glob("final/*/partial/state")).read_text() == "partial"


def test_resume_guard_and_stopped_stage(tmp_path, monkeypatch):
    root = tmp_path / "study"
    events = []
    monkeypatch.setattr(runtime, "signature", lambda cfg: cfg)
    monkeypatch.setattr(pipeline, "stage_files", lambda r, s: [r / s])

    def fake_step(stage, r, cfg, progress):
        events.append(stage)
        if stage == "dna" and events.count(stage) == 1:
            raise RuntimeError("stopped")
        (r / stage).write_text("done")
        if stage == "report":
            af3_jobs.json_out(root / "results/summary.json", {"ok": True})
        return {}

    monkeypatch.setattr(pipeline, "step", fake_step)
    with pytest.raises(RuntimeError, match="stopped"):
        pipeline.execute(root, "settings", False)
    assert pipeline.describe(root)["stage"] == "dna"
    assert pipeline.describe(root)["status"] == "STOPPED"
    with pytest.raises(ValueError, match="changed"):
        pipeline.execute(root, "different", True)
    assert pipeline.execute(root, "settings", True) == {"ok": True}
    assert events == [*pipeline.STAGES[:6], "dna", "report"]
    assert pipeline.execute(root, "settings", True) == {"ok": True}
    (root / "final").write_text("changed")
    with pytest.raises(ValueError, match="Committed output"):
        pipeline.execute(root, "settings", True)


def test_environment_keeps_allocation_and_isolates_dependencies(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-not-a-real-uuid")
    monkeypatch.setenv("PYTHONPATH", "unexpected")
    cfg = {k: tmp_path / k for k in runtime.KEYS}
    assert runtime.environment(cfg, "laser")["CUDA_VISIBLE_DEVICES"] == ""
    af = runtime.environment(cfg, "af3")
    assert af["CUDA_VISIBLE_DEVICES"] == "GPU-not-a-real-uuid"
    assert "PYTHONPATH" not in af


def test_af3_commands_are_invoked_without_shell(monkeypatch, tmp_path):
    calls = []

    def fake(cfg, kind, args):
        calls.append((kind, args))

    monkeypatch.setattr(runtime, "run_child", fake)
    cfg = {k: tmp_path / k for k in runtime.KEYS}
    runtime.predict(cfg, tmp_path / "input dir", tmp_path / "result", 384)
    kind, args = calls[0]
    assert kind == "af3" and args[0] == cfg["af3_runner"]
    assert "--buckets=384" in args and "--run_data_pipeline=false" in args
    assert f"--input_dir={tmp_path / 'input dir'}" in args
