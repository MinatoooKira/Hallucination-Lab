"""Validate and resume the fixed TrpR AF3 batches. Only the orchestrator launches processes."""

import hashlib
import json
import math
import os
import re
from pathlib import Path

from .cofold import load, table
from .templates import template


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_out(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    os.replace(temp, path)


def protein_requests(folder):
    manifest = load(folder / "af3_manifest.json")
    if manifest["seeds"] != [42, 137, 2026] or manifest["samples_per_seed"] != 5:
        raise ValueError(f"Unexpected AF3 sampling in {folder}")
    entries = {}
    by_name = {}
    for entry in manifest["cases"]:
        state, name, candidate = entry["state"], entry["name"], entry["candidate"]
        expected = "trpr_" + candidate.lower().replace("-", "_") + "_" + state
        if (
            not re.fullmatch(r"WT|TRP-[PL][0-9]{2}", candidate)
            or state not in {"apo", "trp", "ml1"}
            or expected != name
            or name in entries
        ):
            raise ValueError(f"Invalid or duplicate TrpR case {name}")
        if by_name.setdefault(candidate, entry["sequence"]) != entry["sequence"]:
            raise ValueError(f"Sequence mismatch across states for {candidate}")
        request = load(folder / "af3_inputs" / (name + ".json"))
        protein = dict(
            id=["A", "B"],
            sequence=entry["sequence"],
            templates=[template(state)],
            unpairedMsa="",
            pairedMsa="",
        )
        seqs = [dict(protein=protein)]
        if state != "apo":
            seqs.append(dict(ligand=dict(id=["C", "D"], ccdCodes=[state.upper()])))
        if request != dict(
            dialect="alphafold3", version=3, modelSeeds=manifest["seeds"], name=name, sequences=seqs
        ):
            raise ValueError(f"Request differs from the TrpR manifest for {name}")
        entries[name] = request
    if (
        "WT" not in by_name
        or len(entries) != 3 * len(by_name)
        or len(set(by_name.values())) != len(by_name)
    ):
        raise ValueError("Expected WT and three states per distinct sequence")
    return entries


def check_model(path, expected_order):
    # AF3 3.0.3 mmCIF atom table. Verify chain order before indexing the ipTM matrix.
    raw = path.read_bytes()
    if len(raw) < 10000 or b"_atom_site.label_asym_id" not in raw:
        raise ValueError(f"Missing or truncated model in {path}")
    header = [line for line in raw.splitlines() if line.startswith(b"_atom_site.")]
    chain_col = header.index(b"_atom_site.label_asym_id")
    seen = {}
    for row in raw.splitlines():
        if row.startswith((b"ATOM ", b"HETATM ")):
            fields = row.split()
            if len(fields) != len(header):
                raise ValueError(f"Unexpected atom record in {path}")
            seen.setdefault(fields[chain_col], None)
    if b"".join(seen).decode() != expected_order:
        raise ValueError(f"AF3 chain order differs for {path}")


def validate_case(directory, request):
    name = request["name"]
    saved = load(directory / f"{name}_data.json")
    if (
        saved.get("name") != name
        or saved["modelSeeds"] != request["modelSeeds"]
        or saved.get("bondedAtomPairs")
        or saved.get("userCCD")
    ):
        raise ValueError(f"AF3 job identity mismatch for {name}")
    expected = json.loads(json.dumps(request["sequences"]))
    expected[0]["protein"].setdefault("modifications", [])
    if saved["sequences"] != expected:
        raise ValueError(f"AF3 input provenance mismatch for {name}")
    order = "".join(c for item in expected for c in next(iter(item.values()))["id"])
    rows = table(directory / f"{name}_ranking_scores.csv")
    keys = {(s, i) for s in request["modelSeeds"] for i in range(5)}
    if len(rows) != len(keys) or {(int(r["seed"]), int(r["sample"])) for r in rows} != keys:
        raise ValueError(f"Missing or duplicate AF3 samples for {name}")
    tags = {f"seed-{s}_sample-{i}" for s, i in keys}
    if {p.name for p in directory.glob("seed-*_sample-*") if p.is_dir()} != tags:
        raise ValueError(f"Unexpected set of sample directories for {name}")
    for r in rows:
        tag = f"seed-{r['seed']}_sample-{r['sample']}"
        prefix = directory / tag / (name + "_" + tag)
        summary = load(Path(str(prefix) + "_summary_confidences.json"))
        score = float(summary["ranking_score"])
        if not math.isfinite(score) or not math.isclose(
            score, float(r["ranking_score"]), rel_tol=0, abs_tol=0.011
        ):
            raise ValueError(f"Ranking mismatch for {name}, {tag}")
        if len(expected) > 1 and "dna" in expected[1]:
            from .dna_scores import chain_scores

            chain_scores(summary, order)
        check_model(Path(str(prefix) + "_model.cif"), order)
    return len(rows)


def run_batch(root, label, requests, bucket, invoke, progress):
    """Reuse only verified complete cases. Never overwrite an interrupted prediction."""
    target = root / (label + "_af3")
    target.mkdir(exist_ok=True)
    batches = root / "batches" / label
    batches.mkdir(parents=True, exist_ok=True)
    batch = batches / f"attempt-{len(list(batches.iterdir())) + 1:03d}"
    missing = []
    accepted = 0
    for name, request in requests.items():
        folder = target / name
        if folder.exists():
            try:
                accepted += validate_case(folder, request)
                continue
            except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError, ArithmeticError):
                dest = root / "interrupted" / label / batch.name
                dest.mkdir(exist_ok=True, parents=True)
                folder.rename(dest / name)
        missing.append(name)
    progress(done=len(requests) - len(missing), cases=len(requests), stage=label)
    if missing:
        batch.mkdir()
        for name in missing:
            json_out(batch / (name + ".json"), requests[name])
        invoke(batch, target, bucket)
        for name in missing:
            accepted += validate_case(target / name, requests[name])
    progress(done=len(requests), cases=len(requests), stage=label)
    return accepted
