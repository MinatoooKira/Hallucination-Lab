"""Fixed 1TRO cofold comparison for the TrpR example. No design or refitting here."""

import csv
import hashlib
import json
import math
from pathlib import Path

from .dna_scores import SEEDS, chain_scores, summarize
from .templates import DATA, template


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def table(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_table(path, rows):
    if not rows:
        raise ValueError(f"Empty result for {path}")
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def operator():
    dna = load(DATA / "operator.json")["dna"]
    if (
        dna["id"] != ["C", "D"]
        or dna["modifications"]
        or hashlib.sha256(dna["sequence"].encode()).hexdigest()
        != "91ad33571a4cdc673dc4da8345796960f19bc090bab5b794050719b0b54acf55"
    ):
        raise ValueError("The 1TRO operator differs from the study input")
    return dna


def select_rows(rows, products):
    if len(rows) != len(products) or {r["name"] for r in rows} != set(products):
        raise ValueError("Geometry ranking must cover exactly the decoded products")
    if not rows:
        raise ValueError("No distinct non-WT products were decoded")
    for i, r in enumerate(rows, 1):
        if (
            int(r["rank"]) != i
            or r["ligand"] != "ml1"
            or r["seed"] != "all"
            or not math.isfinite(float(r["error_3d"]))
        ):
            raise ValueError("Expected one finite pooled melatonin result per rank")
    if rows != sorted(rows, key=lambda r: (float(r["error_3d"]), r["name"])):
        raise ValueError("Invalid 3D error order")
    return rows[:6]


def requests(root):
    inverse = root / "inverse"
    products = load(inverse / "products.json")
    ranked = select_rows(table(inverse / "af3_evaluation/ranking.csv"), products)
    wt = "".join(read(DATA / "wt.fasta").splitlines()[1:])
    dna = operator()
    result = []
    for rank, candidate in enumerate(["WT", *[r["name"] for r in ranked]]):
        sequence = wt if not rank else products[candidate]["sequence"]
        short = candidate.lower().removeprefix("trp-")
        for state in ("apo", "trp" if not rank else "ml1"):
            tag = "trpr_" + candidate.lower().replace("-", "_") + "_" + state
            case = load(root / "final_af3" / tag / (tag + "_data.json"))
            protein = case["sequences"][0]["protein"]
            if (
                case["name"] != tag
                or protein["id"] != ["A", "B"]
                or protein["sequence"] != sequence
                or protein["templates"] != [template(state)]
                or protein["pairedMsa"] != ""
                or protein["unpairedMsa"] != ""
                or protein.get("modifications")
                or case.get("userCCD")
                or case.get("bondedAtomPairs")
            ):
                raise ValueError(f"Unexpected final AF3 inputs for {tag}")
            ligands = (
                [] if state == "apo" else [{"ligand": dict(id=["C", "D"], ccdCodes=[state.upper()])}]
            )
            if case["sequences"][1:] != ligands:
                raise ValueError(f"Ligand mismatch for {tag}")
            if ligands:
                case["sequences"][1]["ligand"]["id"] = ["E", "F"]
            case["sequences"].insert(1, {"dna": dna})
            case["modelSeeds"] = list(SEEDS)
            case["name"] = f"trpr_{short}_{state}_dna"
            result.append((candidate, rank, state, case))
    return result


def summarize_cases(root, cases, output):
    """All four DNA interfaces, both directions. Include every sample and seed."""
    records = []
    ranks = {}
    for protein, rank, state, case in cases:
        name = case["name"]
        ranks[protein] = rank
        order = "ABCD" if state == "apo" else "ABCDEF"
        for seed in SEEDS:
            for sample in range(5):
                key = f"seed-{seed}_sample-{sample}"
                path = root / "dna_af3" / name / key
                summary = load(path / f"{name}_{key}_summary_confidences.json")
                values = chain_scores(summary, order)
                records.append(dict(protein=protein, state=state, seed=seed, sample=sample, **values))
    paired, stats = summarize(records)
    if set(stats) != set(ranks) or "WT" not in stats:
        raise ValueError("Incomplete DNA comparison")
    order = sorted((p for p in stats if p != "WT"), key=lambda p: (-stats[p]["mean_delta"], ranks[p]))
    comparison = [
        dict(rank_by_gain=i, rank_by_geometry=ranks[p], protein=p, **stats[p])
        for i, p in enumerate(order, 1)
    ]
    output.mkdir()
    save_table(output / "models.csv", records)
    save_table(output / "paired.csv", paired)
    save_table(output / "comparison.csv", comparison)
    save_table(output / "wt.csv", [dict(protein="WT", **stats["WT"])])
    save_table(output / "leading-pairs.csv", [x for x in paired if x["protein"] in ("WT", order[0])])
    return dict(
        dna_models=len(records),
        tested=len(order),
        largest_mean_gain=order[0],
        mean_gain=str(stats[order[0]]["mean_delta"]),
        wt_mean_gain=str(stats["WT"]["mean_delta"]),
    )
