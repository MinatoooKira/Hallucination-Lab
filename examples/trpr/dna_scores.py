"""Protein–DNA chain-pair ipTM and the paired-seed summary used for the TrpR talk."""

from collections import defaultdict
from decimal import Decimal
from statistics import mean, median
from math import isfinite

SEEDS = (42, 137, 2026, *range(3101, 3110))
PAIRS = ("AC", "AD", "BC", "BD")


def chain_scores(summary, chain_order):
    """A and B are protein, C and D are DNA. E and F, when present, are ligands."""
    if chain_order not in ("ABCD", "ABCDEF"):
        raise ValueError("Unexpected chain order")
    if "".join(summary.get("chain_ids", chain_order)) != chain_order:
        raise ValueError("Chain IDs differ from the input")
    matrix = summary["chain_pair_iptm"]
    if len(matrix) != len(chain_order) or any(len(row) != len(matrix) for row in matrix):
        raise ValueError("Invalid ipTM matrix shape")

    def entry(i, j):
        value = Decimal(str(matrix[i][j]))
        if not value.is_finite() or not 0 <= value <= 1:
            raise ValueError("Invalid interface score")
        return value

    result = {}
    for pair in PAIRS:
        i, j = map(chain_order.index, pair)
        result[pair] = (entry(i, j) + entry(j, i)) / 2
    return result


def summarize(rows):
    """Reduce the four bidirectional chain pairs, then the five samples per seed."""
    models = defaultdict(dict)
    for row in rows:
        name, condition = row["protein"], row["state"]
        ligand = "trp" if name == "WT" else "ml1"
        key = (condition, int(row["seed"]), int(row["sample"]))
        if condition not in ("apo", ligand) or key in models[name]:
            raise ValueError(f"Unexpected or duplicate observation for {name} {key}")
        values = [Decimal(str(row[p])) for p in PAIRS]
        if not all(isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError("Score out of range")
        models[name][key] = mean(values)
    pairs, stats = [], {}
    for name, group in models.items():
        ligand = "trp" if name == "WT" else "ml1"
        if set(group) != {(s, k, i) for s in ("apo", ligand) for k in SEEDS for i in range(5)}:
            raise ValueError(f"Expected 12 seeds and five models in each state for {name}")
        paired = []
        for seed in SEEDS:
            apo, holo = [median(group[s, seed, i] for i in range(5)) for s in ("apo", ligand)]
            paired.append(
                dict(protein=name, ligand=ligand, seed=seed, apo=apo, bound=holo, delta=holo - apo)
            )
        pairs.extend(paired)
        stats[name] = dict(
            apo=median(x["apo"] for x in paired),
            bound=median(x["bound"] for x in paired),
            mean_delta=mean(x["delta"] for x in paired),
            increased=sum(x["delta"] > 0 for x in paired),
        )
    return pairs, stats
