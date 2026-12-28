"""Check the published summary statistics for slides 10–12 using only local CSVs."""

import csv
from decimal import Decimal as D
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).parent / "data"


def rows(number):
    with (DATA / f"slide-{number}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    examples = rows(10)
    require(len(examples) == 10, "Expected 10 displayed rows")
    ranks = [int(row["rank"]) for row in examples]
    require(ranks == [1, 2, 3, 4, 5, 6, 76, 77, 82, 84], "Unexpected ranks")
    errors = [D(row["error_3d"]) for row in examples]
    require(errors == sorted(errors), "Displayed ranks disagree with 3D error")
    require(examples[0]["design"] == "TRP-D074", "Unexpected lead")

    angles, scores = rows(11), rows(12)
    expected = {42, 137, 2026, *range(3101, 3110)}
    for group in (angles, scores):
        require(len(group) == 12 and {int(r["seed"]) for r in group} == expected,
                "Missing or duplicated seed")
    gaps = []
    for row in angles:
        gap = abs(D(row["wt_trp_deg"]) - D(row["d074_melatonin_deg"]))
        require(abs(gap - D(row["absolute_gap_deg"])) <= D("0.00000001"),
                "Inconsistent angle gap")
        require(row["d074_rank_omitting_seed"] == "1", "Unexpected leave-one-out rank")
        gaps.append(gap)
    require(round(median(gaps), 2) == D("0.65"), "Unexpected median gap")
    print(f"Median absolute angle gap {median(gaps):.2f} degrees")

    for group, ligand, expected_mean, expected_median in (
        ("wt", "trp", "0.0369", "0.0375"),
        ("d074", "melatonin", "0.0398", "0.0450"),
    ):
        changes = []
        for row in scores:
            change = D(row[f"{group}_{ligand}"]) - D(row[f"{group}_no_ligand"])
            require(change == D(row[f"{group}_delta"]), "Inconsistent paired change")
            changes.append(change)
        require(min(changes) > 0, "Expected an increase at every seed")
        require(round(mean(changes), 4) == D(expected_mean), "Mean change mismatch")
        require(median(changes) == D(expected_median), "Median change mismatch")
        print(f"{group.upper()}  12/12 positive  mean {mean(changes):+.4f}  "
              f"median {median(changes):+.4f}")


if __name__ == "__main__":
    main()
