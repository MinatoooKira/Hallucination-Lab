"""Regression checks for the fixed TrpR study without any inference engines."""

import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.trpr.dna_scores import chain_scores, summarize
from examples.trpr.inverse.registry import cohort, register_product


def test_archive():
    path = ROOT / "case-studies/trpr/check_figures.py"
    spec = importlib.util.spec_from_file_location("trpr_figures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check()
    scores = module.table("dna-models.csv")
    with pytest.raises(ValueError):
        summarize(scores[1:])
    with pytest.raises(ValueError):
        summarize(scores + [scores[0]])


def test_matrix_ignores_ligands_and_checks_both_directions():
    matrix = [[1.0] * 6 for _ in range(6)]
    for a in (0, 1):
        for b in (2, 3):
            matrix[a][b] = 0.2
            matrix[b][a] = 0.3
    summary = {"chain_pair_iptm": matrix}
    assert set(chain_scores(summary, "ABCDEF").values()) == {0.25}
    with pytest.raises(ValueError):
        chain_scores(summary, "ABCD")


def test_duplicate_products_and_parent_matches():
    parents = {"WT": "A" * 107, "TRP-P01": "G" + "A" * 106}
    products = {"WT": parents["WT"]}
    matched = parents["TRP-P01"]
    assert register_product(products, parents, matched) == ("TRP-L01", False, ["TRP-P01"])
    products["TRP-L01"] = matched
    assert register_product(products, parents, matched) == ("TRP-L01", True, ["TRP-P01"])
    assert register_product(products, parents, parents["WT"]) == ("WT", True, ["WT"])
    record = dict(
        seeds=[42, 137, 2026],
        samples_per_seed=5,
        cases=[
            dict(candidate=k, state=s, sequence=v)
            for k, v in parents.items()
            for s in ("apo", "trp", "ml1")
        ],
    )
    assert cohort(record) == parents
    record["cases"].pop()
    with pytest.raises(AssertionError):
        cohort(record)
