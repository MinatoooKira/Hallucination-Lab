"""Check the exported TrpR slides and recompute both rankings from the public tables."""

import csv
from decimal import Decimal
from hashlib import sha256
from math import isclose
from pathlib import Path
import struct
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))
from examples.trpr.dna_scores import summarize


def table(name):
    with (BASE / "data" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check():
    if not __debug__:
        raise RuntimeError("Validation requires assertions. Run Python without -O.")
    files = sorted((BASE / "slides").glob("*.png"))
    assert [p.name for p in files] == [f"{i:02}.png" for i in range(1, 11)]
    expected = (BASE / "data/slides.sha256").read_text().splitlines()
    assert len(expected) == 10
    for p, line in zip(files, expected):
        img = p.read_bytes()
        assert img.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", img[16:24]) == (1920, 1080)
        assert line == f"{sha256(img).hexdigest()}  {p.name}"

    ranking = table("slide-09.csv")
    assert {r["name"] for r in ranking} == {f"TRP-L{i:02}" for i in range(1, 38)}
    assert len(ranking) == 37
    assert ranking == sorted(ranking, key=lambda r: (float(r["error_3d"]), r["name"]))
    for index, r in enumerate(ranking, 1):
        assert int(r["rank"]) == index and r["seed"] == "all" and r["ligand"] == "ml1"
        assert round(float(r["target_angle_deg"]), 2) == 14.17
        motion = (1 - float(r["q"])) ** 2 + float(r["off_axis_term"])
        assert isclose(motion, float(r["motion_term"]), abs_tol=1e-10)
        err = 0.3 * (float(r["angle_term"]) + motion) + 0.2 * (
            float(r["apo_term"]) + float(r["holo_term"])
        )
        assert isclose(err, float(r["error_3d"]), abs_tol=1e-10)
    assert [r["name"] for r in ranking[:2]] == ["TRP-L10", "TRP-L20"]
    second = ranking[1]
    assert round(float(second["angle_deg"]), 2) == 13.92
    assert round(abs(float(second["angle_deg"]) - float(second["target_angle_deg"])), 2) == 0.25

    models = table("dna-models.csv")
    paired, stats = summarize(models)
    rank6 = {r["name"]: int(r["rank"]) for r in ranking[:6]}
    assert set(stats) == {"WT", *rank6} and len(models) == 840
    winners = sorted(rank6, key=lambda name: -stats[name]["mean_delta"])
    summary = table("dna-top-six.csv")
    assert [r["protein"] for r in summary] == winners
    for position, r in enumerate(summary, 1):
        name = r["protein"]
        assert int(r["rank_by_gain"]) == position and int(r["rank_by_geometry"]) == rank6[name]
        assert all(Decimal(r[k]) == v for k, v in stats[name].items())
    assert winners[0] == "TRP-L20"
    shown = [r for r in paired if r["protein"] in ("WT", winners[0])]
    assert [{k: str(v) for k, v in r.items()} for r in shown] == table("slide-10.csv")
    for name, apo, holo, gain in [
        ("WT", "0.52125", "0.81000", "0.290417"),
        ("TRP-L20", "0.43000", "0.71875", "0.301875"),
    ]:
        x = stats[name]
        assert x["increased"] == 12 and round(x["mean_delta"], 6) == Decimal(gain)
        assert x["apo"] == Decimal(apo) and x["bound"] == Decimal(holo)
    print("Verified 10 exports, 37 geometry ranks, 840 DNA model scores and 24 plotted changes.")


if __name__ == "__main__":
    check()
