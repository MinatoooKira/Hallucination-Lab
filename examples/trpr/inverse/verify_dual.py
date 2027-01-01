"""Verify every parent, native output sequence, fixed site, and final product."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(root, checkout):
    root = Path(root).resolve()
    m = root / "inverse"
    read = lambda p: json.loads(p.read_text())
    draws = read(m / "draws.json")
    manifest = read(m / "af3_manifest.json")
    parents = {
        e["candidate"]: e["sequence"] for e in read(root / "designed/af3_manifest.json")["cases"]
    }
    seqs = {e["candidate"]: e["sequence"] for e in manifest["cases"]}
    mask = set(
        np.load(Path(__file__).resolve().parents[1] / "data/reference.npz", allow_pickle=False)[
            "editable_pool"
        ].tolist()
    )
    constants = (Path(checkout) / "utils/constants.py").read_text()

    def mapping(key):
        return next(
            ast.literal_eval(l.split("=", 1)[1])
            for l in constants.splitlines()
            if l.startswith(key + " = ")
        )

    ids = mapping("aa_long_to_idx")
    aa = {ids[v]: k for k, v in mapping("aa_short_to_long").items()}
    assert aa[5] == "E" and aa[6] == "Q"
    assert seqs["WT"] == parents["WT"]
    seen = {"WT": parents["WT"]}
    verified = []
    keys = set()
    byparent = {k: [] for k in parents if k != "WT"}
    for r in draws:
        assert r["parent"] in byparent and (r["parent"], r["seed"]) not in keys
        keys.add((r["parent"], r["seed"]))
        f = m / r["raw"]
        d = np.load(f, allow_pickle=False)
        s = r["sequence"]
        parent = parents[r["parent"]]
        assert len(s) == 107 and d["sequence_indices"].shape == (2, 214)
        assert all("".join(aa[int(i)] for i in row) == s + s for row in d["sequence_indices"])
        assert sorted(d["order"].tolist()) == list(range(107))
        assert all(i in mask or x == y for i, (x, y) in enumerate(zip(s, parent)))
        assert r["duplicate"] == (s in seen.values()) and seqs[r["name"]] == s
        if r["duplicate"]:
            assert seen[r["name"]] == s
        else:
            assert r["name"] not in seen
        assert r["matches_input_ids"] == [k for k, v in parents.items() if v == s]
        assert [f"{x}{i + 2}{y}" for i, (x, y) in enumerate(zip(parent, s)) if x != y] == r["mutations"]
        seen[r["name"]] = s
        byparent[r["parent"]].append(r)
        verified.append(
            dict(
                name=r["name"],
                parent=r["parent"],
                seed=r["seed"],
                duplicate=r["duplicate"],
                sequence=s,
                source=str(f.relative_to(root)),
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        )
    assert seen == seqs and len(set(seqs.values())) == len(seqs)
    status = read(m / "parent_status.json")
    products = read(m / "products.json")
    summary = read(m / "summary.json")
    assert set(status) == set(byparent) and set(products) == set(seqs) - {"WT"}
    for k, rows in byparent.items():
        st = status[k]
        count = sum(not r["duplicate"] for r in rows)
        assert 1 <= len(rows) <= 12 and st["draws"] == len(rows)
        assert st["new_unique_products"] == count and st["duplicate_draws"] == len(rows) - count
        assert st["state"] == ("COMPLETE" if count == 3 else "DRAW_LIMIT_REACHED")
        if count < 3:
            assert len(rows) == 12
        assert st["products"] == list(dict.fromkeys(r["name"] for r in rows))
    for k, p in products.items():
        assert p["sequence"] == seqs[k]
        assert p["source_draws"] == [r["raw"] for r in draws if r["name"] == k]
        assert p["source_draws"] and p["matches_input_ids"] == [
            i for i, q in parents.items() if q == seqs[k]
        ]
    assert summary["draws"] == len(draws) and summary["parents"] == summary["processed_parents"] == len(
        byparent
    )
    assert (
        summary["total"] == len(seqs)
        and summary["unique_products"] == len(products)
        and summary["all_parents_processed"]
    )
    assert summary["unique_new"] == sum(s not in parents.values() for k, s in seqs.items() if k != "WT")
    return verified
