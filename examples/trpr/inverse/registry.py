"""Parent, duplicate and final ID bookkeeping for the TrpR study."""

import json


def save(p, data):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(p)


def cohort(records):
    """Validate one sequence per ID and complete three-state manifest."""
    entries = {}
    seen = set()
    assert records["seeds"] == [42, 137, 2026] and records["samples_per_seed"] == 5
    for row in records["cases"]:
        key, state, seq = row["candidate"], row["state"], row["sequence"]
        assert state in ("apo", "trp", "ml1") and (key, state) not in seen
        assert len(seq) == 107 and set(seq) <= set("ACDEFGHIKLMNPQRSTVWY")
        assert entries.setdefault(key, seq) == seq
        seen.add((key, state))
    assert "WT" in entries and len(entries) > 1
    assert seen == {(k, s) for k in entries for s in ("apo", "trp", "ml1")}
    assert len(entries) == len(set(entries.values()))
    return entries


def register_product(products, parents, sequence):
    """Only actual decoding produces a final label, including parent matches."""
    previous = next((k for k, v in products.items() if v == sequence), None)
    matches = [k for k, v in parents.items() if v == sequence]
    if previous is not None:
        return previous, True, matches
    name = f"TRP-L{len(products):02d}"
    assert name not in products
    products[name] = sequence
    return name, False, matches


def af3(out, entries):
    folder = out / "af3_inputs"
    folder.mkdir()
    manifest = dict(seeds=[42, 137, 2026], samples_per_seed=5, cases=[])
    for key, seq in entries.items():
        for state in ["apo", "trp", "ml1"]:
            d = json.load(open("designed/af3_inputs/trpr_wt_" + state + ".json"))
            name = "trpr_" + key.lower().replace("-", "_") + "_" + state
            d["name"] = name
            p = d["sequences"][0]["protein"]
            p["sequence"] = seq
            assert len(p["templates"]) == 1 and p["pairedMsa"] == p["unpairedMsa"] == ""
            assert d["modelSeeds"] == manifest["seeds"]
            save(folder / (name + ".json"), d)
            manifest["cases"].append(dict(name=name, candidate=key, state=state, sequence=seq))
    save(out / "af3_manifest.json", manifest)
