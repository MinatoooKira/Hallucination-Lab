"""Produce dual-state TrpR model inputs from per-state AF3 rank 1."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(d, k, fields):
    return zip(*(d[k + "." + f] for f in fields.split()))


DATA = Path(__file__).resolve().parents[1] / "data"
ccd = MMCIF2Dict(str(DATA / "ML1.cif"))
pool = set(np.load(DATA / "reference.npz", allow_pickle=False)["editable_pool"].tolist())
assert len(pool) == 10


def ligand(coords):
    rw = Chem.RWMol()
    ids = {}
    for name, sym in rows(ccd, "_chem_comp_atom", "atom_id type_symbol"):
        if sym != "H":
            atom = Chem.Atom(sym)
            ids[name] = rw.AddAtom(atom)
    assert set(ids) == set(coords)
    for a, b, t in rows(ccd, "_chem_comp_bond", "atom_id_1 atom_id_2 value_order"):
        if a in ids and b in ids:
            rw.AddBond(ids[a], ids[b], {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE}[t])
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    conf = Chem.Conformer(len(ids))
    for name, i in ids.items():
        conf.SetAtomPosition(i, coords[name])
    m.AddConformer(conf)
    assert CalcMolFormula(m) == "C13H16N2O2" and Chem.GetFormalCharge(m) == 0
    m = Chem.AddHs(m, addCoords=True)
    assert m.GetNumAtoms() == 33 and m.GetNumBonds() == 34
    names = list(ids) + ["H%d" % i for i in range(1, 17)]
    pos = m.GetConformer().GetPositions()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    lens = [float(np.linalg.norm(pos[i] - pos[j])) for i, j in bonds if max(i, j) < 17]
    assert min(lens) > 1 and max(lens) < 1.8, lens
    assert (
        sum(a.GetSymbol() == "N" and a.GetTotalNumHs(includeNeighbors=True) == 1 for a in m.GetAtoms())
        == 2
    )
    return (
        names,
        pos,
        bonds,
        dict(
            formula=CalcMolFormula(m),
            smiles=Chem.MolToSmiles(Chem.RemoveHs(m)),
            min_bond=min(lens),
            max_bond=max(lens),
            bonds=len(bonds),
            hydrogens=16,
        ),
    )


def prepare(entry, out):
    case = entry["name"]
    root = Path("precursor_af3") / case
    with open(root / (case + "_ranking_scores.csv")) as f:
        scores = list(csv.DictReader(f))
    assert {(int(x["seed"]), int(x["sample"])) for x in scores} == {
        (s, j) for s in [42, 137, 2026] for j in range(5)
    } and len(scores) == 15
    best = max(scores, key=lambda x: float(x["ranking_score"]))
    tag = "seed-{seed}_sample-{sample}".format(**best)
    src = root / tag / (case + "_" + tag + "_model.cif")
    d = MMCIF2Dict(str(src))
    lines = []
    connect = []
    checks = {}
    lig = {"C": {}, "D": {}}
    seq = {"A": [], "B": []}

    def add(kind, name, res, c, n, xyz, beta, sym):
        x, y, z = xyz
        label = (" " + name).ljust(4) if len(name) < 4 else name
        lines.append(
            f"{kind:6}{len(lines) + 1:5d} {label} {res:3} {c}{n:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{beta:6.2f}          {sym:>2}"
        )

    for c, n, res, name, sym, x, y, z in rows(
        d,
        "_atom_site",
        "label_asym_id label_seq_id label_comp_id label_atom_id type_symbol Cartn_x Cartn_y Cartn_z",
    ):
        xyz = list(map(float, [x, y, z]))
        if c in seq:
            if name == "CA":
                seq[c].append(seq1(res))
                assert int(n) == len(seq[c])
            add("ATOM", name, res, c, int(n), xyz, float(int(n) - 1 not in pool), sym)
        else:
            assert res == "ML1" and name not in lig[c]
            lig[c][name] = xyz
    assert "".join(seq["A"]) == "".join(seq["B"]) == entry["sequence"]
    for c in "CD":
        if entry["state"] == "apo":
            assert not lig[c]
            continue
        names, pos, bonds, checks[c] = ligand(lig[c])
        offset = len(lines) + 1
        for name, xyz in zip(names, pos):
            add("HETATM", name, "ML1", c, 1, xyz, 0.0, name[0])
        for i, j in bonds:
            connect.append(f"CONECT{i + offset:5d}{j + offset:5d}")
    dest = out / (case + ".pdb")
    dest.write_text("\n".join(lines + connect + ["END", ""]))
    return dict(
        source=str(src), sha256=sha(src), best=best, ligands=checks, pdb=str(dest), pdb_sha256=sha(dest)
    )


def prepare_all(out):
    out.mkdir(exist_ok=False)
    entries = json.load(open("designed/af3_manifest.json"))["cases"]
    parents = {e["candidate"] for e in entries if e["candidate"] != "WT"}
    wanted = [e for e in entries if e["candidate"] != "WT" and e["state"] in ("apo", "ml1")]
    assert len(wanted) == 2 * len(parents)
    assert {(e["candidate"], e["state"]) for e in wanted} == {
        (k, s) for k in parents for s in ("apo", "ml1")
    }
    data = {}
    for e in wanted:
        assert e["name"] not in data
        data[e["name"]] = prepare(e, out)
    assert len(data) == len(wanted)
    (out / "source.json").write_text(json.dumps(data, indent=2))
    print("verified", list(data))
