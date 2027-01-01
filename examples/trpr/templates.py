"""Native TrpR template mapping shared by the proposal and both refolding stages."""

from hashlib import sha256
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def template(state):
    mapping = {"apo": ("3WRP", 1), "trp": ("1WRP", 0), "ml1": ("1WRP", 0)}
    code, offset = mapping[state]
    records = json.loads((DATA / "provenance.json").read_text())["template_inputs"]
    (record,) = [r for r in records if r["state"] == state]
    cif = (DATA / f"{code}.cif").read_bytes()
    if (
        record["pdb"] != code
        or record["offset"] != offset
        or record["matched_residues"] != 107
        or sha256(cif).hexdigest() != record["template_sha256"]
    ):
        raise ValueError(f"Template identity or alignment changed for {state}")
    return {
        "mmcif": cif.decode(),
        "queryIndices": list(range(107)),
        "templateIndices": list(range(offset, 107 + offset)),
    }
