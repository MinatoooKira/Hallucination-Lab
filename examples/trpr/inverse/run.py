"""Run the same 13-parent TrpR inverse-folding stage, or verify an existing run."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.trpr.inverse.registry import cohort
from examples.trpr.inverse.verify_dual import verify
from examples.trpr.templates import template


def check_input(folder):
    """Only accept matching template-only parent models from this study."""
    manifest = json.loads((folder / "designed/af3_manifest.json").read_text())
    parents = cohort(manifest)
    if set(parents) != {"WT", *(f"TRP-P{i:02}" for i in range(1, 14))}:
        raise ValueError("Expected WT and all 13 TrpR parents")
    for case in manifest["cases"]:
        name = case["name"]
        state = case["state"]
        if name != "trpr_" + case["candidate"].lower().replace("-", "_") + "_" + state:
            raise ValueError(f"Unexpected case name {name}")
        request = folder / "designed/af3_inputs" / (name + ".json")
        saved = folder / "precursor_af3" / name / (name + "_data.json")
        source = json.loads(request.read_text())
        model = json.loads(saved.read_text())
        if source["modelSeeds"] != manifest["seeds"] or model["modelSeeds"] != manifest["seeds"]:
            raise ValueError(f"Seed mismatch for {name}")
        expected = {
            "id": ["A", "B"],
            "sequence": case["sequence"],
            "templates": [template(state)],
            "unpairedMsa": "",
            "pairedMsa": "",
        }
        for record in (source, model):
            protein = record["sequences"][0]["protein"]
            if any(protein[k] != v for k, v in expected.items()):
                raise ValueError(f"Template, sequence or MSA mismatch for {name}")
            expected_ligand = (
                [] if state == "apo" else [{"ligand": {"id": ["C", "D"], "ccdCodes": [state.upper()]}}]
            )
            if record["sequences"][1:] != expected_ligand:
                raise ValueError(f"Ligand mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Directory containing designed/ and precursor_af3/")
    parser.add_argument("--lasermpnn", required=True, type=Path, help="Path to the LASErMPNN checkout")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check saved inputs and decoded outputs without running a model",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O so the study checks run")
    root, checkout = args.study.resolve(), args.lasermpnn.resolve()
    if checkout.name != "LASErMPNN" or not (checkout / "utils/constants.py").is_file():
        parser.error("Point --lasermpnn to the LASErMPNN repository")
    check_input(root)
    if not args.verify_only:
        os.chdir(root)
        folder, out = Path("dual_inputs"), Path("inverse")
        if folder.exists() or out.exists():
            parser.error("Use a new study directory or --verify-only for existing outputs")
        sys.path.insert(0, str(checkout.parent))
        from examples.trpr.inverse.laser_inputs import prepare_all
        from examples.trpr.inverse.query_dual import decode_all

        prepare_all(folder)
        decode_all(folder, out, checkout)
    rows = verify(root, checkout)
    if not args.verify_only:
        with (root / "inverse/verified.csv").open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    products = json.loads((root / "inverse/products.json").read_text())
    print(
        f"Verified {len(rows)} draws across {len(set(r['parent'] for r in rows))} parents, {len(products)} distinct products"
    )


if __name__ == "__main__":
    main()
