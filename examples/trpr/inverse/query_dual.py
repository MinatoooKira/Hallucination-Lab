"""Exact paired decoding on one homodimer in two conformational states."""

import copy
import inspect
import json
import random
import textwrap
import types
from pathlib import Path

import numpy as np
import torch
from LASErMPNN import run_inference_tied as api
from LASErMPNN.utils import model as upstream

from .laser_inputs import pool, sha
from .registry import af3, cohort, register_product, save


def pair_model(model):
    # Upstream runs one decoding position per row at each step. Use 2 rows
    # for the two chains of one graph. Equal ranks mask within-pair messages.
    src = Path(upstream.__file__)
    assert sha(src) == "8235f72ec938a6be14e333f78c289f13f90f3022a59be06fd365ba3f8d3c1001"
    code = textwrap.dedent(inspect.getsource(upstream.LASErMPNN.tied_sample))
    old = "curr_out_sample = torch.distributions.Categorical(probs=interpolated_probs).sample()"
    assert code.count(old) == 1
    code = code.replace(
        old,
        "curr_out_sample = torch.distributions.Categorical(probs=interpolated_probs.mean(0)).sample().expand(2)",
    )
    scope = vars(upstream).copy()
    exec(compile(code, "paired_tied_sample.py", "exec"), scope)
    model.tied_sample = types.MethodType(scope["tied_sample"], model)
    return code


def parse(p, sequence, holo):
    hv = api.get_protein_hierview(str(p))
    data = api.ProteinComplexData(hv, str(p), first_shell_buried_only=False)
    b = data.output_batch_data(True)
    assert (
        b.num_residues == 214
        and "".join(api.aa_idx_to_short[i] for i in b.sequence_indices.tolist()) == sequence * 2
    )
    assert b.chain_indices.tolist() == [0] * 107 + [1] * 107
    assert b.chain_mask.tolist() == [i not in pool for i in range(107)] * 2
    atoms = b.unprocessed_ligand_input_data.lig_atomic_numbers.tolist()
    assert sorted(atoms) == sorted(([1] * 16 + [6] * 13 + [7] * 2 + [8] * 2) * int(holo) * 2)
    return b


@torch.no_grad()
def decode(model, params, inputs, seed, sequence, out, name):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    b1, b2 = copy.deepcopy(inputs)
    for b in (b1, b2):
        b.to_device(model.device)
        b.construct_graphs(
            model.rotamer_builder,
            model.ligand_featurizer,
            **params["model_params"]["graph_structure"],
            protein_training_noise=0.0,
            ligand_training_noise=0.0,
            subgraph_only_dropout_rate=0.0,
            num_adjacent_residues_to_drop=0,
            build_hydrogens=params["model_params"]["build_hydrogens"],
        )
    b1.generate_decoding_order(stack_tensors=True)
    a = b1.decoding_order.flatten()
    a = a[a < 107]
    assert sorted(a.tolist()) == list(range(107))
    b1.decoding_order = b2.decoding_order = torch.stack([a, a + 107])
    outputs = model.tied_sample(
        b1,
        b2,
        lambda_=0.5,
        sequence_sample_temperature=0.15,
        disabled_residues=["X", "C"],
        disable_pbar=True,
    )
    seqs = [
        "".join(api.aa_idx_to_short[j] for j in o.sampled_sequence_indices.tolist()) for o in outputs
    ]
    new = seqs[0][:107]
    assert seqs == [new * 2, new * 2] and set(new) <= set("ACDEFGHIKLMNPQRSTVWY")
    assert all(x == y or i in pool for i, (x, y) in enumerate(zip(sequence, new)))
    path = out / (name + ".npz")
    np.savez_compressed(
        path,
        order=a.cpu().numpy(),
        sequence_indices=np.stack([o.sampled_sequence_indices.cpu().numpy() for o in outputs]),
        chi=np.stack([o.sampled_chi_degrees.cpu().numpy() for o in outputs]),
        logits=np.stack([o.sequence_logits.cpu().numpy() for o in outputs]),
    )
    return new


def decode_all(folder, out, checkout):
    sources = json.loads((folder / "source.json").read_text())
    manifest = json.load(open("designed/af3_manifest.json"))
    parents = cohort(manifest)
    if len(parents) != 14:
        raise ValueError("Expected WT and the full set of 13 parents")
    expected = {
        e["name"] for e in manifest["cases"] if e["candidate"] != "WT" and e["state"] in ("apo", "ml1")
    }
    assert set(sources) == expected, "Every proposed parent requires both states"
    scores = json.load(open("designed/scores.json"))
    assert {r["name"]: r["sequence"] for r in scores} == parents, "Proposal coverage differs"
    out.mkdir()
    device = "cpu"
    torch.set_num_threads(2)
    if Path(upstream.__file__).resolve() != (checkout / "utils/model.py").resolve():
        raise RuntimeError("LASErMPNN was imported from an unexpected checkout")
    WEIGHTS = str(checkout / "model_weights/laser_weights_0p1A_nothing_heldout.pt")
    if sha(WEIGHTS) != "304fe02a4807c310bdd9d68c988ae87619da3cf2025d5c223fb31030aa411173":
        raise ValueError("Unexpected LASErMPNN checkpoint")
    m, params = api.load_model_from_parameter_dict(WEIGHTS, device, strict=True)
    pair_model(m)
    seeds = [42, 137, 2026, 43, 138, 2027, 44, 139, 2028, 45, 140, 2029]
    save(
        out / "protocol.json",
        dict(
            device=device,
            weights=sha(WEIGHTS),
            upstream_model=sha(upstream.__file__),
            lambda_apo=0.5,
            chain_weights=[0.5, 0.5],
            temp=0.15,
            noise=0,
            editable_uniprot=[i + 2 for i in sorted(pool)],
            disabled=["X", "C"],
            states=["apo", "ml1"],
            max_draws_per_parent=len(seeds),
            target_unique_products_per_parent=3,
        ),
    )
    products = {"WT": parents["WT"]}
    results = []
    status = {}
    for key, seq in parents.items():
        if key == "WT":
            continue
        base = "trpr_" + key.lower().replace("-", "_")
        status[key] = dict(
            state="PROCESSING", draws=0, new_unique_products=0, duplicate_draws=0, products=[]
        )
        save(out / "parent_status.json", status)
        try:
            inputs = []
            for state in ("apo", "ml1"):
                r = sources[base + "_" + state]
                assert sha(r["pdb"]) == r["pdb_sha256"]
                inputs.append(parse(r["pdb"], seq, state == "ml1"))
            count = 0
            for seed in seeds:
                tag = key + "_" + str(seed)
                new = decode(m, params, inputs, seed, seq, out, tag)
                label, duplicate, matches = register_product(products, parents, new)
                count += int(not duplicate)
                row = dict(
                    parent=key,
                    seed=seed,
                    name=label,
                    duplicate=duplicate,
                    matches_input_ids=matches,
                    sequence=new,
                    mutations=[f"{x}{i + 2}{y}" for i, (x, y) in enumerate(zip(seq, new)) if x != y],
                    raw=tag + ".npz",
                )
                results.append(row)
                save(out / "draws.json", results)
                r = status[key]
                r["draws"] += 1
                r["new_unique_products"] = count
                r["duplicate_draws"] += int(duplicate)
                if label not in r["products"]:
                    r["products"].append(label)
                save(out / "parent_status.json", status)
                print(key, seed, label, duplicate, flush=True)
                if count == 3:
                    break
            status[key]["state"] = "COMPLETE" if count == 3 else "DRAW_LIMIT_REACHED"
            assert 1 <= status[key]["draws"] <= len(seeds)
            save(out / "parent_status.json", status)
        except Exception as exc:
            status[key].update(state="FAILED", error=type(exc).__name__ + ": " + str(exc))
            save(out / "parent_status.json", status)
            save(
                out / "summary.json",
                dict(
                    completed=False,
                    error_parent=key,
                    draws=len(results),
                    parents=len(parents) - 1,
                    processed_parents=len(status),
                ),
            )
            raise
    assert set(status) == set(parents) - {"WT"}
    assert all(
        v["state"] in ("COMPLETE", "DRAW_LIMIT_REACHED") and v["draws"] >= 1 for v in status.values()
    )
    assert set(products) - {"WT"} == {r["name"] for r in results if r["name"] != "WT"}
    af3(out, products)
    save(
        out / "products.json",
        {
            k: dict(
                sequence=v,
                source_draws=[r["raw"] for r in results if r["name"] == k],
                matches_input_ids=[i for i, q in parents.items() if q == v],
            )
            for k, v in products.items()
            if k != "WT"
        },
    )
    novel = sum(s not in parents.values() for k, s in products.items() if k != "WT")
    save(
        out / "summary.json",
        dict(
            completed=True,
            draws=len(results),
            unique_new=novel,
            unique_products=len(products) - 1,
            total=len(products),
            parents=len(parents) - 1,
            processed_parents=len(status),
            all_parents_processed=True,
        ),
    )
