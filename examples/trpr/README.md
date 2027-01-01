# Run the TrpR melatonin sensor study

[中文](README.zh-CN.md) · [10 slides](../../README.md#presentation) · [Equations](method.md) · [Verification](verification.md) · [Published results](../../case-studies/trpr/README.md)

After the one-time setup below, run [pipeline.py](pipeline.py) from the repository root. It handles parent design through DNA cofolding and reporting.

```bash
python3.12 examples/trpr/pipeline.py
```

The checkout includes the [wild-type (WT) calibration](data/provenance.json), native TrpR templates and [1TRO operator](data/operator.json). External MSAs are empty. Each new run ranks its own predictions. The 37 distinct products and the TRP-L20 result in the slides describe the original study.

## One-time setup

Use Linux x86-64, Python 3.12, uv and one allocated NVIDIA GPU. On a cluster, run on the compute node with only the assigned GPU visible. The pipeline inherits the scheduler’s GPU mask and does not request resources. The original design ran on a 32 GB RTX 5090. A 24 GB RTX 4090 ran out of memory during WT scoring.

1. Prepare a GPU-enabled Python 3.12 environment as described in the [Hallucination Lab installation guide](../../docs/getting-started/install.md). Have a working [AlphaFold 3 v3.0.3](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/run_alphafold.py) installation and an authorized `af3.bin`. Both stages use the same parameters. This study skips MSA database searches.
2. In a separate Python environment, install the dependencies for [LASErMPNN e70f2c6](https://github.com/polizzilab/LASErMPNN/tree/e70f2c6d765416f7e29d51bfd6d4e08496438878), Biopython and RDKit. Keep the checkout named `LASErMPNN` with `model_weights/laser_weights_0p1A_nothing_heldout.pt` inside. Inverse folding and geometry use the CPU.
3. Substitute your local paths below. Skip the first two lines if you have already cloned this fork. Model weights are excluded from the checkout.

```bash
git clone https://github.com/MinatoooKira/Hallucination-Lab.git
cd Hallucination-Lab
HL_AF3_ENV=/path/to/af3_venv HL_WEIGHTS_PATH=/path/to/models/af3.bin bash install.sh
cp examples/trpr/runtime.example.toml examples/trpr/runtime.local.toml
```

Edit the six paths in `examples/trpr/runtime.local.toml`. Relative paths in the [example config](runtime.example.toml) start at the directory containing the TOML file. Git ignores the local copy.

| Key | Location |
| --- | --- |
| `hl_python` | Hallucination Lab interpreter. Keep the default after the installation above |
| `af3_python` | Python interpreter for AF3 inference |
| `af3_runner` | AF3 `run_alphafold.py` file |
| `af3_model_dir` | Directory containing `af3.bin` |
| `laser_python` | Python interpreter for LASErMPNN and geometry |
| `laser_root` | Pinned `LASErMPNN` checkout |

```bash
python3.12 examples/trpr/pipeline.py --check
```

The preflight checks paths, selected checksums, imports, AF3 input versions and flags, Hallucination Lab readiness and GPU visibility. A normal run performs the same checks automatically, then switches interpreters as needed. The preflight does not perform inference or measure peak GPU memory.

## What the command runs

| Stage | Work |
| --- | --- |
| 1. Design | Use the [two-state loss](loss.py) and WT control to generate 13 parents |
| 2. Precursor AF3 | Predict WT and all parents without ligand, with L-tryptophan and with melatonin |
| 3. Inverse folding | Run [paired LASErMPNN](inverse/run.py) on every parent, record draws and deduplicate |
| 4. Final AF3 | Predict the three states again for WT and every distinct product |
| 5. Geometry | Rank by increasing 3D error against the WT apo → L-tryptophan motion predicted in this run |
| 6. DNA cofolding | Select up to six lowest-error products. Model DNA in both states, with and without L-tryptophan for WT or melatonin for the products. Use 12 seeds and five models per seed per state |
| 7. Report | [Average](dna_scores.py) the bidirectional ipTM values for the four protein–DNA pairs. Rank products by the mean of 12 paired differences between bound and apo seed medians |

## Monitor or resume

```bash
python3.12 examples/trpr/pipeline.py --status
python3.12 examples/trpr/pipeline.py --resume
```

The default output is `runs/trpr/`. Choose a new `--output` directory for a separate run. Pass the same custom directory to status and resume. Use `--config` for a different TOML file.

Status shows the last recorded stage. During AF3, `ranking_files` counts files written so far. Resume checks the run identity and recorded outputs of completed stages. Within an interrupted AF3 stage it validates each case, reuses complete cases and reruns missing or invalid ones. Other interrupted stages restart at their beginning. Partial outputs are moved to `interrupted/`. Changed outputs from a completed stage stop the run.

## Read the results

| File under `runs/trpr/` | Contents |
| --- | --- |
| `results/summary.json` | Product count, geometry leader, largest mean DNA ipTM gain and WT baseline |
| `results/geometry.csv` and `inverse/products.json` | Geometry ranks and product sequences |
| `results/comparison.csv` and `results/wt.csv` | DNA gain ranking and WT reference |
| `results/paired.csv` and `results/leading-pairs.csv` | Per-seed differences for all cases and the WT versus highest-gain comparison |
| `results/models.csv` and `dna_af3/` | Per-model chain-pair scores and native AF3 output |

ipTM measures predicted interface confidence. Both ligand and template change between states, so a change cannot isolate the ligand’s effect or establish DNA affinity.

To check the published figures with the Python standard library alone, run `python3.12 examples/trpr/pipeline.py --verify-archive`. The new entry point was tested by replaying archived outputs. Fresh GPU inference from a clean clone remains unverified. See the [verification record](verification.md).

AlphaFold 3 output is subject to the [Output Terms of Use](TERMS_OF_USE.md) and [binding notice](Legally%20Binding%20Terms%20of%20Use.txt). Cite [Abramson et al. (2024)](https://doi.org/10.1038/s41586-024-07487-w).
