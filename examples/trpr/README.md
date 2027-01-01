# TrpR pocket design for melatonin

[中文](README.zh-CN.md) · [10 slides](../../README.md#presentation) · [Equations](method.md) · [Checks](verification.md) · [Results](../../case-studies/trpr/README.md)

This example follows the 37-product study. It uses native templates with empty external MSAs throughout. The matched wild-type apo → L-Trp prediction supplies the target motion. Wild type is abbreviated WT.

| Stage | Code | Output in the recorded study |
| --- | --- | --- |
| WT calibration and design | [Calibration](calibration.py), [loss](loss.py), [workflow](workflow.py) | 13 parents and WT, 42 AF3 inputs |
| Precursor AF3 | [Template mapping](templates.py), [input export](refold.py) | 630 models across three states |
| Paired inverse folding | [Preparation](inverse/laser_inputs.py), [LASErMPNN adapter](inverse/query_dual.py), [verification](inverse/verify_dual.py) | 76 draws, 37 distinct products |
| Final AF3 | [Geometry](refold.py) | 1,710 models including WT, 37 ranked products |
| DNA analysis | [Score calculation](dna_scores.py), [figure checks](../../case-studies/trpr/check_figures.py) | 840 models across WT and six designs |

## Verify the published tables locally

```bash
python case-studies/trpr/check_figures.py
```

This requires only the Python standard library. Raw structures, AF3 weights and third-party model weights are excluded from this repository.

## Reproduce the study stages

Run from the repository root. Use the [Hallucination Lab environment](../../docs/getting-started/install.md) with authorized AF3 parameters for the design stage, an AF3 installation for refolding, and a separate LASErMPNN environment for inverse folding. Keep the working directory across stages. Use a fresh output directory for each study.

### 1. Generate the parent inputs

```bash
python examples/trpr/run.py --check
python examples/trpr/run.py --output runs/trpr/designed
```

Inspect `ready` and `message` before starting the second command. The calibrated WT [reference](data/provenance.json) ships with the example. The original design stage ran on a 32 GB RTX 5090. A 24 GB RTX 4090 ran out of memory during WT scoring. The `num_msa` field describes model capacity. Both A3M inputs are empty.

### 2. Refold WT and all 13 parents

In the AF3 environment, set `AF3_RUNNER` to the local AF3 3.0.3 entry point and `AF3_MODEL_DIR` to the authorized parameter directory. The study used the following settings. The input JSON files already specify seeds 42, 137 and 2026.

```bash
python "$AF3_RUNNER" --input_dir="$PWD/runs/trpr/designed/af3_inputs" \
  --output_dir="$PWD/runs/trpr/precursor_af3" --model_dir="$AF3_MODEL_DIR" \
  --run_data_pipeline=false --num_diffusion_samples=5 --num_recycles=10 \
  --flash_attention_implementation=triton --buckets=256
```

### 3. Decode all parents

Use the [LASErMPNN checkout used by the study](https://github.com/polizzilab/LASErMPNN/tree/e70f2c6d765416f7e29d51bfd6d4e08496438878) with its dependencies, Biopython and RDKit. Set `LASERMPNN_ROOT` to that repository directory, named `LASErMPNN`. The adapter checks the model source and checkpoint hashes. It uses the upstream `laser_weights_0p1A_nothing_heldout.pt` in the checkout’s `model_weights` directory.

```bash
python examples/trpr/inverse/run.py runs/trpr --lasermpnn "$LASERMPNN_ROOT"
```

The recorded run used CPU decoding. The adapter applies the study’s symmetric sampling change in memory without editing the upstream checkout. Add `--verify-only` to check an existing study. The product count can vary with model outputs. The registry retains one ID per distinct decoded sequence and records duplicate draws.

### 4. Refold products and compare with WT

Return to the AF3 environment for the first command. The evaluator uses NumPy and Biopython. The original run reused three matching WT cases between stages. The commands below include all three WT cases in each run so no external archive is required.

```bash
python "$AF3_RUNNER" --input_dir="$PWD/runs/trpr/inverse/af3_inputs" \
  --output_dir="$PWD/runs/trpr/final_af3" --model_dir="$AF3_MODEL_DIR" \
  --run_data_pipeline=false --num_diffusion_samples=5 --num_recycles=10 \
  --flash_attention_implementation=triton --buckets=256
python examples/trpr/refold.py evaluate runs/trpr/inverse --predictions runs/trpr/final_af3
```

See `runs/trpr/inverse/af3_evaluation/ranking.csv` for final geometry ranks. The separate [DNA comparison](../../case-studies/trpr/sources.md) uses 12 seeds. The figure checker reproduces it from archived chain-pair scores without submitting predictions.

**AlphaFold 3 output** is subject to the included [Output Terms of Use](TERMS_OF_USE.md) and [binding notice](Legally%20Binding%20Terms%20of%20Use.txt). Cite [Abramson et al. (2024)](https://doi.org/10.1038/s41586-024-07487-w).
