# TrpR pocket design for melatonin

This runnable example uses the study's differentiable **v2 loss** to redesign the TrpR pocket while tracking the native apo → L-tryptophan motion. It includes a matched gradient check, 13 proposed sequences, discrete two-state scoring, and AF3 input generation and coordinate evaluation.

[中文](README.zh-CN.md) · [Loss equations and SBP adaptation](method.md) · [Study and all 12 slides](../../README.md) · [Recorded input provenance](data/provenance.json)

## Run the example

Use the repository's [Python 3.12 / AF3 installation](../../docs/getting-started/install.md) on one allocated NVIDIA GPU with at least 32 GB VRAM. Activate that environment and run from the repository root.

```bash
python examples/trpr/run.py --check
python examples/trpr/run.py
```

The check prints `ready` and a diagnostic `message`. Running requires `ready=true`, the AF3 Python package, and authorized AF3 weights configured through the normal Hallucination Lab installation. The example uses the **native JAX backend**, 10 recycles and the bundled MSA with `num_msa=1024`, matching the frozen calibration. The unchanged protocol exhausted memory on a 24 GB RTX 4090 in the release test. Use a 32 GB or larger GPU. Use the scheduler's existing GPU assignment and expose one device. Avoid overriding `CUDA_VISIBLE_DEVICES` on a shared node.

The first output directory is `runs/demo-trpr/`. Further runs receive `-1`, `-2`, and so on. A custom `--output` must be a new directory. To execute only the two matched WT backward passes, add `--gradient-only`. The entry point also accepts `--config PATH` using the fields in [example.toml](example.toml).

The script calls the public `hl.Task('engine')`, `Task.run` and `Task.score` APIs. Its loss is an ordinary Python callback. The existing optimization engine and built-in SBP task require no modifications.

## What runs

1. Validate the frozen reference, WT sequence and input hashes.
2. Compute full-loss and structural-loss sequence gradients while holding WT fixed. Check the structural gradient at all 10 positions and compare their difference with the analytic sequence-prior gradient.
3. Propose one non-WT substitution per position from the full gradient. Score WT and the 10 single substitutions with complete hard-sequence evaluations. Add the three double substitutions combining the three best singles.
4. Rank all 13 candidates by the complete loss. Export the first four by default, with WT kept separately.
5. Prepare AF3 inputs for WT and the selected candidates in apo, L-tryptophan and melatonin conditions.

The shared 10-position variable is tied across chains A/B and both states. Holo contains two CCD `ML1` ligands. Ligand atoms are mapped by their AF3 atom names before scoring. The original internal revision is v2.1, labelled **v2** in the presentation. The bundled loss arithmetic is unchanged from that validated implementation.

This entry point reproduces the initial 13-candidate screening procedure. The presentation's 84-candidate cohort came from subsequent expansions and a larger AF3 evaluation. A fresh run is recorded separately from those historical results.

| File | Contents |
| --- | --- |
| `report.md`, `summary.json` | Execution status, software version, device and settings |
| `gradient_check.json`, `gradient.npz` | Both VJPs and the analytic prior check |
| `scores.json`, `ranking.csv` | WT and candidates, sequences, mutations and loss components |
| `selected.json`, `sequences.fasta` | Selected candidate sequences |
| `af3_inputs/`, `af3_manifest.json` | Native AF3 inputs and required seed/sample sets |
| `input_provenance.json` | Frozen input hashes |

Mutation labels in the ranking use UniProt numbering, including the omitted initiating methionine. Array indices and model residue numbers follow the bundled 107-residue construct.

## AF3 refolding and ranking

The native AF3 JSON files contain the frozen alignment background, replace the query with each candidate, and disable templates. The default is three seeds × five diffusion samples per state. Four candidates plus WT require **225 models** across the three conditions.

Activate the environment used by your AF3 installation. Set the paths below to its entry point and authorized model directory. `RUN` is the actual completed design directory printed by the first command.

```bash
RUN=runs/demo-trpr
AF3_SCRIPT=/path/to/alphafold3/run_alphafold.py
AF3_MODELS=/path/to/authorized/model_directory
python "$AF3_SCRIPT" \
  --input_dir="$RUN/af3_inputs" \
  --output_dir="$RUN/af3_predictions" \
  --model_dir="$AF3_MODELS" \
  --run_data_pipeline=false \
  --num_diffusion_samples=5

python -m pip install 'biopython>=1.84'
python examples/trpr/refold.py evaluate "$RUN" \
  --predictions "$RUN/af3_predictions"
```

See the official [AF3 input](https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md) and [output](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md) documentation for the native formats. No database search is required for the prepared inputs. Model weights and inference are still required.

Evaluation verifies protein sequences, chains and the complete seed/sample set before writing `af3_evaluation/ranking.csv` and `all_metrics.csv`. It aligns each dimer to the same crystal core frame, averages both symmetric chain assignments, and calculates the original angle, projection and 3D error against the newly predicted WT apo/Trp reference. Rankings use **3D error ascending**. Results include matched-seed comparisons and the candidate's Trp response.

The crystal supplies an alignment frame. The reference motion comes from AF3 WT predictions. DNA affinity and reporter function require separate measurements.

## Verify the implementation

```bash
python -m pytest -q tests/test_trpr_example.py
```

Numerical tests use synthetic tensors to check reference motion, reversed and static controls, finite-difference gradients, atom ordering, coordinate invariance and input/output handling. They require JAX and NumPy but no GPU or model weights. The [verification record](verification.md) distinguishes these software checks from GPU execution.

**AlphaFold 3 output** is distributed under the included [Output Terms of Use](TERMS_OF_USE.md) and [binding notice](Legally%20Binding%20Terms%20of%20Use.txt). Cite [Abramson et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07487-w). The crystal frame is [PDB 3WRP](https://www.rcsb.org/structure/3WRP).
