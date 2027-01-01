# TrpR verification record

[Example](README.md) · [Method](method.md) · [Figure checks](../../case-studies/trpr/check_figures.py)

## What ran in the study

[Run counts](data/release_validation.json) come from the completed Hallucination Lab 2.0.0 study. The design step passed the WT gradient control. The relative error against the analytic prior was 1.62 × 10⁻⁷. The native callback recorded both templates and a query-only alignment. The analysis used template-conditioned WT prediction shifts for the motion reference. [Calibration provenance](data/provenance.json) records the reference and input hashes.

All 13 parents underwent paired CPU LASErMPNN decoding after precursor AF3. The 76 draws yielded 37 distinct non-WT products. The two AF3 stages counted 630 and 1,710 models respectively. Both counts include the same 45 WT models. The separate DNA study scored 840 predictions.

## What was replayed for this release

The public checkout targets Hallucination Lab 2.0.1. Packaging replaced cluster-specific locations with paths relative to the example and an explicit LASErMPNN checkout. The following checks used the completed study archive.

- All 42 precursor requests and all 114 final requests matched the original parsed AF3 inputs.
- Both inverse-folding input structures were prepared for each parent. Verification checked the 76 saved decoding records against their sequence indices, parent IDs, source hashes and duplicate flags.
- Evaluation of the 1,710 saved final models recovered the same 37 ranks. All 304 aggregate and seed-specific metric rows agreed to within 10⁻¹⁰. See [numerical differences](data/geometry_regression.json).
- The [DNA calculation](dna_scores.py) reproduced the four chain-pair averages from the 840 AF3 summaries. The public tables contain only scores, with no private file paths or model weights.

## One-command runner

We applied the release files to a clean clone, installed the package into a fresh Python 3.12 environment and replayed the seven orchestration stages using saved model outputs. The replay substituted archived results for design, decoding and inference. The runner prepared inputs, validated outputs, evaluated geometry and regenerated reports. All 14 DNA requests matched the original inputs. The 37 geometry ranks, six DNA gain ranks, 840 model scores and 24 plotted paired changes matched the published records.

We simulated an interruption during the third DNA request. Resume kept two validated cases and requested only the remaining 12. The replay used the private study archive. The portable checks below work without that archive.

We have not run fresh GPU inference or resampled LASErMPNN with the new entry point. The study measurements above come from the earlier staged run. A new run may produce different products, counts and rankings.

## Portable checks

```bash
python3.12 examples/trpr/pipeline.py --verify-archive
python3.12 -m pytest -q tests/test_trpr*.py tests/test_example_configs.py -rs
```

The first command uses only the Python standard library. The tests use the Hallucination Lab dependencies, Biopython and pytest. The optional AF3 import check skips on systems without AlphaFold 3. They check the template mapping, WT motion calibration, objective, finite-difference gradient, sequence registry, missing data handling, geometry invariance and published scores. The software fixtures do not produce study measurements.
