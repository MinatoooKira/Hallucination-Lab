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

The release checks used archived predictions. They did not rerun GPU inference or resample LASErMPNN. Model-dependent steps require the corresponding runtime and weights.

## Portable checks

```bash
python case-studies/trpr/check_figures.py
python -m pytest -q tests/test_trpr_example.py tests/test_trpr_archive.py
```

The first command uses only the Python standard library. The tests require the Hallucination Lab dependencies and pytest. They check the template mapping, WT motion calibration, objective, finite-difference gradient, sequence registry, missing data handling, geometry invariance and published scores. The software fixtures do not produce study measurements.
