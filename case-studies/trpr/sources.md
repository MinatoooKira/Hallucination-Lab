# Figure sources and calculations

[Study](README.md) · [中文研究记录](study.zh-CN.md) · [Presentation](../../README.md#presentation)

This chapter contains ten 1920 × 1080 PNG exports. The [checksums](data/slides.sha256) identify the exact files shown in both READMEs. The slides, chart data and validation script work without Figma access.

| Slides | Source |
| --- | --- |
| [1](slides/01.png)–[3](slides/03.png) | Predicted TrpR pocket and melatonin. The receptor illustration uses [PDB 7VGY](https://www.rcsb.org/structure/7VGY). Background reading covers the [GPCR reporter](https://doi.org/10.1038/s41598-024-68633-y), [yeast melatonin production](https://pubmed.ncbi.nlm.nih.gov/26710256/) and [transcription factor biosensors](https://doi.org/10.3389/fbioe.2021.635265). |
| [4](slides/04.png) | The WT reference comes from matched AF3 predictions without DNA. [3WRP](https://www.rcsb.org/structure/3WRP) and [1WRP](https://www.rcsb.org/structure/1WRP) supply the protein templates. |
| [5](slides/05.png)–[6](slides/06.png) | The [SBP example](https://github.com/Terry-Wang-Lynx/Hallucination-Lab/tree/a69e7f7adf415a1d90ea5bfaab21970af1148460/examples/sbp) inspired the [TrpR loss](../../examples/trpr/method.md). The v1/v2 control comparison illustrates how the loss was selected. The [WT calibration](../../examples/trpr/data/provenance.json) records the distributions used for this cohort. |
| [7](slides/07.png) | [Run counts](../../examples/trpr/data/release_validation.json) and [inverse-folding code](../../examples/trpr/inverse/). |
| [8](slides/08.png) | Mean arm coordinates after symmetry-aware core alignment. Representative ligand coordinates are from WT with L-Trp (seed 2026, sample 2) and TRP-L20 with melatonin (seed 137, sample 0). |
| [9](slides/09.png) | [All 37 designs](data/slide-09.csv). The figure highlights ranks 1–6, 9, 33, 32 and 37. The complete table is sorted by 3D error. |
| [10](slides/10.png) | Operator DNA from [1TRO](https://www.rcsb.org/structure/1TRO). Shown are WT with L-Trp (seed 3106, sample 4) and TRP-L20 with melatonin (seed 3106, sample 0). The [24 pairs](data/slide-10.csv) are ensemble summaries across all seeds. |

[Chain-pair scores](data/dna-models.csv) give the bidirectional averages for AC, AD, BC and BD, with two protein chains A/B and two DNA chains C/D. The [analysis code](../../examples/trpr/dna_scores.py) averages these four terms per model and takes the median across five models per seed and state. Each paired change is the bound score minus the apo score for that seed. The [six-design comparison](data/dna-top-six.csv) ranks the mean of the 12 changes. State values in the figure are medians of 12 seed medians.

Run `python case-studies/trpr/check_figures.py` from the repository root to verify the slide checksums, geometric terms, ordering and paired scores with the Python standard library.

## Attribution and terms

This archive builds on [Hallucination Lab by Tianyi Wang](https://github.com/Terry-Wang-Lynx/Hallucination-Lab). Its software retains the upstream [Apache 2.0 license](../../LICENSE), [NOTICE](../../NOTICE) and [citation information](../../CITATION.cff).

**AlphaFold 3 output is subject to the [AlphaFold 3 Output Terms of Use](TERMS_OF_USE.md) and the accompanying [Legally Binding Terms of Use](Legally%20Binding%20Terms%20of%20Use.txt).** This applies to the derived figures and data in this archive. The project selected representative predictions, aligned and averaged coordinates, rendered molecular views with PyMOL and computed geometric and confidence summaries. The slides describe predictions, not experimental measurements.

Abramson, J. et al. [Accurate structure prediction of biomolecular interactions with AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w). *Nature* **630**, 493–500 (2024).
