# Figure data and provenance

[Study](README.md) · [中文研究记录](study.zh-CN.md) · [Presentation](../../README.md#presentation)

The 12 PNG files in [slides](slides) are full-resolution exports of the presentation. All figures use local files so the presentation remains readable without a Figma account.

## Tables behind the figures

| Figure | Data | What each row represents |
| --- | --- | --- |
| [10](slides/10.png) | [3D error and motion projection](data/slide-10.csv) | One of the six lowest-error variants or four examples of extreme projections. Rank is among all 84 variants. |
| [11](slides/11.png) | [Rotation by seed](data/slide-11.csv) | One seed, the two rotations in degrees, their absolute difference and D074’s rank when that seed is omitted. |
| [12](slides/12.png) | [Protein–DNA ipTM by seed](data/slide-12.csv) | One seed and two comparisons. Each delta is the score with the indicated ligand minus the score without a small molecule. All four conditions contain DNA. |

To check the reported gaps and paired gains from these CSV files, run `python3 check_figures.py` in this directory. The check uses the Python standard library and the archived numbers. It does not invoke a prediction model.

## Figure sources

- **Slides 1–3.** The D074 rendering and the melatonin molecule come from the project’s AlphaFold 3 predictions. The receptor illustration uses [PDB 7VGY](https://www.rcsb.org/structure/7VGY). Background reading includes a [yeast melatonin sensor](https://doi.org/10.1038/s41598-024-68633-y), [melatonin production in yeast](https://pubmed.ncbi.nlm.nih.gov/26710256/) and a [review of transcription factor biosensors](https://doi.org/10.3389/fbioe.2021.635265).
- **Slide 4.** [TrpR structure](https://pubmed.ncbi.nlm.nih.gov/3903514/) and the [TrpR–DNA complex](https://pubmed.ncbi.nlm.nih.gov/8176748/) provide biological context. The angle on the slide comes from the AF3 ensemble. The illustrations show individual predictions near the median helix spacing.
- **Slides 5–7.** The [Hallucination Lab SBP example](https://github.com/Terry-Wang-Lynx/Hallucination-Lab/tree/a69e7f7adf415a1d90ea5bfaab21970af1148460/examples/sbp) provided the two-state framework. The open and closed ribose-binding protein illustrations use [PDB 1URP](https://www.rcsb.org/structure/1URP) and [PDB 2DRI](https://www.rcsb.org/structure/2DRI). The revised TrpR score is labeled v2 in the talk.
- **Slides 8–11.** The project aligned the predicted structures on the dimer core and accounted for symmetry before averaging the backbone coordinates. Slide 9 shows the mean arm structures with representative ligand coordinates from wild type (seed 3106, sample 4) and D074 (seed 3102, sample 4). The reported angles use both arms. Models for this comparison did not contain DNA.
- **Slide 12.** The operator DNA came from [PDB 1TRO](https://www.rcsb.org/structure/1TRO). Both cofolded structures are AF3 predictions. The figure shows wild type with L-tryptophan (seed 3102, sample 1) and D074 with melatonin (seed 3104, sample 0). Their interface scores match the group medians. The figure uses a common view and scale.

## Attribution and terms

This archive builds on [Hallucination Lab by Tianyi Wang](https://github.com/Terry-Wang-Lynx/Hallucination-Lab). Its software retains the upstream [Apache 2.0 license](../../LICENSE), [NOTICE](../../NOTICE) and [citation information](../../CITATION.cff).

**AlphaFold 3 output is subject to the [AlphaFold 3 Output Terms of Use](TERMS_OF_USE.md) and the accompanying [Legally Binding Terms of Use](Legally%20Binding%20Terms%20of%20Use.txt).** This applies to the derived figures and data in this archive. The project selected representative predictions, aligned and averaged coordinates, rendered molecular views with PyMOL and computed geometric and confidence summaries. The slides describe predictions, not experimental measurements.

Abramson, J. et al. [Accurate structure prediction of biomolecular interactions with AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w). *Nature* **630**, 493–500 (2024).
