# TrpR as a candidate melatonin sensor

[Slides](../../README.md#presentation) · [中文](study.zh-CN.md) · [Figure sources](sources.md) · [Method and code](../../examples/trpr/README.md)

The question is whether melatonin can induce the movement of TrpR’s DNA-recognition arms that normally accompanies L-tryptophan binding. A soluble reporter could help compare melatonin-producing yeast strains. This study examines predicted motion and interface confidence. The proposed reporter has yet to be tested in yeast.

## Two comparisons, two leaders

| Quantity | WT with L-Trp | TRP-L10 with melatonin | TRP-L20 with melatonin |
| --- | ---: | ---: | ---: |
| Predicted rotation | 14.17° | 13.44° | 13.92° |
| Motion projection q | 1.000 | 0.928 | 0.974 |
| 3D error | 0.00000 | 0.01606 | 0.01619 |
| Mean paired change in protein–DNA ipTM | +0.2904 | +0.0942 | +0.3019 |
| Seeds with a higher ipTM | 12/12 | 9/12 | 12/12 |

**TRP-L10** ranks first by [3D error](data/slide-09.csv), which combines the angle, motion vector and both endpoint geometries. **TRP-L20** ranks second. Its angle is closer to WT, and it has the largest mean ipTM increase among the [six designs tested with DNA](data/dna-top-six.csv). The presentation follows TRP-L20 through both comparisons.

## How the study was scored

The two-state calculation used native protein templates with empty paired and unpaired MSA fields. The apo state used 3WRP. Both ligand states used 1WRP. The target motion came from WT predictions under the same conditions.

All 13 parents passed through paired LASErMPNN inverse folding. There were 76 draws and 37 distinct non-WT products. One matched a parent, leaving 36 sequences different from every parent. Only decoded products enter the final ranking.

- **Geometry without DNA.** WT and 37 products were each predicted without ligand, with L-Trp and with melatonin. Three seeds and five samples per state yielded 1,710 models, including 45 WT models. The score uses the aligned average over 15 models per state.
- **Cofolding with DNA.** WT and the six lowest-error designs were each modeled with and without their respective ligands. Twelve seeds and five samples per state yielded 840 models. The [paired data](data/slide-10.csv) show the two groups in the talk.

TRP-L20’s median interface confidence rose from 0.4300 to 0.7188. WT rose from 0.5213 to 0.8100. TRP-L20 starts lower and ends lower despite its larger mean increase. The template changes along with the ligand, so these comparisons cannot isolate a ligand effect or establish DNA affinity, specificity or reporter activity.

[Analysis and attribution](sources.md) · [Validation record](../../examples/trpr/verification.md)

**AlphaFold 3 outputs and derived results** are subject to the [Output Terms of Use](TERMS_OF_USE.md) and [binding notice](Legally%20Binding%20Terms%20of%20Use.txt). See [Abramson et al. (2024)](https://doi.org/10.1038/s41586-024-07487-w).
