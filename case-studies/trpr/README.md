# TrpR as a candidate melatonin sensor

[Full presentation](../../README.md#presentation) · [中文研究记录](study.zh-CN.md) · [Data and figure sources](sources.md)

**Could a change in the pocket preserve a change in the whole protein?** Wild-type TrpR is a dimeric transcriptional repressor. The two DNA recognition arms move when L-tryptophan binds. This study asks whether a redesigned pocket could couple melatonin to a similar motion.

A soluble repressor could offer a shorter route from sensing a molecule in yeast to controlling a reporter gene. The [published yeast melatonin sensor](https://doi.org/10.1038/s41598-024-68633-y) uses a membrane receptor and downstream signaling. Comparing these architectures motivates the project. Their performance has yet to be compared experimentally.

## From a soluble binding protein to two recognition arms

The starting point was the [solute-binding protein example in Hallucination Lab 2.0.0](https://github.com/Terry-Wang-Lynx/Hallucination-Lab/tree/a69e7f7adf415a1d90ea5bfaab21970af1148460/examples/sbp). The common idea is to evaluate the same sequence in two states. In the SBP example, the question is whether two lobes open and close. For TrpR, the question is whether both recognition arms start in the right place and move in the right direction.

The first score could favor a control in which the protein stayed still. The revised score compared distributions of distances in each state and tracked changes between those distributions. It preferred the native transition in all three held-out comparisons. This control tested whether the score recognized a known motion. The [design slides](../../README.md#design) show the six terms and both versions of the control.

## What the structural comparison showed

All 84 variants went through AlphaFold 3 refolding in three conditions, without ligand, with melatonin and with L-tryptophan. Each condition used 12 seeds and five predictions per seed. That gives **15,120 variant predictions**. The count excludes wild-type controls and the separate DNA cofolding study.

The coordinate comparison used the wild-type transition with L-tryptophan as its reference. It compared the two endpoints, the change in orientation and the displacement of the recognition arms. The projection *q* describes movement along the reference direction. A projection close to one can still hide a displacement perpendicular to that direction. The ranking therefore uses the full 3D error.

| Observation | Interpretation |
| --- | --- |
| TRP-D074 ranked first by 3D error (0.01197), with *q* = 0.947. | Its predicted motion closely followed the reference. |
| D074 with melatonin rotated 12.58°. Wild type with L-tryptophan rotated 12.16°. | The difference between rotations from the averaged structures was 0.42°. |
| The median absolute gap across matched seeds was 0.65°. | This measures seed-to-seed variation using separate mean structures for each seed. |
| D074 ranked first in all 12 leave-one-seed-out comparisons. | The ranking was stable to omitting one seed at a time. |

## What the DNA comparison can tell us

![Two AF3 dimer–DNA models and 12 paired changes in protein–DNA ipTM per condition](slides/12.png)

The blue points already include DNA. Each line joins a seed’s score without a small molecule to its score with the indicated ligand. The score averages the four protein–DNA chain-pair ipTM values within a model. Each point is the median across five models. The values beside the structures are medians across seeds.

| Protein and ligand | Without ligand | With ligand | Mean paired change | Median paired change | Seeds with an increase |
| --- | ---: | ---: | ---: | ---: | ---: |
| WT + L-tryptophan | 0.5200 | 0.5575 | +0.0369 | +0.0375 | 12 / 12 |
| TRP-D074 + melatonin | 0.5438 | 0.5775 | +0.0398 | +0.0450 | 12 / 12 |

Both groups gained about **0.04** on average. The two comparisons use different ligands, so they cannot isolate the effect of the redesign. [AF3 interface confidence](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md) describes a predicted arrangement. An affinity measurement would be needed to show stronger DNA binding. Ligand selectivity and a working yeast reporter also remain open questions.

## Archive scope

This fork records the study, slides and figure data. The study used Hallucination Lab 2.0.0. The fork preserves the upstream 2.0.1 software at [ff08e6d](https://github.com/Terry-Wang-Lynx/Hallucination-Lab/commit/ff08e6d337253b47d87dd122a8a066850570d5d3). The [runnable TrpR example](../../examples/trpr/README.md) integrates the study through the public Python callback API. The upstream engine and built-in task defaults are preserved.

> **AlphaFold 3 output** · Aligned and averaged coordinates, molecular renderings and derived scores are subject to the [Output Terms of Use](TERMS_OF_USE.md) and [binding notice](Legally%20Binding%20Terms%20of%20Use.txt). Cite [Abramson et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07487-w).
