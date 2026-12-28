# Verification of the runnable example

The example ports the original study code into a self-contained directory using Hallucination Lab's public Python API.

| Check | Evidence |
| --- | --- |
| Objective preservation | `loss.py` differs from the validated historical source only in its local resource-directory definition |
| Data identity | SHA-256 digests for the reference, WT, MSA and crystal are recorded in `data/provenance.json` |
| Software checks | 42 tests passed across the TrpR, command and saved-result test modules. Numerical checks include reversed motion, finite-difference derivatives, ligand atom mapping and coordinate invariance |
| Result handling | Tests verify complete AF3 sample requirements, query substitution and preservation of alignment backgrounds |
| Packaging | Source distribution and wheel build successfully |

The prior study validated the complete native model backward pass under Hallucination Lab 2.0.0. That historical run checked all 10 shared pocket positions and measured a prior-gradient relative error of approximately 1.62 × 10⁻⁷. Its metadata is retained in `data/provenance.json`.

The archived-model regression re-read 225 existing AF3 mmCIF structures and recomputed 40 ensemble and matched-seed metric rows. Maximum absolute differences from the original records were exactly zero for 3D error, rotation angle, projection q and motion-vector error. Numerical test tensors are software fixtures. The archived-model regression uses the original predictions.

## Compatibility from 2.0.0 to 2.0.1

The upstream comparison from `a69e7f7` to `ff08e6d` changes recovery, reference parsing and accelerated CUDA pullback handling. The loss callback interface, native core backward implementation, optimizer, configuration defaults and dependency versions are unchanged. This example uses native JAX, frozen reference arrays and fresh runs. The existing 84-candidate study remains attributed to its original software version.

## Release GPU run

Hallucination Lab 2.0.1 completed the full example on one NVIDIA GeForce RTX 5090 with the native JAX backend. Both WT backward checks passed, all 13 candidates received discrete scores, the top four sequences were exported, and all 15 AF3 inputs were generated. The prior-gradient relative error was 1.71e-07. Machine-readable measurements are in [release_validation.json](data/release_validation.json).

A preliminary run on a 24 GB RTX 4090 exhausted GPU memory under the unchanged 10-recycle protocol. The working configuration uses 32 GB VRAM. The local software suite has 42 passing tests. Documentation, source archive and wheel builds also passed. Fresh source-archive extraction passed the static input check.

This release test stopped after generating AF3 inputs. It did not launch a new AF3 prediction cohort. The evaluator was separately validated against the 225 archived structures described above.
