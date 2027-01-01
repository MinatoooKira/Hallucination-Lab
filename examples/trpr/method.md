# TrpR v2 objective and workflow

The study adapts the SBP two-state approach to a symmetric TrpR dimer. The apo and both ligand states use native protein templates with empty external MSA fields. One shared pocket sequence is evaluated in apo and melatonin-bound states. The target response is the WT apo → L-tryptophan transition. [loss.py](loss.py) contains the complete differentiable implementation.

## What carries over from SBP

| Component | SBP concept | TrpR implementation |
| --- | --- | --- |
| Shared sequence | One sequence across apo/holo states | One 10-position variable across both states and both protein copies |
| State information | Distogram probabilities | Frozen symmetrized WT apo/Trp probability distributions |
| Bound-state pocket | Ligand proximity | Named indole-atom distances, tail proximity and short-range crowding |
| Fold preservation | Maintain a plausible fold | Separate core, dimer and recognition-arm distance groups |
| Motion | State-dependent distance constraints | Signed motion projection and residual with balanced contraction/expansion |
| Refolding | External structure prediction | Three-condition AF3 plus matched WT and seed-wise geometry |

The TrpR callback replaces the SBP objective through the public Python interface. DNA is not part of the differentiable inputs. The recognition-arm geometry acts as the structural proxy during design.

## Matched WT calibration

The [template mapping](templates.py) assigns 3WRP to apo and 1WRP to both ligand states. Both protein copies share the same 107-residue query. [Calibration](calibration.py) averages WT distance distributions over both symmetry-related copies and three seeds. The sign of the predicted WT shift defines the motion direction. The motion term retains pairs whose direction agrees in both copies and every seed, giving 15 contractions and 89 expansions. Each group contributes half of the squared reference shift. [Input provenance](data/provenance.json) records the immutable reference used by the example.

## Six loss terms

Let P be a predicted pair-distance distribution over 64 bins and R its frozen WT reference. Define the CDF difference over the 63 finite thresholds.

$$G_k(P,R)=\sum_{b=0}^{k}(P_b-R_b),\qquad k=0,\ldots,62.$$

The open-ended final bin receives no invented distance. The implementation uses the original AF3 finite grid with spacing 0.3125 Å. Pair weights and normalization scales are stored in `reference.npz` and checked on load.

$$L=0.15L_{apo}+0.20L_{on}+0.30L_{motion}+0.20L_{ligand}+0.10L_{fold}+0.05L_{prior}.$$

Smaller is better. The internal implementation revision is v2.1, labelled v2 in the presentation.

For the two protein copies, the aggregation operator penalizes imbalance.

$$M(x_1,x_2)=\frac{x_1+x_2}{2}+0.25\left(\sqrt{(x_1-x_2)^2+10^{-6}}-10^{-3}\right).$$

Apo and bound-state losses compare CDFs to their separate WT references, with pair weights w and frozen scale S_C.

$$L_{apo}=M\!\left(\sum_iw_i\frac{\|G(P^A_{apo,i},R_{apo,i})\|^2}{S_C},\sum_iw_i\frac{\|G(P^B_{apo,i},R_{apo,i})\|^2}{S_C}\right).$$

The on term uses the same expression for the predicted holo state and WT Trp reference.

For each protein copy, define a signed finite-grid shift u for the predicted transition and v for the reference transition.

$$u_i=0.3125\sum_kG_k(P_{apo,i},P_{holo,i}),\qquad v_i=0.3125\sum_kG_k(R_{apo,i},R_{Trp,i}).$$

$$q_s=\frac{\sum_iw_i^{motion}u_{s,i}v_i}{S_D},\qquad r_s=\frac{\sum_iw_i^{motion}(u_{s,i}-q_sv_i)^2}{S_D}.$$

$$L_{motion}=M((q_A-1)^2+r_A,(q_B-1)^2+r_B)+0.25(q_A-q_B)^2.$$

Here S_D is the weighted squared reference shift. Contracting and expanding pairs each contribute half the reference energy. q is a dimensionless distance-motion projection. Coordinate angles are calculated after AF3 refolding.

The fold term averages normalized CDF disagreement over three groups, two states and both copies. The groups cover the core, dimer interface and recognition arm. Each group uses its own WT distributions and pair-count average.

For ligand scoring, the two complete C/D assignments are evaluated jointly. A normalized soft minimum with temperature 0.08 chooses between them, ensuring that one ligand cannot satisfy both pockets. The ring component uses the robust penalty ρ(z)=2(√(1+z²)−1) on named indole-atom distances at scale 1.25 Å. Tail proximity and short-range crowding contribute separately.

$$L_{ligand}=0.60L_{ring}+0.20L_{tail}+0.20L_{crowd}.$$

The sequence prior counts each shared position once.

$$L_{prior}=\frac{1}{10}\sum_{i\in pocket}(1-p_i(\mathrm{WT}_i)).$$

During discrete scoring this becomes the fraction of mutated positions. During optimization it differentiates through sequence probabilities.

## Gradient check and sequence proposal

Two backward passes hold the WT logits fixed, one with the complete objective and one excluding the sequence prior. Their difference must agree with the analytic prior gradient within 2% relative error. Every editable position must have a finite nonzero structural gradient. This excludes an apparent gradient generated entirely by the prior.

The pilot proposes ten single substitutions and scores the three pairwise combinations of the leading singles. All 13 parents enter precursor AF3. The parent score determines processing order and does not remove parents.

## Paired inverse folding

The [input adapter](inverse/laser_inputs.py) selects the top AF3 model for each parent in the apo and melatonin states. The [study adapter](inverse/query_dual.py) uses the upstream LASErMPNN tied sampler for the two states. The two protein copies share one residue choice at each position. Both states and both chain copies receive equal weight.

The [registry](inverse/registry.py) assigns a final ID only after a real draw. A repeated sequence retains its previous ID, including WT. A product matching a parent is kept with its provenance. Sampling for one parent ends at three new distinct products or twelve draws. In this study, 76 draws yielded 37 distinct non-WT products. The [verifier](inverse/verify_dual.py) checks parent coverage, fixed positions, decoded identities, duplicates and the final manifest.

## Independent three-dimensional comparison

After core alignment and symmetric dimer averaging, let a and b be the candidate apo and holo recognition-arm coordinates. A and B are the matched WT apo and Trp coordinates. Write u=b−a, v=B−A and d=RMS(v).

$$q_{3D}=\frac{u\cdot v}{v\cdot v}.$$

$$E_{3D}=0.30\,\mathrm{mean}_{s=A,B}\left(\frac{\theta_s}{\theta_s^{WT}}-1\right)^2+0.30\frac{\mathrm{RMS}(u-v)^2}{d^2}+0.20\frac{\mathrm{RMS}(a-A)^2}{d^2}+0.20\frac{\mathrm{RMS}(b-B)^2}{d^2}.$$

The reference frame uses the 3WRP crystal core. The state transition is derived from WT AF3 predictions. Ranking uses E₃D in ascending order. Per-seed results accompany the ensemble summary. The ligand-design loss and this coordinate metric are distinct quantities.

## DNA cofolding

After ranking, the [pipeline](pipeline.py) selects the six lowest E₃D values, or all products if fewer than six remain. The [DNA stage](cofold.py) adds the [1TRO operator](data/operator.json) to both states of each selected product and WT. Protein chains A and B and DNA chains C and D are present in both states. The ligand-bound state adds E and F. Templates follow the protein-only predictions. The WT pair uses L-tryptophan and the product pairs use melatonin.

For each model the [scorer](dna_scores.py) averages each of AC, AD, BC and BD in both directions, then averages the four values. For each of 12 seeds it subtracts the apo median from the bound median over five models per state. The mean paired change determines the separate DNA ranking. The [recorded results](../../case-studies/trpr/README.md) illustrate why both the baseline and the change matter. The template changes with ligand state and ipTM describes prediction confidence, so the comparison cannot establish a change in affinity.
