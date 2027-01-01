"""TrpR v2.1. Fixed WT calibration and symmetric dual-state loss for HL 2.0.
Only use matching WT representation, model and MSA protocol. No DNA or coordinates
are present in a distogram. All signed amplitudes here are dimensionless proxies.
"""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = dict(apo=0.15, on=0.20, motion=0.30, ligand=0.20, fold=0.10, prior=0.05)
EDGES = 2.3125 + 0.3125 * np.arange(63)
CENTER = np.r_[EDGES - 0.15625, EDGES[-1] + 0.15625]


def load_targets():
    with np.load(ROOT / "data/reference.npz", allow_pickle=False) as z:
        d = dict(z)
    check_reference(d)
    return d


def check_reference(d):
    for group in ("pair", "f0", "f1", "f2"):
        for kind in ("a_", "t_"):
            p = d[kind + group]
            if (
                p.shape != (len(d[group]), 64)
                or not np.all(np.isfinite(p))
                or p.min() < 0
                or np.max(abs(p.sum(-1) - 1)) > 1e-5
            ):
                raise ValueError("Invalid reference distribution")
    w = d["w"]
    if not np.all(w > 0) or abs(w.sum() - 1) > 1e-6 or len(w) != len(d["pair"]):
        raise ValueError("Invalid pair weights")
    gap = np.cumsum(d["a_pair"].astype(float) - d["t_pair"], axis=-1)[:, :-1]
    wm = d["w_motion"]
    shift = 0.3125 * gap.sum(-1)
    if not np.all(wm >= 0) or not np.isclose(wm.sum(), 1.0):
        raise ValueError("Invalid motion weights")
    if int(d["balanced"]) != 1:
        raise ValueError("Need v2.1 balanced reference")
    if str(d.get("motion_reference", "")) != "predicted_WT_apo_to_Trp":
        raise ValueError("Need matched WT prediction reference")
    direction = d["motion_direction"]
    if direction.shape != shift.shape or not np.array_equal(direction, np.sign(shift)):
        raise ValueError("Motion direction must come from WT predicted shift")
    for sign in (-1, 1):
        group = (direction == sign) & (wm > 0)
        if (
            group.sum() < 3
            or not np.all(shift[group] * sign > 0)
            or not np.isclose(wm[group] @ (shift[group] ** 2), 0.5 * d["scale_d"], rtol=1e-5)
        ):
            raise ValueError("Motion support must match the two directions")
    for k, v, weights in (("scale_cdf", (gap**2).sum(-1), w), ("scale_d", shift**2, wm)):
        if not (weights @ v > 1e-6 and np.isclose(weights @ v, d[k], rtol=1e-5)):
            raise ValueError("Invalid or degenerate WT calibration")


def rho(x):
    return 2 * (j.sqrt(1 + x * x) - 1)


def mean2(v):
    return j.mean(v) + 0.25 * (j.sqrt((v[0] - v[1]) ** 2 + 1e-6) - 0.001)


def protein(d, apo, on):
    """No ligand channels. Compare with separate symmetrized WT apo/Trp distributions."""
    w = j.asarray(d["w"], j.float32)
    scale = j.asarray(d["scale_cdf"], j.float32)
    den = j.asarray(d["scale_d"], j.float32)

    def paired(fn, p):
        i, k = p.T
        return j.stack([fn(i, k), fn((i + 107) % 214, (k + 107) % 214)])

    def cdfdiff(x, y):
        # 63 thresholds. No distance is assigned to the open-ended final bin.
        return j.cumsum(x[..., :63] - j.asarray(y, j.float32)[..., :63], axis=-1)

    def distance2(gap):
        return j.sum(gap**2, axis=-1) / scale

    a, b = paired(apo, d["pair"]), paired(on, d["pair"])
    ar, br = [j.asarray(d[k], j.float32) for k in ("a_pair", "t_pair")]
    A = mean2(distance2(cdfdiff(a, ar)) @ w)
    B = mean2(distance2(cdfdiff(b, br)) @ w)
    # Signed shift of a finite-grid distance statistic. Width is assessed separately.
    u = 0.3125 * j.sum(cdfdiff(a, b), axis=-1)
    v = 0.3125 * j.sum(cdfdiff(ar, br), axis=-1)
    wm = j.asarray(d["w_motion"], j.float32)
    q = (u @ (wm * v)) / den

    def group_amplitude(sign):
        return j.mean(u @ (wm * v * (v * sign > 0))) * 2 / den

    residual = ((u - q[:, None] * v) ** 2 @ wm) / den
    motion_arms = (q - 1) ** 2 + residual
    asym = 0.25 * (q[0] - q[1]) ** 2
    M = mean2(motion_arms) + asym
    fold = []
    for k in ("f0", "f1", "f2"):
        fold.append(
            j.mean(
                j.stack(
                    [
                        j.mean(distance2(cdfdiff(paired(fn, d[k]), d[state + k])))
                        for fn, state in ((apo, "a_"), (on, "t_"))
                    ]
                )
            )
        )
    F = j.mean(j.stack(fold))
    sub = WEIGHTS["apo"] * A + WEIGHTS["on"] * B + WEIGHTS["motion"] * M + WEIGHTS["fold"] * F
    return dict(
        apo=A,
        on=B,
        motion=M,
        fold=F,
        protein_subtotal=sub,
        amplitude_A=q[0],
        amplitude_B=q[1],
        amplitude=j.mean(q),
        expanding=group_amplitude(1),
        contracting=group_amplitude(-1),
        off_axis=j.mean(residual),
        off_axis_A=residual[0],
        off_axis_B=residual[1],
        asymmetry_penalty=asym,
        fold_core=fold[0],
        fold_dimer=fold[1],
        fold_recognition=fold[2],
    )


def kernel(d, apo, on, prior):
    """Normalized probability accessors in canonical A B [C D] order, with two ML1 ligands."""
    terms = protein(d, apo, on)
    c = j.asarray(CENTER, j.float32)

    def dev(P, t, scale=1.0):
        return j.sum(P * rho((c - j.asarray(t, j.float32)[..., None]) / scale), axis=-1)

    # Compare nine named indole atoms to each of two crystal sites, no independent refit.
    # One full C/D assignment per dimer. Never let one ligand satisfy both sites.
    def cost(site, chain):
        i = (d["ring_i"] + site * 107) % 214
        p = on(i[:, None], 214 + 17 * chain + np.arange(9)[None, :])
        return j.mean(dev(p, d["ring_d"], 1.25))

    costs = j.stack([mean2(j.stack([cost(0, k), cost(1, 1 - k)])) for k in (0, 1)])
    ring = -0.08 * (jax.scipy.special.logsumexp(-costs / 0.08) - j.log(2.0))
    # Both methoxy and acetamide ends should have some protein proximity.
    # This is only a coarse packing proxy, not a contact energy.
    p = on(np.arange(214)[None, :, None], np.arange(214, 248).reshape(2, 1, 17))
    window = j.sum(p[..., 3:19], axis=-1)
    near = j.max(window, axis=1)
    ends = j.stack([near[:, 9], (near[:, 15] + near[:, 16]) / 2], axis=1)
    tail = mean2(j.mean((jax.nn.relu(0.5 - ends) / 0.5) ** 2, axis=-1))
    crowd = mean2(j.mean(j.sum(p[..., :2], axis=(1, 3)), axis=-1))
    P = 0.60 * ring + 0.20 * tail + 0.20 * crowd
    total = terms["protein_subtotal"] + WEIGHTS["ligand"] * P + WEIGHTS["prior"] * prior
    return total, dict(**terms, ligand=P, prior=prior, ring=ring, tail=tail, crowd=crowd)


def _layout(view, holo, pool):
    m = view.topology_map
    expected = {"A": ("protein", (0, 107)), "B": ("protein", (107, 214))}
    if holo:
        expected.update(C=("ligand", (214, 231)), D=("ligand", (231, 248)))
    spans = {c.chain_id: (c.kind, tuple(c.token_span)) for c in m.chains}
    if spans != expected or len(m.chains) != len(spans):
        raise ValueError("Unexpected chains, lengths or order")
    for c in m.chains:
        if c.kind == "ligand" and (
            c.ligand_spec.kind != "ccd" or tuple(c.ligand_spec.ccd_ids) != ("ML1",)
        ):
            raise ValueError("Only CCD ML1 supported")
        if c.kind == "protein" and tuple(c.residue_span) != tuple(c.token_span):
            raise ValueError("Unexpected protein spans")
    tied = {"A": {}, "B": {}}
    for b in m.design_bindings:
        for pos, var in zip(b.residue_indices, b.var_indices, strict=True):
            if pos not in pool or pos in tied[b.chain_id]:
                raise ValueError("Outside proposed pocket mask or duplicate binding")
            tied[b.chain_id][pos] = (b.var_id, int(var))
    if tied["A"] != tied["B"]:
        raise ValueError("Untied monomers")
    if view.distogram.probs.shape != ((248, 248, 64) if holo else (214, 214, 64)):
        raise ValueError("Invalid unpadded T x T x 64 shape")
    return tied["A"]


def _ordering(view, atom_order):
    # AF3 references encode ligand atom names as up to 4 ASCII codes minus 32.
    f = view.atom_map.af3_atom_features
    active = j.asarray(f.ref_mask[214:248], bool)
    chars = j.asarray(f.ref_atom_name_chars[214:248])
    actual = j.sum(j.where(active[..., None], chars, 0), axis=1).reshape(2, 17, 4)
    wanted = j.asarray([[ord(x) - 32 for x in str(a).ljust(4)] for a in atom_order])
    eq = j.all(wanted[None, :, None, :] == actual[:, None, :, :], axis=-1)
    valid = (
        j.all(j.sum(active, axis=1) == 1)
        & j.all(j.sum(eq, axis=2) == 1)
        & j.all(j.sum(eq, axis=1) == 1)
    )
    perm = j.argmax(eq, -1) + j.asarray([[214], [231]])
    return j.concatenate([j.arange(214), perm.reshape(-1)]), valid


def make_loss(d=None):
    """Return a Python loss= callback for two states named apo and holo; no built-in SBP preset."""
    d = load_targets() if d is None else d
    check_reference(d)
    pool = set(map(int, d["editable_pool"]))

    def trpr_ml1_loss(step):
        states = step.input.states
        if set(states) != {"apo", "holo"}:
            raise ValueError("Require exactly apo and holo")
        a, b = states["apo"], states["holo"]
        ties = _layout(a, False, pool)
        if ties != _layout(b, True, pool):
            raise ValueError("Untied states")
        order, ok = _ordering(b, d["atom_order"])
        aa = j.asarray(a.seq_binding.token_seq, j.float32)
        bb = j.asarray(b.seq_binding.token_seq, j.float32)
        if aa.shape != (214, 20) or bb.shape != aa.shape:
            raise ValueError("Incorrect protein channels")
        wt = j.asarray(d["wt_index"], j.int32)
        fixed = np.array(sorted(set(range(107)) - set(ties)), int)
        ok = (
            ok
            & j.all(j.abs(aa - bb) < 1e-5)
            & j.all(j.abs(aa[:107] - aa[107:]) < 1e-5)
            & j.all(j.argmax(aa[fixed], -1) == wt[fixed])
        )
        for view in (a, b):
            di = view.distogram
            ok = (
                ok
                & j.all(di.pair_valid_mask)
                & j.all(j.abs(di.bin_edges - j.asarray(EDGES, j.float32)) < 0.001)
            )
        ix = np.array(sorted(ties), int)
        # Count each tied mutation once. Evaluation uses hard sequence.
        v = a.seq_binding.probs if step.index is not None else aa
        prior = (
            j.mean(1.0 - j.asarray(v, j.float32)[ix, wt[ix]])
            if len(ix)
            else j.asarray(0.0, j.float32)
        )

        def ap(i, k):
            return j.asarray(a.distogram.probs[i, k], j.float32)

        def ho(i, k):
            return j.asarray(b.distogram.probs[order[i], order[k]], j.float32)

        value, terms = kernel(d, ap, ho, prior)
        # Invalid or incomplete inputs must fail the engine's finite check under JIT.
        return j.where(ok, value, j.nan), dict(**terms, layout_ok=ok.astype(j.float32))

    return trpr_ml1_loss
