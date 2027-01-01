"""WT calibration used to assemble the archived reference.npz."""

import numpy as np


def calibrated(source, probabilities, seeds):
    data = {k: v.copy() for k, v in source.items()}

    def extract(state, seed, pairs):
        i, j = pairs.T
        p = probabilities[state, seed]
        return np.stack([p[i, j], p[(i + 107) % 214, (j + 107) % 214]]).astype(float)

    for group in ["pair", "f0", "f1", "f2"]:
        for state, prefix in [("apo", "a"), ("trp", "t")]:
            data[prefix + "_" + group] = np.mean(
                [extract(state, s, data[group]) for s in seeds], axis=(0, 1)
            ).astype("float32")
    gap = np.cumsum(data["a_pair"].astype(float) - data["t_pair"], axis=-1)[:, :-1]
    shift = 0.3125 * gap.sum(-1)
    direction = np.sign(shift).astype("int8")
    support = np.ones(len(shift), bool)
    for seed in seeds:
        delta = extract("apo", seed, data["pair"]) - extract("trp", seed, data["pair"])
        support &= np.all(direction * 0.3125 * np.cumsum(delta, axis=-1)[..., :-1].sum(-1) > 0, axis=0)
    weights = np.zeros_like(shift)
    counts = {}
    for sign in [-1, 1]:
        selected = support & (direction == sign)
        counts[str(sign)] = int(selected.sum())
        if selected.sum() < 3 or np.sum(shift[selected] ** 2) < 1.0e-6:
            raise ValueError(f"Insufficient consistent WT-prediction direction support {counts}")
        weights[selected] = 0.5 / np.sum(shift[selected] ** 2)
    weights /= weights.sum()
    data.update(
        w_motion=weights,
        balanced=np.array(1),
        scale_cdf=data["w"] @ (gap**2).sum(-1),
        scale_d=weights @ (shift**2),
        calibration_seeds=np.array(seeds),
        motion_direction=direction,
        motion_support=support,
        motion_reference=np.array("predicted_WT_apo_to_Trp"),
        predicted_shift=shift,
    )
    return data, counts
