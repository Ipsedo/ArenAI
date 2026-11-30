"""Far target: seen or not stopped? Three stages on one probe export (--features, --sightings).

Usage: seen_vs_stop.py <prefix> [<prefix> ...]   (prefix = probe --output without .csv)
Stage 1 panorama: mask probability at the target column vs empty columns (AUC).
Stage 2 cell: linear decoding of a visible target in the main field from LTC / CNN features.
Stage 3 turret: slew rate when a visible target sits within 5° of the axis, by distance.
"""

import sys

import numpy as np
import pandas as pd

NH = 128
COLUMNS = 64
FIELD = np.radians(39.5)
BUCKETS = [(0, 60), (60, 100), (100, 200), (200, 400)]


def auc(score, target):
    r = pd.Series(score).rank().values
    n1 = target.sum()
    n0 = len(target) - n1
    return (r[target].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def column_of(bearing):
    width = 2 * np.pi / COLUMNS
    return np.floor(COLUMNS / 2 - bearing / width).astype(int) % COLUMNS


def cv_auc(x, pos, neg, groups, folds=5, cap=20000, seed=0):
    rng = np.random.default_rng(seed)
    ip, ineg = np.where(pos)[0], np.where(neg)[0]
    if len(ip) < 50:
        return np.nan, len(ip)
    ip = rng.choice(ip, min(cap, len(ip)), replace=False)
    ineg = rng.choice(ineg, min(cap, len(ineg)), replace=False)
    idx = np.r_[ip, ineg]
    t = np.r_[np.ones(len(ip), bool), np.zeros(len(ineg), bool)]
    g = groups[idx]
    ug = np.unique(g)
    rng.shuffle(ug)
    s = np.zeros(len(idx))
    for f in range(folds):
        te = np.isin(g, ug[f::folds])
        tr = ~te
        a = x[idx[tr]]
        m, sd = a.mean(0), a.std(0) + 1e-6
        xa = (a - m) / sd
        cw = np.where(t[tr], 0.5 / t[tr].mean(), 0.5 / (1 - t[tr].mean()))
        w = np.zeros(xa.shape[1])
        b = 0.0
        for _ in range(300):
            q = 1 / (1 + np.exp(-np.clip(xa @ w + b, -30, 30)))
            r = (q - t[tr]) * cw
            w -= 0.3 * (xa.T @ r / len(r) + 3.0 * w / len(r))
            b -= 0.3 * r.mean()
        s[te] = ((x[idx[te]] - m) / sd) @ w + b
    return auc(s, t), len(ip)


def load(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";")
    feat = np.fromfile(prefix + ".bin", dtype=np.float32)
    width = feat.size // len(d)
    feat = feat.reshape(len(d), width)
    sig = np.fromfile(prefix + "_sightings.bin", dtype=np.float32)
    nb_slots = (sig.size // len(d) - 3 - COLUMNS) // 3
    sig = sig.reshape(len(d), 3 + COLUMNS + 3 * nb_slots)
    for a in (feat, sig):
        assert (a[:, 0] == d.episode.values).all() and (a[:, 1] == d.step.values).all()
        assert (a[:, 2] == d.tank.values).all()
    order = np.lexsort((d.step.values, d.tank.values, d.episode.values))
    d = d.iloc[order].reset_index(drop=True)
    return d, feat[order], sig[order], nb_slots


def analyse(prefix):
    d, feat, sig, nb_slots = load(prefix)
    ltc, cnn = feat[:, 3 : 3 + NH], feat[:, 3 + NH :]
    proba = sig[:, 3 : 3 + COLUMNS]
    slots = sig[:, 3 + COLUMNS :].reshape(len(d), nb_slots, 3)
    bearing, dist, vis = slots[..., 0], slots[..., 1], slots[..., 2] > 0.5
    alive = dist > 0
    groups = (d.episode * 1000 + d.tank).values
    armed = ((d.can_fire == 1) & (d.shells > 0) & (d.step >= 10)).values

    # nearest visible enemy inside the main field
    in_field = alive & vis & (np.abs(bearing) < FIELD)
    dist_f = np.where(in_field, dist, np.inf)
    j = dist_f.argmin(1)
    has = np.isfinite(dist_f.min(1))
    t_dist = np.where(has, dist_f.min(1), np.nan)
    t_bear = np.where(has, bearing[np.arange(len(d)), j], np.nan)
    # control: no living enemy, visible or not, within 45° of the axis
    empty = ~(alive & (np.abs(bearing) < np.radians(45))).any(1)

    print(f"\n#### {prefix}  ({len(d)} decisions, {feat.shape[1] - 3 - NH} CNN features)")

    # stage 1: panorama probability at the target column vs columns with no enemy at all
    occupied = np.zeros((len(d), COLUMNS), bool)
    for s in range(nb_slots):
        ok = alive[:, s]
        c = column_of(bearing[ok, s])
        for k in (-1, 0, 1):
            occupied[np.where(ok)[0], (c + k) % COLUMNS] = True
    neg = proba[~occupied]
    rng = np.random.default_rng(0)
    neg = rng.choice(neg, min(200000, len(neg)), replace=False)
    print("stage 1 panorama, visible enemy at its column vs empty columns (any bearing):")
    for lo, hi in BUCKETS:
        sel = alive & vis & (dist >= lo) & (dist < hi)
        p = proba[np.where(sel)[0], column_of(bearing[sel])]
        a = auc(np.r_[p, neg], np.r_[np.ones(len(p), bool), np.zeros(len(neg), bool)])
        print(f"  {lo:3d}-{hi:3d} m  n {len(p):7d}  p med {np.median(p):.2f}  AUC {a:.3f}")

    # stage 2: is a visible in-field target decodable from the cell / the CNN?
    print("stage 2 decoding, visible target in field at distance vs nothing within 45° (armed):")
    for lo, hi in BUCKETS:
        pos = armed & has & (t_dist >= lo) & (t_dist < hi)
        ng = armed & empty
        a_l, n = cv_auc(ltc, pos, ng, groups)
        a_c, _ = cv_auc(cnn, pos, ng, groups)
        a_p, _ = cv_auc(proba, pos, ng, groups)
        print(f"  {lo:3d}-{hi:3d} m  n+ {n:6d}  LTC {a_l:.3f}  CNN {a_c:.3f}  panorama {a_p:.3f}")
    print("stage 2b side of the target (left vs right), visible in field, armed:")
    for lo, hi in BUCKETS:
        base = armed & has & (t_dist >= lo) & (t_dist < hi) & (np.abs(t_bear) > np.radians(5))
        a_l, n = cv_auc(ltc, base & (t_bear > 0), base & (t_bear < 0), groups)
        a_c, _ = cv_auc(cnn, base & (t_bear > 0), base & (t_bear < 0), groups)
        print(f"  {lo:3d}-{hi:3d} m  n+ {n:6d}  LTC {a_l:.3f}  CNN {a_c:.3f}")

    # stage 3: does the turret stop when the target is on the axis?
    key = groups
    same = np.r_[key[1:] == key[:-1], False]
    slew = np.where(same, np.abs((np.r_[d.turret_yaw.values[1:], 0] - d.turret_yaw.values + 180) % 360 - 180), np.nan)
    m = np.tanh(d.mu_canon_x.values)
    print("stage 3 turret, visible target within 5° of the axis (armed): slew °/decision, share < 3°/decision")
    for lo, hi in BUCKETS:
        sel = armed & has & (t_dist >= lo) & (t_dist < hi) & (np.abs(t_bear) < np.radians(5)) & same
        print(f"  {lo:3d}-{hi:3d} m  n {sel.sum():6d}  slew med {np.nanmedian(slew[sel]):5.1f}  stop {np.mean(slew[sel] < 3):.2f}  |tanh μx| med {np.median(np.abs(m[sel])):.2f}  p_fire {d.p_fire.values[sel].mean():.2f}")
    sel = armed & empty & same
    print(f"  no enemy <45°  n {sel.sum():6d}  slew med {np.nanmedian(slew[sel]):5.1f}  stop {np.mean(slew[sel] < 3):.2f}  |tanh μx| med {np.median(np.abs(m[sel])):.2f}")
    return d, ltc, cnn, proba, has, t_dist, t_bear, armed, empty, groups, slew, same


if __name__ == "__main__":
    for prefix in sys.argv[1:]:
        analyse(prefix)
