"""Is the fine aim error readable in the actor's features? Perception vs control of the gun that does not settle.

Usage: fine_error_readout.py <heightmap png> <probe prefix> [<probe prefix> ...]
Needs <prefix>.csv and <prefix>.features (--features: 128 head inputs = input of the linear mu head, then the
256 main-view encoding). Population: step >= 10, nearest living enemy within 5 deg in yaw and in pitch of the
gun axis, eye-to-eye sight line clear of the terrain; by distance band.
Readout: ridge regression of the signed yaw / pitch error (deg), out-of-fold by tank-episode, lambda chosen on
an inner group split. RMSE in deg and R2. The mu head is linear in the head inputs: a linear readout of the
head inputs is exactly what another mu weight vector could output.
Controls: mu_canon_x from the head inputs (must be R2 1.00: row alignment), shuffled target (must be R2 <= 0),
random ReLU expansion of the main-view encoding (non-linear readout), save_0 (random-init floor).
Use: corr(mu, decoded error) and corr(mu, true error) — does the command follow what the head inputs carry.
Confounds (second table, 60-100 and 100-150 m): label timing (yaw one decision earlier / later), camera parallax
(target angles seen from the vision camera, (0, 4, -20) in the gun frame looking at (0, 0, 100)), zoom (rows whose
mean p_zoom over the 4 previous decisions is > 0.9), label ambiguity (rows with no other living tank within 25 deg
of the gun heading, offline heading = chassis_heading + turret_yaw).
Rule written before the first reading: head inputs yaw RMSE <= 0.6 deg at 100-150 m => the error is there, the
command does not use it (control); >= 1.2 deg (the policy's own aim error) => it is not there (perception).
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from weighted_potential_replay import Ground  # noqa: E402

NH = 128
H_PIVOT, EYE = 4.5, 1.5
BANDS = ((0, 60), (60, 100), (100, 150), (150, 250), (0, 250))
WINDOW = 5.0
LAMBDAS = np.logspace(-3, 3, 13)
CAP = 8000
EXPANSION = 512


def gram(x):
    return np.linalg.eigh(x.T @ x)


def fit(g, x, y, lam):
    e, v = g
    return v @ ((v.T @ (x.T @ y)) / (np.maximum(e, 0) + lam * len(y)))


def ridge_oof(x, y, groups, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    pred = np.zeros(len(y))
    for f in range(folds):
        te = np.isin(groups, ug[f::folds])
        tr = ~te
        m, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
        xs, ym = (x - m) / sd, y[tr].mean()
        inner = np.isin(groups, ug[(f + 1) % folds :: folds]) & tr
        core = tr & ~inner
        g = gram(xs[core])
        errors = [((xs[inner] @ fit(g, xs[core], y[core] - ym, lam) - (y[inner] - ym)) ** 2).mean() for lam in LAMBDAS]
        w = fit(gram(xs[tr]), xs[tr], y[tr] - ym, LAMBDAS[int(np.argmin(errors))])
        pred[te] = xs[te] @ w + ym
    return pred


def score(pred, y):
    return np.sqrt(((pred - y) ** 2).mean()), 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def expand(x, seed=0):
    rng = np.random.default_rng(seed)
    xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
    return np.maximum(xs @ rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], EXPANSION)) + rng.normal(0, 1, EXPANSION), 0)


def nearest_sight(d, ground):
    # min over the eye-to-eye line to the nearest living enemy of (line - ground), m; nearest distance, m
    sight, near = np.full(len(d), np.nan), np.full(len(d), np.nan)
    px, pz = d.position_x.values, d.position_z.values
    for idx in d.groupby(["episode", "step"]).indices.values():
        if len(idx) < 2:
            continue
        x, z = px[idx], pz[idx]
        h = np.hypot(x[:, None] - x[None, :], z[:, None] - z[None, :])
        np.fill_diagonal(h, np.inf)
        j = h.argmin(1)
        near[idx] = h.min(1)
        eye = ground(x, z) + H_PIVOT + EYE
        for k in np.where((np.abs(d.yaw.values[idx]) < WINDOW) & (np.abs(d.pitch.values[idx]) < WINDOW))[0]:
            t = np.arange(4.0, max(h[k, j[k]] - 5.0, 4.1), 2.0) / h[k, j[k]]
            line = eye[k] + (eye[j[k]] - eye[k]) * t
            sight[idx[k]] = (line - ground(x[k] + (x[j[k]] - x[k]) * t, z[k] + (z[j[k]] - z[k]) * t)).min()
    return sight, near


def report(prefix, ground):
    d = pd.read_csv(prefix + ".csv", sep=";")
    a = np.fromfile(prefix + ".features", dtype=np.float32)
    a = a.reshape(len(d), a.size // len(d))
    assert (a[:, 0] == d.episode.values).all() and (a[:, 1] == d.step.values).all() and (a[:, 2] == d.tank.values).all()
    order = np.lexsort((d.step.values, d.tank.values, d.episode.values))
    d, feat = d.iloc[order].reset_index(drop=True), a[order][:, 3:].astype(np.float64)
    sight, near = nearest_sight(d, ground)
    box = (d.step.values >= 10) & (np.abs(d.yaw.values) < WINDOW) & (np.abs(d.pitch.values) < WINDOW)
    print(f"\n##### {prefix.rsplit('/', 1)[-1]}: rows {len(d)}, features {feat.shape[1]}, nearest within {WINDOW:g} deg {int(box.sum())}, "
          f"sight clear among them {(sight[box] > 0).mean():.3f}, offline nearest within 3 m of `distance` {(np.abs(near - d.distance.values)[box] < 3).mean():.3f}")
    keep = box & (sight > 0)
    groups = (d.episode.values * 1000 + d.tank.values).astype(int)
    rng = np.random.default_rng(0)
    print("band | n | tank-episodes | target | sd deg | head inputs RMSE (R2) | main-view RMSE (R2) | main-view ReLU expansion RMSE (R2) | "
          "shuffled R2 | mu from head inputs R2 | corr(mu, decoded) | corr(mu, true)")
    for lo, hi in BANDS:
        rows = np.where(keep & (d.distance.values >= lo) & (d.distance.values < hi))[0]
        if len(rows) > CAP:
            rows = np.sort(rng.choice(rows, CAP, replace=False))
        g = groups[rows]
        if len(rows) < 300 or len(np.unique(g)) < 10:
            print(f"{lo}-{hi} | {len(rows)} | {len(np.unique(g))} | too few", flush=True)
            continue
        head, view = feat[rows, :NH], feat[rows, NH:]
        wide = expand(view)
        for target, command in (("yaw", "mu_canon_x"), ("pitch", "mu_canon_y")):
            y, mu = d[target].values[rows], d[command].values[rows]
            decoded = ridge_oof(head, y, g)
            cells = [score(decoded, y), score(ridge_oof(view, y, g), y), score(ridge_oof(wide, y, g), y)]
            shuffled = rng.permutation(y)
            print(f"{lo}-{hi} | {len(rows)} | {len(np.unique(g))} | {target} | {y.std():.2f} | "
                  + " | ".join(f"{r:.2f} ({q:.2f})" for r, q in cells)
                  + f" | {score(ridge_oof(head, shuffled, g), shuffled)[1]:.2f} | {score(ridge_oof(head, mu, g), mu)[1]:.3f}"
                  + f" | {np.corrcoef(mu, decoded)[0, 1]:+.2f} | {np.corrcoef(mu, y)[0, 1]:+.2f}", flush=True)

    confounds(d, feat, keep, groups, rng)


def confounds(d, feat, keep, groups, rng):
    dist, yaw, pitch = d.distance.values, np.radians(d.yaw.values), np.radians(d.pitch.values)
    depth = dist * np.cos(pitch) * np.cos(yaw) + 20
    camera_yaw = np.degrees(np.arctan2(dist * np.cos(pitch) * np.sin(yaw), depth))
    camera_pitch = np.degrees(np.arctan2(dist * np.sin(pitch) - 4, depth) + np.arctan2(4, 120))
    zoom, chained = np.zeros(len(d)), np.ones(len(d), bool)
    for k in range(1, 5):
        same = np.r_[np.zeros(k, bool), groups[k:] == groups[:-k]]
        zoom += np.where(same, np.r_[np.zeros(k), d.p_zoom.values[:-k]], 0) / 4
        chained &= same
    heading, others = np.radians(d.chassis_heading.values + d.turret_yaw.values), np.zeros(len(d), int)
    for idx in d.groupby(["episode", "step"]).indices.values():
        dx = d.position_x.values[idx][None, :] - d.position_x.values[idx][:, None]
        dz = d.position_z.values[idx][None, :] - d.position_z.values[idx][:, None]
        bearing = np.degrees((np.arctan2(dx, dz) - heading[idx][:, None] + np.pi) % (2 * np.pi) - np.pi)
        np.fill_diagonal(bearing, 180.0)
        others[idx] = (np.abs(bearing) < 25).sum(1) - 1

    def subset(rows):
        if len(rows) < 300 or len(np.unique(groups[rows])) < 10:
            return f"{len(rows)}, too few"
        return f"{len(rows)}, %.2f (%.2f)" % score(ridge_oof(feat[rows, :NH], d.yaw.values[rows], groups[rows]), d.yaw.values[rows])

    print("band | n | head inputs R2 of yaw one decision earlier / same / later | main-view same three | camera-frame yaw head RMSE (R2) | "
          "camera-frame pitch head RMSE (R2) | zoom on: n, yaw head RMSE (R2) | alone in the field: n, yaw head RMSE (R2)")
    for lo, hi in ((60, 100), (100, 150)):
        rows = np.where(keep & chained & (dist >= lo) & (dist < hi))[0]
        rows = rows[(rows + 1 < len(d)) & (groups[np.minimum(rows + 1, len(d) - 1)] == groups[rows])]
        if len(rows) > CAP:
            rows = np.sort(rng.choice(rows, CAP, replace=False))
        if len(rows) < 300:
            continue
        g = groups[rows]
        lags = [[score(ridge_oof(feat[rows][:, cols], d.yaw.values[rows + k], g), d.yaw.values[rows + k])[1] for k in (-1, 0, 1)]
                for cols in (slice(0, NH), slice(NH, None))]
        camera = [score(ridge_oof(feat[rows, :NH], t[rows], g), t[rows]) for t in (camera_yaw, camera_pitch)]
        print(f"{lo}-{hi} | {len(rows)} | " + " | ".join(" / ".join(f"{q:.2f}" for q in lag) for lag in lags) + " | "
              + " | ".join(f"{r:.2f} ({q:.2f})" for r, q in camera) + f" | {subset(rows[zoom[rows] > 0.9])} | {subset(rows[others[rows] <= 0])}", flush=True)


if __name__ == "__main__":
    terrain = Ground(sys.argv[1])
    for p in sys.argv[2:]:
        report(p, terrain)
