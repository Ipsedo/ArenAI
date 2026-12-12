"""Why the advantage carries no credit for turning the gun toward the nearest enemy: piece by piece.

Usage: turn_credit_decomposition.py <save folder> <probe prefix> [<probe prefix> ...] [--gamma 0.998]
       [--lam 0.95] [--scale 1]
Needs <prefix>.csv (value, aim_p) and <prefix>_rewards.csv of a sampled probe; <save>/return_scaler.pt.
z = (atanh(act_canon_x) - mu) / sigma, signed toward the nearest enemy. Cells: nearest off-field |yaw| 30-150 deg
by distance, in view 5-30 deg < 100 m, each split armed (shells > 0) / dry. Per cell, slope of X on z
(X per sigma of yaw noise, se = sd(residual) / (sd(z) sqrt n)) for:
  persistence dyaw_k : |yaw|_{t+k} - |yaw|_t (deg, k = 1, 5, 10, 30, same life) -- does the gesture last
  adv run   : norm(GAE_lam(r / sigma_R, critic) + c F / sigma_R), F = gamma P' (1 - e) - P  (the trainer's)
  gae event : GAE_lam(r / sigma_R, critic)
  F one-step: c F / sigma_R
  G 0.998   : sum_l gamma^l r_{t+l} / sigma_R to the end of the life, critic-free (lambda 1)
  G 1       : sum_l r_{t+l} / sigma_R to the end of the life (horizon at its limit)
Known answers first: dyaw_1 < 0 beyond 5 se in view, armed, < 100 m (the noise moves the gun toward the enemy);
corr(z, adv run) on every row off-field 60-200 m within 0.02 of 0 (M24 measured 0.3-0.7 % of an oracle).
"""

import argparse

import numpy as np
import pandas as pd
import torch

CELLS = (("off 0-60", 0, 60, 30, 150), ("off 60-100", 60, 100, 30, 150), ("off 100-200", 100, 200, 30, 150),
         ("in 0-100", 0, 100, 5, 30))
LAGS = (1, 5, 10, 30)


def backward_sum(x, decay, reset):
    """out_i = x_i + decay * out_{i+1}, restarted where reset_i (last row of a segment)."""
    out, run = np.zeros(len(x)), 0.0
    for i in range(len(x) - 1, -1, -1):
        if reset[i]:
            run = 0.0
        run = x[i] + decay * run
        out[i] = run
    return out


def slope(z, x):
    m = np.isfinite(x)
    z, x = z[m], x[m]
    zc = z - z.mean()
    b = (zc * (x - x.mean())).sum() / (zc ** 2).sum()
    res = x - x.mean() - b * zc
    return b, res.std() / (z.std() * np.sqrt(len(z))), np.corrcoef(z, x)[0, 1], len(z)


def load(prefix, sigma, gamma, lam, scale):
    cols = ["episode", "step", "tank", "distance", "yaw", "mu_canon_x", "sigma_canon_x", "act_canon_x", "shells",
            "value", "aim_p"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols).merge(
        pd.read_csv(prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    grp = d.groupby(["episode", "tank"])
    nxt = grp.shift(-1)
    cut = ((d.done > 0) | (d.truncated > 0)).values
    gap = (nxt.step.isna() | (nxt.step != d.step + 1)).values
    end = cut | gap
    r = d.reward.fillna(0).values / sigma

    v_next = np.where(cut, 0.0, nxt.value.fillna(0).values)
    delta = r + gamma * v_next - d.value.values
    delta[gap & ~cut] = 0.0
    f = (np.where(cut, 0.0, gamma * nxt.aim_p.fillna(0).values) - d.aim_p.values) / sigma
    d["gae"] = backward_sum(delta, gamma * lam, end)
    d["F"] = scale * f
    raw = d.gae + d.F
    d["adv"] = (raw - raw.mean()) / raw.std()
    d["G0998"] = backward_sum(r, gamma, end)
    d["G1"] = backward_sum(r, 1.0, end)

    life = (cut | gap).astype(int)
    d["life"] = np.concatenate([[0], np.cumsum(life[:-1])])
    for k in LAGS:
        fut = d.groupby("life").yaw.shift(-k).abs()
        d[f"dyaw_{k}"] = fut - d.yaw.abs()

    z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x
    turn = ((nxt.yaw - d.yaw + 180) % 360) - 180
    small = (~end) & (turn.abs() < 40)
    sign = -np.sign(np.corrcoef(d.act_canon_x[small], turn[small])[0, 1])
    d["z"] = z * sign * np.sign(d.yaw)
    d["ok"] = (~end) & (z.abs() < 4) & (d.step >= 10)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("save")
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    sigma = float(dict(torch.jit.load(f"{args.save}/return_scaler.pt").named_buffers())["var"]) ** 0.5
    terms = [f"dyaw_{k}" for k in LAGS] + ["adv", "gae", "F", "G0998", "G1"]

    for prefix in args.prefixes:
        d = load(prefix, sigma, args.gamma, args.lam, args.scale)
        print(f"##### {prefix.split('/')[-1]}  sigma_R {sigma:.3f}  rows {len(d)}  armed {(d.shells > 0).mean():.3f}")

        # known answers
        m = d.ok & (d.distance < 100) & d.yaw.abs().between(5, 30) & (d.shells > 0)
        b, se, _, n = slope(d.z[m].values, d.dyaw_1[m].values)
        print(f"known 1: in view armed dyaw_1 {b:+.3f} deg/sigma ({se:.3f}, {b / se:+.1f} se, n {n})")
        assert b < -5 * se, "the noise does not move the gun toward the enemy: sign or column wrong"
        m = d.ok & d.distance.between(60, 200, inclusive="left") & d.yaw.abs().between(30, 150)
        c = np.corrcoef(d.z[m], d.adv[m])[0, 1]
        print(f"known 2: off-field 60-200 m every row corr(z, adv run) {c:+.4f} (n {m.sum()})")
        assert abs(c) < 0.02, "the replica advantage disagrees with the gradient probe (M24)"

        print(f"{'cell':<12} {'reserve':<6} {'n':>7} {'share':>6} | " + " | ".join(f"{t:>20}" for t in terms))
        for name, lo, hi, a, bb in CELLS:
            cell = d.ok & (d.distance >= lo) & (d.distance < hi) & (d.yaw.abs() >= a) & (d.yaw.abs() < bb)
            for res, sel in (("armed", d.shells > 0), ("dry", d.shells <= 0)):
                m = (cell & sel).values
                out = []
                for t in terms:
                    b, se, _, _ = slope(d.z.values[m], d[t].values[m])
                    out.append(f"{b:+9.4f} ({b / se:+5.1f} se)")
                print(f"{name:<12} {res:<6} {m.sum():>7} {m.sum() / max(cell.sum(), 1):>6.2f} | " + " | ".join(out))


if __name__ == "__main__":
    main()
