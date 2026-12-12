"""Does a held yaw jump toward the off-field nearest enemy pay more than the same jump away from it?

Usage: jump_credit.py <save folder> <probe prefix> [<probe prefix> ...] [--gamma 0.998] [--visible <heightmap png>]
Needs <prefix>.csv, <prefix>_rewards.csv, <prefix>_jumps.csv of a probe run with --jump_every (one tank in four
turns at full rate by --jump_deg toward / away, 50 / 50, from its nearest enemy 30-150 deg off; the policy drives the
rest) and <save>/return_scaler.pt.
Known answer: |yaw| of the nearest at the end of the jump (+ceil(deg / 18) + 1 decisions) falls for toward jumps
and rises for away jumps, each beyond 5 se.
Per jump: G = sum_l gamma^l r_{t+l} / sigma_R from the jump start to the end of the tank's life, at gamma and at 1;
hits (positive reward steps) within 100 decisions. Effect = mean(toward) - mean(away), se over episodes.
--visible: also on the jumps whose nearest enemy has a clear eye-to-eye line at the jump start; with --jump_sd
exports, slope of G on the signed jump (deg, toward > 0) and G of the jumps that land the enemy within 22.5 deg.
Rule (written before the launch): G_gamma toward - away > 2 se => a single bearing decision of that size is credited
by the event return under the current policy; within 2 se => not credited (the policy undoes it or the plateau holds).
Rule for --jump_sd exports (option B explored as in training): visible-jump slope of G on the signed jump > 2 se
=> B has a policy gradient at that exploration width; within 2 se => it has none.
"""

import argparse

import numpy as np
import pandas as pd
import torch

from turn_credit_decomposition import backward_sum
from weighted_potential_replay import Ground

H_PIVOT, EYE = 4.5, 1.5


def sight(d, rows, ground):
    """Min over the eye-to-eye segment to the nearest other tank of (line - ground), m, for the given row indices."""
    out = np.full(len(rows), np.nan)
    by = d.groupby(["episode", "step"]).indices
    px, pz = d.position_x.values, d.position_z.values
    for n, r in enumerate(rows):
        idx = by[(d.episode.iat[r], d.step.iat[r])]
        x, z = px[idx], pz[idx]
        k = np.where(idx == r)[0][0]
        h = np.hypot(x - x[k], z - z[k])
        h[k] = np.inf
        j = h.argmin()
        t = np.arange(4.0, max(h[j] - 5.0, 4.1), 2.0) / h[j]
        e0, e1 = ground(x[k], z[k]) + H_PIVOT + EYE, ground(x[j], z[j]) + H_PIVOT + EYE
        out[n] = (e0 + (e1 - e0) * t - ground(x[k] + (x[j] - x[k]) * t, z[k] + (z[j] - z[k]) * t)).min()
    return out


def signed_slope(j):
    x = np.where(j.toward == 1, j.deg, -j.deg)
    xc = x - x.mean()
    b = (xc * (j.G - j.G.mean())).sum() / (xc ** 2).sum()
    res = j.G - j.G.mean() - b * xc
    per = pd.DataFrame({"e": j.episode, "xr": xc * res}).groupby("e").xr.sum()
    se = np.sqrt((per ** 2).sum()) / (xc ** 2).sum()
    return b, se


def effect(j, col):
    per = j.groupby(["episode", "toward"])[col].mean().unstack()
    diff = (per[1] - per[0]).dropna()
    return j[j.toward == 1][col].mean() - j[j.toward == 0][col].mean(), diff.std() / np.sqrt(len(diff))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("save")
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--visible")
    args = ap.parse_args()
    sigma = float(dict(torch.jit.load(f"{args.save}/return_scaler.pt").named_buffers())["var"]) ** 0.5

    for prefix in args.prefixes:
        r = pd.read_csv(prefix + "_rewards.csv", sep=";").sort_values(["episode", "tank", "step"]).reset_index(drop=True)
        key = r.episode.values * 1000 + r.tank.values
        end = (r.done > 0).values | (r.truncated > 0).values | np.r_[key[1:] != key[:-1], True]
        x = r.reward.fillna(0).values / sigma
        r["G"] = backward_sum(x, args.gamma, end)
        r["G1"] = backward_sum(x, 1.0, end)
        r["hit"] = (r.reward > 0).astype(float)
        r["hits100"] = r.groupby(["episode", "tank"]).hit.transform(lambda h: h[::-1].rolling(100, 1).sum()[::-1])
        d = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "yaw", "shells", "position_x",
                                                         "position_z"]).sort_values(["episode", "step", "tank"])
        d = d.reset_index(drop=True)
        j = pd.read_csv(prefix + "_jumps.csv", sep=";").merge(r[["episode", "step", "tank", "G", "G1", "hits100"]],
                                                              on=["episode", "step", "tank"], how="left")
        j = j.merge(d[["episode", "step", "tank", "yaw", "shells"]].rename(columns={"yaw": "yaw0"}),
                    on=["episode", "step", "tank"], how="left")
        j["after"] = j.step + np.ceil(j.deg / 18.0).astype(int) + 1
        j = j.merge(d[["episode", "step", "tank", "yaw"]].rename(columns={"step": "after", "yaw": "yaw1"}),
                    on=["episode", "after", "tank"], how="left")
        j["dyaw"] = j.yaw1.abs() - j.yaw0.abs()
        print(f"##### {prefix.split('/')[-1]}: jumps {len(j)} (toward {int(j.toward.sum())}), episodes "
              f"{j.episode.nunique()}, median deg {j.deg.median():.0f}, armed at start {(j.shells > 0).mean():.2f}")
        for t in (1, 0):
            m = j[(j.toward == t) & j.dyaw.notna()]
            print(f"known: {'toward' if t else 'away'} d|yaw| at the jump end {m.dyaw.mean():+.1f} deg "
                  f"({m.dyaw.mean() / (m.dyaw.std() / np.sqrt(len(m))):+.1f} se, n {len(m)})")
        subsets = [("all", j), ("armed", j[j.shells > 0])]
        if args.visible:
            pos = {k: i for i, k in enumerate(zip(d.episode, d.step, d.tank))}
            rows = np.array([pos.get(k, -1) for k in zip(j.episode, j.step, j.tank)])
            j["clear"] = False
            j.loc[rows >= 0, "clear"] = sight(d, rows[rows >= 0], Ground(args.visible)) > 0
            subsets.append(("visible", j[j.clear]))
            v = j[j.clear]
            if v.deg.nunique() > 3:
                b, se = signed_slope(v)
                land = (v.toward == 1) & ((v.deg - v.yaw.abs()).abs() < 22.5)
                print(f"visible: slope of G on the signed jump {b * 100:+.4f} per 100 deg ({b / se:+.1f} se, n {len(v)}); "
                      f"jumps landing the enemy in the field {int(land.sum())}: G {v.G[land].mean():+.3f} vs others "
                      f"{v.G[~land].mean():+.3f}")
        for name, sub in subsets:
            cells = []
            for col in ("G", "G1", "hits100"):
                e, se = effect(sub, col)
                cells.append(f"{col} {e:+.3f} ({e / se:+.1f} se)")
            print(f"{name:<6} toward - away | " + " | ".join(cells))


if __name__ == "__main__":
    main()
