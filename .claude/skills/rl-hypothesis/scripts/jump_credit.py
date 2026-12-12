"""Does a held yaw jump toward the off-field nearest enemy pay more than the same jump away from it?

Usage: jump_credit.py <save folder> <probe prefix> [<probe prefix> ...] [--gamma 0.998]
Needs <prefix>.csv, <prefix>_rewards.csv, <prefix>_jumps.csv of a probe run with --jump_every (one tank in four
turns at full rate by --jump_deg toward / away, 50 / 50, from its nearest enemy 30-150 deg off; the policy drives the
rest) and <save>/return_scaler.pt.
Known answer: |yaw| of the nearest at the end of the jump (+ceil(deg / 18) + 1 decisions) falls for toward jumps
and rises for away jumps, each beyond 5 se.
Per jump: G = sum_l gamma^l r_{t+l} / sigma_R from the jump start to the end of the tank's life, at gamma and at 1;
hits (positive reward steps) within 100 decisions. Effect = mean(toward) - mean(away), se over episodes.
Rule (written before the launch): G_gamma toward - away > 2 se => a single bearing decision of that size is credited
by the event return under the current policy; within 2 se => not credited (the policy undoes it or the plateau holds).
"""

import argparse

import numpy as np
import pandas as pd
import torch

from turn_credit_decomposition import backward_sum


def effect(j, col):
    per = j.groupby(["episode", "toward"])[col].mean().unstack()
    diff = (per[1] - per[0]).dropna()
    return j[j.toward == 1][col].mean() - j[j.toward == 0][col].mean(), diff.std() / np.sqrt(len(diff))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("save")
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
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
        d = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "yaw", "shells"])
        j = pd.read_csv(prefix + "_jumps.csv", sep=";").merge(r[["episode", "step", "tank", "G", "G1", "hits100"]],
                                                              on=["episode", "step", "tank"], how="left")
        j = j.merge(d.rename(columns={"yaw": "yaw0"}), on=["episode", "step", "tank"], how="left")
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
        for name, sub in (("all", j), ("armed", j[j.shells > 0])):
            cells = []
            for col in ("G", "G1", "hits100"):
                e, se = effect(sub, col)
                cells.append(f"{col} {e:+.3f} ({e / se:+.1f} se)")
            print(f"{name:<6} toward - away | " + " | ".join(cells))


if __name__ == "__main__":
    main()
