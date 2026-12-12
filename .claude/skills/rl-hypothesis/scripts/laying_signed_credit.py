"""Near the target, does one decision's yaw noise reduce the error, does that last, and is it credited?

Usage: laying_signed_credit.py <save folder> <probe prefix> [<probe prefix> ...] [--gamma 0.998] [--lam 0.95]
Needs <prefix>.csv and <prefix>_rewards.csv of a sampled probe; <save>/return_scaler.pt. Rows, z, advantage and
returns from turn_credit_decomposition.load (z = yaw noise in sigma units, signed toward the nearest enemy).
Signed gesture: s_k = -sign(yaw_t) * wrap(yaw_{t+k} - yaw_t) (deg, same life; > 0 = moved toward the target, no
|yaw| fold at 0). Cells: nearest in view |yaw| 0-5 / 5-15 deg, armed (shells > 0), by distance band.
Per cell, slope of X on z (per sigma of noise, se) for s_1, s_5, s_10, s_30, trainer advantage, event GAE,
event return to life end at gamma and at 1.
Known answer: s_1 > 0 beyond 5 se at 5-30 deg < 100 m (the noise moves the gun toward the enemy, M25).
Rule (plan 2026-12-12 step 1a): s_1 > 0 with s_10 within 2 se of 0 and every credit term within 2 se of 0 at
0-5 deg => gesture undone and uncredited near the target: C1 trunk extends to P2.
"""

import argparse

import numpy as np
import torch
from turn_credit_decomposition import load, slope

LAGS = (1, 5, 10, 30)
BANDS = ((0, 60), (60, 100), (100, 150))
ARCS = ((0, 5), (5, 15))
TERMS = [f"s_{k}" for k in LAGS] + ["adv", "gae", "G0998", "G1"]


def signed_gesture(d):
    for k in LAGS:
        fut = d.groupby("life").yaw.shift(-k)
        d[f"s_{k}"] = -np.sign(d.yaw) * (((fut - d.yaw + 180) % 360) - 180)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("save")
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    sigma = float(dict(torch.jit.load(f"{args.save}/return_scaler.pt").named_buffers())["var"]) ** 0.5

    for prefix in args.prefixes:
        d = signed_gesture(load(prefix, sigma, args.gamma, args.lam, 1.0))
        armed = d.ok & (d.shells > 0)
        print(f"##### {prefix.split('/')[-1]}  rows {len(d)}  episodes {d.episode.nunique()}")

        m = (armed & (d.distance < 100) & d.yaw.abs().between(5, 30)).values
        b, se, _, n = slope(d.z.values[m], d.s_1.values[m])
        print(f"known: 5-30 deg < 100 m armed s_1 {b:+.3f} deg/sigma ({b / se:+.1f} se, n {n})")
        assert b > 5 * se, "the noise does not move the gun toward the enemy: sign or column wrong"

        print(f"{'arc':<6} {'band':<8} {'n':>6} | " + " | ".join(f"{t:>19}" for t in TERMS))
        for a0, a1 in ARCS:
            for lo, hi in BANDS:
                m = (armed & (d.yaw.abs() >= a0) & (d.yaw.abs() < a1) & (d.distance >= lo)
                     & (d.distance < hi)).values
                out = []
                for t in TERMS:
                    b, se, _, _ = slope(d.z.values[m], d[t].values[m])
                    out.append(f"{b:+8.4f} ({b / se:+5.1f} se)")
                print(f"{a0}-{a1:<4} {lo}-{hi:<5} {m.sum():>6} | " + " | ".join(out))


if __name__ == "__main__":
    main()
