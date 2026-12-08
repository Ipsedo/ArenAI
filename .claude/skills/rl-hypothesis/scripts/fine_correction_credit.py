"""What does the learning signal credit for a fine gun correction once the nearest enemy is near the axis?

Usage: fine_correction_credit.py <probe prefix> <save folder>
Needs <prefix>.csv (decisions with `aim_p`, `value`), <prefix>_rewards.csv, <prefix>_shots.csv and
<save>/return_scaler.pt. Window: step >= 10, nearest living enemy within 5 deg in yaw and in pitch.
A. payoff of precision: hit/shell by |yaw| and by |pitch + drop| at the fire decision (shots on the nearest), by
   |yaw| one decision later (the gun moves during the fire decision), and with both errors under 1 deg.
B. worth of the position: event lambda-return E / sigma_R and critic value by |yaw| bucket, armed decisions.
C. mechanics: change of |error| one and two decisions later per unit of noise toward the target.
D. credit: corr(noise toward the target, credit) by |error| bucket, yaw and pitch; credit = shaping F (one step),
   events E (critic-free lambda-return), run's GAE G, and G + F (run 570's advantage before normalisation);
   on every decision of the window, then on the armed ones.
E. the gun command of the fire decision itself (the shell leaves one physics frame after it is applied): hit/shell
   of shots with both errors under 1 deg by |sampled command|, and credit of the noise that shrinks the command,
   over the fire decisions of the window.
Reference rows of D: the same correlation at 5-15 and 15-45 deg of yaw, where the turret did learn to turn.
"""

import sys

import numpy as np
import pandas as pd
import torch

GAMMA, LAM = 0.998, 0.95
SPEED, GRAVITY = 250.0, 9.8
BANDS = ((0, 60), (60, 100), (100, 150))
FINE = ((0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 5))
WINDOW = 5.0


def main():
    pre, save = sys.argv[1], sys.argv[2]
    var = float(dict(torch.jit.load(f"{save}/return_scaler.pt").named_buffers())["var"])
    cols = ["episode", "step", "tank", "distance", "yaw", "pitch", "can_fire", "shells", "mu_canon_x", "sigma_canon_x",
            "act_canon_x", "mu_canon_y", "sigma_canon_y", "act_canon_y", "aim_p", "value", "fire"]
    d = pd.read_csv(pre + ".csv", sep=";", usecols=cols).merge(
        pd.read_csv(pre + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    key = d.episode.values * 1000 + d.tank.values
    by = d.groupby(["episode", "tank"])
    nxt, nxt2 = by.shift(-1), by.shift(-2)
    end = ((d.done > 0) | (d.truncated > 0) | nxt.step.isna() | (nxt.step != d.step + 1)).values

    def lam_sum(x):
        out, run = np.zeros(len(x)), 0.0
        for i in range(len(x) - 1, -1, -1):
            if i == len(x) - 1 or key[i] != key[i + 1] or end[i]:
                run = 0.0
            run = x[i] + GAMMA * LAM * run
            out[i] = run
        return out

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if len(a) > 30 else float("nan")

    sigma_r = np.sqrt(var)
    reward = d.reward.fillna(0).values / sigma_r
    shaping = (np.where(end, 0.0, GAMMA * nxt.aim_p.fillna(0)) - d.aim_p).values / sigma_r
    events = lam_sum(reward)
    gae = lam_sum(reward + np.where(end, 0.0, GAMMA * nxt.value.fillna(0).values) - d.value.values)
    live = ((d.distance > 0) & (nxt.distance > 0) & ~end & (d.step >= 10)).values
    same = live & ((nxt.distance - d.distance).abs() < 5).values
    armed = live & ((d.shells > 0) & (d.can_fire > 0)).values
    dist = d.distance.values
    window = (d.yaw.abs() < WINDOW).values & (d.pitch.abs() < WINDOW).values
    print(f"##### {pre.rsplit('/', 1)[-1]}: decisions {len(d)}, in the window {int((live & window).sum())}, armed in the window {int((armed & window).sum())}, "
          f"sigma_R {sigma_r:.3f}, sd on armed: events E {events[armed].std():.4f}, GAE {gae[armed].std():.4f}, shaping F {shaping[armed].std():.5f}")

    # A
    s = pd.read_csv(pre + "_shots.csv", sep=";")
    s = s[(s.fire_best_distance - s.fire_distance).abs() < 1].copy()
    s["hit"] = s.group_hits / s.group_size
    s["elevation"] = s.fire_pitch + np.degrees(np.arctan(GRAVITY * s.fire_distance / (2 * SPEED**2)))
    after = pd.DataFrame({"episode": d.episode, "tank": d.tank, "fire_step": d.step, "yaw_after": np.where(same, nxt.yaw, np.nan)})
    s = s.merge(after, on=["episode", "tank", "fire_step"], how="left")
    print("\nA. hit/shell by error at the fire decision (shots on the nearest): band | error | " + " | ".join(f"{lo:g}-{hi:g} deg" for lo, hi in FINE) + " | 5-10 deg")
    for lo, hi in BANDS:
        b = s[(s.fire_distance >= lo) & (s.fire_distance < hi)]
        rows = (("|yaw|", b.fire_yaw.abs(), b.elevation.abs()), ("|pitch + drop|", b.elevation.abs(), b.fire_yaw.abs()),
                ("|yaw| one decision later", b.yaw_after.abs(), b.elevation.abs()))
        for name, e, other in rows:
            cells = [b.hit[(e >= x0) & (e < x1) & (other < WINDOW)] for x0, x1 in FINE + ((5, 10),)]
            print(f"{lo}-{hi} | {name} | " + " | ".join(f"{c.mean():.2f} (n {len(c)})" if len(c) >= 30 else f"- (n {len(c)})" for c in cells))
        both = b.hit[(b.fire_yaw.abs() < 1) & (b.elevation.abs() < 1)]
        still = b.hit[(b.fire_yaw.abs() < 1) & (b.elevation.abs() < 1) & (b.yaw_after.abs() < 1)]
        print(f"{lo}-{hi} | both under 1 deg at the fire decision: {both.mean():.2f} (n {len(both)}) | and |yaw| under 1 deg one decision later: {still.mean():.2f} (n {len(still)})")

    # B
    print("\nB. worth of the position, armed decisions in the window: band | quantity | " + " | ".join(f"|yaw| {lo:g}-{hi:g}" for lo, hi in FINE) + " | slope per deg / sd of GAE")
    for lo, hi in BANDS:
        m = armed & window & (dist >= lo) & (dist < hi)
        for name, q in (("events E", events), ("critic value", d.value.values)):
            cells = [q[m & (d.yaw.abs().values >= x0) & (d.yaw.abs().values < x1)] for x0, x1 in FINE]
            slope = np.polyfit(d.yaw.abs().values[m], q[m], 1)[0]
            print(f"{lo}-{hi} | {name} | " + " | ".join(f"{c.mean():+.3f} (n {len(c)})" for c in cells) + f" | {slope / gae[armed].std():+.4f}")

    # C, D
    for axis, error, act, mu, sigma in (("yaw", "yaw", "act_canon_x", "mu_canon_x", "sigma_canon_x"),
                                        ("pitch", "pitch", "act_canon_y", "mu_canon_y", "sigma_canon_y")):
        e, e1, e2 = d[error].values, nxt[error].values, nxt2[error].values
        z = ((np.arctanh(d[act].clip(-0.999999, 0.999999)) - d[mu]) / d[sigma]).values
        change = ((e1 - e + 180) % 360) - 180
        small = same & (np.abs(change) < 40)
        toward = z * (-np.sign(corr(d[act].values[small], change[small])) * np.sign(e))
        ok = same & (np.abs(z) < 4)
        two = ok & (nxt2.step == d.step + 2).values & ((nxt2.distance - d.distance).abs() < 10).values
        other = np.abs(d.pitch.values if axis == "yaw" else d.yaw.values) < WINDOW
        buckets = FINE + (((5, 15), (15, 45)) if axis == "yaw" else ())
        print(f"\nC-D. {axis}: population | band | |{axis}| deg | n | change of |{axis}| at t+1 / t+2 per unit of noise toward the target (deg) | "
              "corr(noise toward, F) | corr(., events E) | corr(., GAE) | corr(., GAE + F) | se")
        for population, mask in (("all", ok), ("armed", ok & armed)):
            for lo, hi in BANDS:
                for x0, x1 in buckets:
                    m = mask & other & (dist >= lo) & (dist < hi) & (np.abs(e) >= x0) & (np.abs(e) < x1)
                    m2 = m & two
                    if m.sum() < 1000:
                        print(f"{population} | {lo}-{hi} | {x0:g}-{x1:g} | {int(m.sum())} | too few")
                        continue
                    step1 = np.polyfit(toward[m], np.abs(e1[m]) - np.abs(e[m]), 1)[0]
                    step2 = np.polyfit(toward[m2], np.abs(e2[m2]) - np.abs(e[m2]), 1)[0]
                    print(f"{population} | {lo}-{hi} | {x0:g}-{x1:g} | {int(m.sum())} | {step1:+.2f} / {step2:+.2f} | " + " | ".join(
                        f"{corr(toward[m], a[m]):+.3f}" for a in (shaping, events, gae, gae + shaping)) + f" | {1 / np.sqrt(m.sum()):.3f}")

    # E
    cuts = ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01))
    shot = s.merge(d[["episode", "tank", "step", "act_canon_x", "act_canon_y"]].rename(columns={"step": "fire_step"}), on=["episode", "tank", "fire_step"])
    shot = shot[(shot.fire_yaw.abs() < 1) & (shot.elevation.abs() < 1)]
    print("\nE. shots on the nearest, both errors under 1 deg at the fire decision: band | n | hit | median |command| yaw / pitch | "
          "hit by |yaw command| " + " / ".join(f"{a:g}-{b:g}" for a, b in cuts[:3]) + " / > 0.6 | hit by |pitch command| same cuts | hit, both commands under 0.15")
    for lo, hi in BANDS:
        b = shot[(shot.fire_distance >= lo) & (shot.fire_distance < hi)]
        ax, ay = b.act_canon_x.abs(), b.act_canon_y.abs()
        cell = lambda c: f"{c.mean():.2f} (n {len(c)})" if len(c) >= 15 else f"- (n {len(c)})"
        print(f"{lo}-{hi} | {len(b)} | {b.hit.mean():.3f} | {ax.median():.2f} / {ay.median():.2f} | " + " / ".join(cell(b.hit[(ax >= x0) & (ax < x1)]) for x0, x1 in cuts)
              + " | " + " / ".join(cell(b.hit[(ay >= x0) & (ay < x1)]) for x0, x1 in cuts) + f" | {cell(b.hit[(ax < 0.15) & (ay < 0.15)])}")
    print("credit of the noise shrinking the command, fire decisions with the nearest within 3 deg in yaw and pitch: band | axis | n | corr(noise toward zero command, events E) | corr(., GAE) | se | corr(-|sampled command|, events E)")
    fired = live & (d.fire.values > 0) & ((d.shells > 0) & (d.can_fire > 0)).values & (d.yaw.abs() < 3).values & (d.pitch.abs() < 3).values
    for lo, hi in BANDS:
        m = fired & (dist >= lo) & (dist < hi)
        for axis, act, mu, sigma in (("yaw", "act_canon_x", "mu_canon_x", "sigma_canon_x"), ("pitch", "act_canon_y", "mu_canon_y", "sigma_canon_y")):
            z = ((np.arctanh(d[act].clip(-0.999999, 0.999999)) - d[mu]) / d[sigma]).values
            shrink = -np.sign(d[mu].values) * z
            k = m & (np.abs(z) < 4)
            print(f"{lo}-{hi} | {axis} | {int(k.sum())} | {corr(shrink[k], events[k]):+.3f} | {corr(shrink[k], gae[k]):+.3f} | {1 / np.sqrt(max(k.sum(), 1)):.3f} | {corr(-np.abs(d[act].values[k]), events[k]):+.3f}")


if __name__ == "__main__":
    main()
