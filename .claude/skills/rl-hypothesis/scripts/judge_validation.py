"""Validation of the removal test T1: a fine-lay cell that an oracle passes, and a label check on the fire cells (no launch).

Usage: judge_validation.py [--probes outputs/train_570_ppo_liquid/probes] [--only save_36 ...]
Exports, credit and rule of `dense_candidates_replay.py` (side 500 saves 9 / 19 / 36 / 56; `_shots.csv` for landings).
1. Corrected fine lay. Within 5 deg of the nearest, armed, by range: the yaw response b (deg per unit of canon_x action)
   is the slope of y_{t+1} - y_t on the action; y_mean = y_{t+1} - b (a - tanh mu) is where the mean command leaves
   the error; the gesture is the canon_x noise oriented toward 0 from y_mean (sign -b y_mean). Positive control: the
   oracle income -|y_{t+1}| / 180 and the run's reward, one step and on the lambda-return.
2. Label check, rewards whose game verdict on the reserve is known (dry at 30 s in game match), rebuilt from the code of
   their launch commit; per pair (tank i, living enemy j of the same step) the target is j's chassis origin, the pivot
   i's gun pivot, the line of sight the terrain test of `dense_candidates_replay` (decor shapes not modelled):
   run 570 : 3 h + k + b + x (event reward)                                           reference
   561     : 570 + gamma Phi' (1 - end) - Phi, Phi = 0.3 (1 - prod_j (1 - p_j)), p_j the chance that the ballistic shell
             leaving the muzzle (pivot + 10 m along the gun) passes within 4 m sideways and 2.4 m vertically of j at its
             closest approach, normal of sd 10 deg x distance, path clear of the terrain (`bff34760`)
                                                                                      561 better than 557 (0.28 vs 0.57)
   574     : sum over landed shells of R(m) + k + b + x, R(m) = bell(m, 2) - 0.1 (1 - bell(m, 15)), m the shell's
             passing distance (`group_miss`)                                          0.04 at save_20, best
   575     : h + k + b + x + sum over landed shells of R(m) + 0.01 R(v) while alive, v = min over enemies in sight of
             range x angle between the gun and the launch direction to j, no lead, infinite when none (`abdbde2a`)
                                                                                      0.65 at save_11, worst
   Read on fire 20 deg off, fire at a decor shape, fire at an empty centre, fire aligned < 100 m. Confounds: 574 / 575
   trained under a cubic command and 561 under the refill era (its empty-reserve penalty and respawn not replayable on
   570's exports, the only ones with positions and rewards); one seed each.
Exposes `start_rewards(d, s, ground, event, gamma)` for `start_retest.py`: 561 on the event reward, 574 and 575 whole.
"""

import argparse
import math

import numpy as np
import pandas as pd

from dense_candidates_replay import EXPORTS, SIGHT_SAMPLES, cells, credits, frame, load, velocities
from muzzle_shot_removal import CHASSIS_HEIGHT, KEY, PIVOT_HEIGHT, gun_axis
from replacement_reward_replay import backward_sum
from weighted_potential_replay import EYE_ABOVE_PIVOT, G, SPEED, Ground, low_elevation

LAY_BANDS = ((0, 60), (60, 100), (100, 150))
MUZZLE_OFFSET = 10.0
# rad, 561's aim dispersion
DISPERSION = np.radians(10.0)
TANK_HALF_WIDTH, TANK_HALF_HEIGHT = 4.0, 2.4
FIRE = ("fire 20 off", "fire shape", "fire empty", "fire al <100")


def bell(m, w):
    return np.exp(-m ** 2 / (2 * w ** 2))


def corrected_lay(d, end):
    """{band: (oriented noise, mask)} and the fitted yaw response b per band."""
    y = d.yaw.values
    y1 = d.groupby(KEY).yaw.shift(-1).values
    a = d.act_canon_x.values
    mean = np.tanh(d.mu_canon_x.values)
    z = ((np.arctanh(np.clip(a, -0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x).clip(-4, 4).values
    ok = ((d.shells > 0) & (d.step >= 10)).values & ~end & ~np.isnan(y1) & (np.abs(y) < 5)
    out, gains = {}, {}
    for lo, hi in LAY_BANDS:
        m = ok & (d.distance.values >= lo) & (d.distance.values < hi)
        b = np.polyfit(a[m], (y1 - y)[m], 1)[0]
        y_mean = y1 - b * (a - mean)
        out[f"lay* {lo}-{hi}"] = (z * -np.sign(b * y_mean), m)
        gains[f"{lo}-{hi}"] = b
    return out, gains


def landed_reward(d, shots):
    s = shots[shots.group_miss.notna()].copy()
    s["pay"] = bell(s.group_miss, 2.0) - 0.1 * (1 - bell(s.group_miss, 15.0))
    per = s.rename(columns={"land_step": "step"}).groupby(KEY + ["step"]).pay.sum().reset_index()
    return d[KEY + ["step"]].merge(per, on=KEY + ["step"], how="left").pay.fillna(0).values


def pass_reward(m):
    return bell(m, 2.0) - 0.1 * (1 - bell(m, 15.0))


def same_step_pairs(d):
    key = d.episode.values * 100000 + d.step.values
    order = np.argsort(key, kind="stable")
    k = key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    ends = np.r_[starts[1:], len(k)]
    for chunk in np.array_split(np.arange(len(starts)), max(1, len(starts) // 2000)):
        a_idx, b_idx = [], []
        for s, e in zip(starts[chunk], ends[chunk]):
            rows = order[s:e]
            aa, bb = np.meshgrid(rows, rows, indexing="ij")
            m = aa != bb
            a_idx.append(aa[m])
            b_idx.append(bb[m])
        yield np.concatenate(a_idx), np.concatenate(b_idx)


_erfc = np.frompyfunc(math.erfc, 1, 1)


def ndtr(v):
    return 0.5 * _erfc(-v / math.sqrt(2)).astype(float)


def interval(miss, half, scale):
    return ndtr((half - miss) / scale) - ndtr((-half - miss) / scale)


def virtual_shell_and_potential(d, ground):
    """Per row: 575's virtual-shell miss v (m, inf when no enemy in sight) and 561's potential Phi."""
    n = len(d)
    axis = gun_axis(d)
    x, z = d.position_x.values, d.position_z.values
    gy = ground(x, z)
    pivot = np.stack([x, gy + PIVOT_HEIGHT, z], 1)
    target = np.stack([x, gy + CHASSIS_HEIGHT, z], 1)
    v_miss, log_miss = np.full(n, np.inf), np.zeros(n)
    grav = np.array([0.0, -G, 0.0])
    for a, b in same_step_pairs(d):
        off = target[b] - pivot[a]
        horiz = np.hypot(off[:, 0], off[:, 2])
        eye = gy[a] + PIVOT_HEIGHT + EYE_ABOVE_PIVOT
        top = gy[b] + PIVOT_HEIGHT + EYE_ABOVE_PIVOT
        dx0, dz0 = x[b] - x[a], z[b] - z[a]
        seen = np.hypot(dx0, dz0) > 6.0
        for f in SIGHT_SAMPLES:
            seen &= eye + f * (top - eye) >= ground(x[a] + f * dx0, z[a] + f * dz0) - 0.5
        # 575: range x angle to the launch direction, no lead
        el = low_elevation(horiz, off[:, 1])
        az = np.arctan2(off[:, 0], off[:, 2])
        sol = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], 1)
        ang = np.arctan2(np.linalg.norm(np.cross(axis[a], sol), axis=1), (axis[a] * sol).sum(1))
        miss = np.where(np.isnan(el), np.inf, np.linalg.norm(off, axis=1) * ang)
        np.minimum.at(v_miss, a[seen], miss[seen])
        # 561: ballistic shell from the muzzle, closest approach by Newton
        muzzle = pivot[a] + MUZZLE_OFFSET * axis[a]
        vel = SPEED * axis[a]
        rel = target[b] - muzzle
        t = np.maximum(0.0, (rel * vel).sum(1) / SPEED ** 2)
        for _ in range(6):
            o = muzzle + vel * t[:, None] + 0.5 * grav * (t ** 2)[:, None] - target[b]
            sp = vel + grav * t[:, None]
            t = np.maximum(0.0, t - (o * sp).sum(1) / ((sp * sp).sum(1) + (o * grav).sum(1)))
        o = muzzle + vel * t[:, None] + 0.5 * grav * (t ** 2)[:, None] - target[b]
        fwd = vel + grav * t[:, None]
        fwd /= np.linalg.norm(fwd, axis=1)[:, None]
        lat = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
        ln = np.linalg.norm(lat, axis=1)
        lat = np.where(ln[:, None] > 1e-6, lat / np.maximum(ln, 1e-12)[:, None], np.array([1.0, 0.0, 0.0]))
        vert = np.cross(fwd, lat)
        scale = DISPERSION * np.linalg.norm(rel, axis=1)
        p = interval((o * lat).sum(1), TANK_HALF_WIDTH, scale) * interval((o * vert).sum(1), TANK_HALF_HEIGHT, scale)
        p = np.where(t > 0, p, 0.0)
        clear = np.ones(len(a), bool)
        for f in SIGHT_SAMPLES:
            q = muzzle + vel * (f * t)[:, None] + 0.5 * grav * ((f * t) ** 2)[:, None]
            clear &= q[:, 1] >= ground(q[:, 0], q[:, 2])
        p = np.where((p > 1e-6) & clear, p, 0.0)
        np.add.at(log_miss, a, np.log1p(-np.minimum(p, 1 - 1e-9)))
    return v_miss, 0.3 * (1 - np.exp(log_miss))


def rebuilt_rewards(d, shots, ground, base, gamma, end):
    """{run 570: base, 561, 574, 575} per row, `base` the event reward 561 adds to; and 575's miss v, 561's Phi."""
    v_miss, phi = virtual_shell_and_potential(d, ground)
    phi_next = np.where(end, 0.0, np.r_[phi[1:], 0.0])
    h, k, b, x = (d[c].values.astype(float) for c in ("hit", "kill", "received", "death"))
    landed = landed_reward(d, shots)
    alive = (d.done.values == 0).astype(float)
    return {"run 570": base, "561": base + gamma * phi_next - phi, "574": landed + k + b + x,
            "575": h + k + b + x + landed + 0.01 * alive * pass_reward(v_miss)}, v_miss, phi


def start_rewards(d, s, ground, event, gamma):
    """561, 574, 575; `run 570` (the event reward itself) left out."""
    _, end, _, _ = frame(d)
    out, _, _ = rebuilt_rewards(d, s, ground, np.asarray(event, float), gamma, end)
    return {k: v for k, v in out.items() if k != "run 570"}


def fmt(c):
    return "/".join(f"{v:+.1f}" for v in c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    decay = args.gamma * args.lam
    ground = Ground(args.heightmap)
    for name, prefix in EXPORTS:
        if args.only and name not in args.only or "1000" in name:
            continue
        path = f"{args.probes}/{prefix}"
        d = load(path)
        velocities(d)
        _, end, lives, parities = frame(d)
        lay, gains = corrected_lay(d, end)
        print(f"##### {name}  yaw response b (deg per unit action): "
              + "  ".join(f"{k} {v:+.2f}" for k, v in gains.items()))
        err = d.yaw.abs().values / 180.0
        oracle = -np.where(end, err, np.r_[err[1:], 0.0])
        run = d.reward.values.astype(float)
        print(f"  {'cell':<16}{'oracle 1 step':>18}{'oracle lambda':>18}{'run lambda':>18}")
        for cell, (z, m) in lay.items():
            c = [credits(backward_sum(r, dec, end), {cell: (z, m)}, lives, parities)[cell]
                 for r, dec in ((oracle, 0.0), (oracle, decay), (run, decay))]
            print(f"  {cell:<16}" + "".join(f"{fmt(x):>18}" for x in c) + f"   n {int(m.sum())}")
        rewards, v_miss, phi = rebuilt_rewards(d, pd.read_csv(path + "_shots.csv", sep=";"), ground, run, args.gamma, end)
        print(f"  575 virtual miss: in sight {np.isfinite(v_miss).mean():.2f}, median {np.median(v_miss[np.isfinite(v_miss)]):.1f} m;"
              f"  561 Phi: mean {phi.mean():.4f}, > 0.01 on {(phi > 0.01).mean():.2f}")
        cs = {f: cells(d, end)[f] for f in FIRE}
        res = {r: credits(backward_sum(v, decay, end), cs, lives, parities) for r, v in rewards.items()}
        print(f"  {'cell':<16}" + "".join(f"{r:>18}" for r in rewards))
        for f in FIRE:
            print(f"  {f:<16}" + "".join(f"{fmt(res[r][f]):>18}" for r in rewards) + f"   n {int(cs[f][1].sum())}")


if __name__ == "__main__":
    main()
