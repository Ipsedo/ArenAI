"""Removal test T1 of A half / half + an aim potential on the real trajectory (developer, 2026-12-16), on 570 (no launch).

Usage: flank_turn_potential_replay.py [--probes outputs/train_570_ppo_liquid/probes] [--only save_9 ...]
Reward replayed: the run's reward with A (`hit_pay_redistribution_replay.py`, 3D form) moving half the hit pay,
plus c (gamma Phi' (1 - end) - Phi), Phi = -(1 / pi) sum_j w_j eps_j over the other living tanks j of the step:
  eps_j = 3D angle between the gun axis and the launch direction of the ballistic arc from the pivot to j's chassis
          continued at its velocity over the flight (lead), low arc if it clears the height map, else high arc, else pi
          (no arc reaches j); decor shapes not modelled
  w_j   = nearest: 1 on the nearest; p = 1 / p = 2: d_j^-p / sum_i d_i^-p
c* = slope of the run's discounted return (gamma, critic-free) on Phi; read at c* and at the limit (the potential alone);
the nearest form also at SWEEP, added to A half / half and to the run's reward alone.
Credit, cells and rule of `hit_pay_redistribution_replay.py`.
"""

import argparse

import numpy as np

from dense_candidates_replay import EXPORTS, KNOWN, SIGHT_SAMPLES, cells, credits, frame, known_answer, load, velocities
from hit_pay_redistribution_replay import LAY, TURN, fmt, one, redistributed
from judge_validation import corrected_lay, same_step_pairs
from muzzle_shot_removal import CHASSIS_HEIGHT, PIVOT_HEIGHT, gun_axis
from replacement_reward_replay import backward_sum
from weighted_potential_replay import G, SPEED, Ground

FORMS = ("nearest", "p=1", "p=2")
SAVES = ("save_9", "save_19", "save_36")
# weights of the nearest-enemy potential read between c* and the limit, with and without A
SWEEP = (3.0, 10.0, 30.0)


def arc_clear(pivot, el, az, horiz, ground):
    flight = horiz / (SPEED * np.cos(el))
    v = SPEED * np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], 1)
    clear = np.isfinite(el)
    for f in SIGHT_SAMPLES:
        t = np.nan_to_num(f * flight)
        q = pivot + v * t[:, None]
        clear &= q[:, 1] - 0.5 * G * t ** 2 >= ground(q[:, 0], q[:, 2])
    return clear, v / SPEED


def potentials(d, ground):
    """Phi per row for each weighting form."""
    n = len(d)
    axis = gun_axis(d)
    x, z, vx, vz = (d[c].values for c in ("position_x", "position_z", "vx", "vz"))
    gy = ground(x, z)
    num = {f: np.zeros(n) for f in FORMS}
    den = {f: np.zeros(n) for f in FORMS}
    near_d, near_e = np.full(n, np.inf), np.full(n, np.pi)
    for a, b in same_step_pairs(d):
        dx0, dz0 = x[b] - x[a], z[b] - z[a]
        dist = np.maximum(np.hypot(dx0, dz0), 1.0)
        t0 = dist / SPEED
        lx, lz = x[b] + vx[b] * t0, z[b] + vz[b] * t0
        dx, dz = lx - x[a], lz - z[a]
        horiz = np.maximum(np.hypot(dx, dz), 1.0)
        dy = ground(lx, lz) + CHASSIS_HEIGHT - gy[a] - PIVOT_HEIGHT
        disc = SPEED ** 4 - G * (G * horiz ** 2 + 2 * dy * SPEED ** 2)
        root = np.sqrt(np.maximum(disc, 0))
        reach = disc >= 0
        low = np.where(reach, np.arctan((SPEED ** 2 - root) / (G * horiz)), np.nan)
        high = np.where(reach, np.arctan((SPEED ** 2 + root) / (G * horiz)), np.nan)
        az = np.arctan2(dx, dz)
        pivot = np.stack([x[a], gy[a] + PIVOT_HEIGHT, z[a]], 1)
        c_low, u_low = arc_clear(pivot, low, az, horiz, ground)
        c_high, u_high = arc_clear(pivot, high, az, horiz, ground)
        u = np.where(c_low[:, None], u_low, u_high)
        eps = np.where(c_low | c_high, np.arccos(np.clip((u * axis[a]).sum(1), -1, 1)), np.pi)
        for f, p in (("p=1", 1), ("p=2", 2)):
            w = dist ** -p
            np.add.at(num[f], a, w * eps)
            np.add.at(den[f], a, w)
        # every pair of a step lies in one chunk: the nearest is final after the minimum
        np.minimum.at(near_d, a, dist)
        is_near = dist == near_d[a]
        near_e[a[is_near]] = eps[is_near]
    phi = {"nearest": -near_e / np.pi}
    for f in ("p=1", "p=2"):
        phi[f] = -np.where(den[f] > 0, num[f] / np.maximum(den[f], 1e-12), np.pi) / np.pi
    return phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    decay = args.gamma * args.lam
    if not known_answer(f"{args.probes}/{KNOWN}", decay):
        return
    ground = Ground(args.heightmap)
    res = {}
    for name, prefix in EXPORTS:
        if name not in SAVES or args.only and name not in args.only:
            continue
        path = f"{args.probes}/{prefix}"
        d = load(path)
        velocities(d)
        _, end, lives, parities = frame(d)
        r_half, _ = redistributed(d, path, 30, share=0.5)
        phi = potentials(d, ground)
        run = d.reward.values.astype(float)
        g_ret = backward_sum(run, args.gamma, end)
        cs = {k: v for k, v in cells(d, end).items() if k.startswith(("turn 0", "turn held 0", "turn 6", "turn held 6",
                                                                       "fire al <100", "fire 20 off"))}
        lay, _ = corrected_lay(d, end)

        def read(rew):
            c = credits(backward_sum(rew, decay, end), cs, lives, parities)
            c.update(credits(backward_sum(rew, 0.0, end), lay, lives, parities))
            return c

        rewards = {"run": run, "A 1/2": r_half}
        for f in FORMS:
            p = phi[f]
            shaping = args.gamma * np.where(end, 0.0, np.r_[p[1:], 0.0]) - p
            c_star = np.polyfit(p, g_ret, 1)[0]
            print(f"  {name} {f}: Phi mean {p.mean():+.3f} sd {p.std():.3f}, c* {c_star:+.3f},"
                  f" share of c* F in the A 1/2 + c* F reward variance {np.var(c_star * shaping) / np.var(r_half + c_star * shaping):.3f}")
            rewards[f"{f} c*"] = r_half + c_star * shaping
            rewards[f"{f} inf"] = shaping
            if f == "nearest":
                for c in SWEEP:
                    rewards[f"A+near {c:g}"] = r_half + c * shaping
                    rewards[f"run+near {c:g}"] = run + c * shaping
        out = {k: read(v) for k, v in rewards.items()}
        res[name] = out
        print(f"##### {name}")
        print(f"  {'cell':<20}" + "".join(f"{k:>16}" for k in rewards))
        for k in list(cs) + list(lay):
            if k.startswith("lay* 100"):
                continue
            print(f"  {k:<20}" + "".join(f"{fmt(out[r][k]):>16}" for r in rewards))
    if set(SAVES) - set(res):
        return
    turn = lambda c, k: one(c[k]) or one(c[k.replace("turn", "turn held")])
    print("##### T1 verdict (S3 turn | S2 lay one step at saves 9 and 19 | trigger kept)")
    for r in res["save_36"]:
        a = {s: res[s][r] for s in SAVES}
        v = (all(turn(a["save_36"], k) and (turn(a["save_9"], k) or turn(a["save_19"], k)) for k in TURN),
             all(one(a[s][k]) for s in ("save_9", "save_19") for k in LAY),
             one(a["save_36"]["fire al <100"]) and (one(a["save_9"]["fire al <100"]) or one(a["save_19"]["fire al <100"])))
        print(f"  {r:<12} " + "  ".join("passes" if x else "fails " for x in v))


if __name__ == "__main__":
    main()
