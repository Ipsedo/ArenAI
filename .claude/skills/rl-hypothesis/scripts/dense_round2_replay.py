"""Removal test of five whole dense rewards (idea-scout round 2, 2026-12-16), replayed on probe exports (no launch).

Usage: dense_round2_replay.py [--probes outputs/train_570_ppo_liquid/probes] [--only save_36 ...] [--blur 0]
Same exports, cells, credit and rule as `dense_candidates_replay.py` (its docstring). Per pair (tank i, enemy j alive at
the same step): e the gun axis off the firing solution with the lead, r the range, c the line of sight (decor shapes not
modelled), m = r tan(e) the miss distance, h = HALF_SIZE; pi(r) the settled-gun hit chance of 570 save_36 (0.97 / 0.93 /
0.81 at 30 / 80 / 125 m, flat outside); s = shells left / 30 (the export's ratio); D the run's hit pay h (damage dealt).
  A firepower : s P + D,  P = 1 - prod_j (1 - c exp(-m^2 / (2 (h^2 + b^2 r^2))))
  B clock     : s sum_j c pi(r) exp(-tau / tau0) + D,  tau = max(yaw err / w_yaw, elev err / w_elev), tau0 0.5 s,
                w the p99 turret and gun rates of the export
  C halving   : s sum_j (pi_j / sum_k pi_k) c l_j + D,  l the aim level of `dense_candidates_replay.aim_level`
  D potential : D + gamma Phi' - Phi,  Phi = s P
  E ready     : can_fire P + D
`inf` = the dense term alone.
Exposes `start_rewards(d, s, ground, event, gamma)` for `start_retest.py`: each candidate at each w, blur 0, whole rewards.
"""

import argparse

import numpy as np

from dense_candidates_replay import (EXPORTS, HALF_SIZE, KNOWN, RULE, SIGHT_SAMPLES, WEIGHTS, aim_level, cells,
                                     credits, frame, known_answer, load, passes, rates, velocities)
from muzzle_shot_removal import CHASSIS_HEIGHT, PIVOT_HEIGHT, gun_axis, shaped
from replacement_reward_replay import backward_sum
from weighted_potential_replay import EYE_ABOVE_PIVOT, SPEED, Ground, low_elevation

TAU0 = 0.5


def ideal_hit(r):
    return np.interp(r, (30.0, 80.0, 125.0), (0.97, 0.93, 0.81))


def pair_sums(d, ground, w_yaw, w_elev, blur):
    """Per row: union hit chance P, clock sum, weighted level sum."""
    n = len(d)
    axis = gun_axis(d)
    gy = ground(d.position_x.values, d.position_z.values)
    x, z, vx, vz = (d[c].values for c in ("position_x", "position_z", "vx", "vz"))
    log_miss, clock, lvl_num, pi_sum = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    key = d.episode.values * 100000 + d.step.values
    order = np.argsort(key, kind="stable")
    k = key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    ends = np.r_[starts[1:], len(k)]
    gun_az = np.arctan2(axis[:, 0], axis[:, 2])
    gun_el = np.arcsin(np.clip(axis[:, 1], -1, 1))
    for chunk in np.array_split(np.arange(len(starts)), max(1, len(starts) // 2000)):
        a_idx, b_idx = [], []
        for s, e in zip(starts[chunk], ends[chunk]):
            rows = order[s:e]
            aa, bb = np.meshgrid(rows, rows, indexing="ij")
            m = aa != bb
            a_idx.append(aa[m])
            b_idx.append(bb[m])
        a, b = np.concatenate(a_idx), np.concatenate(b_idx)
        dx0, dz0 = x[b] - x[a], z[b] - z[a]
        flight = np.hypot(dx0, dz0) / SPEED
        lx, lz = x[b] + vx[b] * flight, z[b] + vz[b] * flight
        dx, dz = lx - x[a], lz - z[a]
        horiz = np.hypot(dx, dz)
        dy = ground(lx, lz) + CHASSIS_HEIGHT - gy[a] - PIVOT_HEIGHT
        el = low_elevation(horiz, dy)
        el = np.where(np.isnan(el), np.arctan2(dy, horiz), el)
        az = np.arctan2(dx, dz)
        sol = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], 1)
        e = np.arccos(np.clip((sol * axis[a]).sum(1), -1, 1))
        rng = np.hypot(horiz, dy)
        eye = gy[a] + PIVOT_HEIGHT + EYE_ABOVE_PIVOT
        top = ground(x[b], z[b]) + CHASSIS_HEIGHT
        seen = np.hypot(dx0, dz0) > 6.0
        for f in SIGHT_SAMPLES:
            seen &= eye + f * (top - eye) >= ground(x[a] + f * dx0, z[a] + f * dz0) - 0.5
        miss = rng * np.tan(np.minimum(e, 1.5))
        p = seen * np.exp(-miss ** 2 / (2 * (HALF_SIZE ** 2 + blur ** 2 * rng ** 2)))
        np.add.at(log_miss, a, np.log1p(-np.minimum(p, 1 - 1e-9)))
        pi = ideal_hit(rng)
        yaw_err = np.abs((az - gun_az[a] + np.pi) % (2 * np.pi) - np.pi)
        tau = np.maximum(yaw_err / w_yaw, np.abs(el - gun_el[a]) / w_elev)
        np.add.at(clock, a, seen * pi * np.exp(-tau / TAU0))
        np.add.at(lvl_num, a, seen * pi * aim_level(e, rng))
        np.add.at(pi_sum, a, pi)
    return 1 - np.exp(log_miss), clock, np.where(pi_sum > 0, lvl_num / np.maximum(pi_sum, 1e-9), 0.0)


def candidate_terms(d, ground, gamma, end, blur):
    """{candidate: dense term} per row, and the union hit chance P."""
    _, w_yaw, w_elev = rates(d)
    P, clock, level = pair_sums(d, ground, w_yaw, w_elev, blur)
    s = d.shells.values.astype(float)
    phi = s * P
    phi_next = np.where(end, 0.0, np.r_[phi[1:], 0.0])
    return {"A firepower": s * P, "B clock": s * clock, "C halving": s * level,
            "D potential": gamma * phi_next - phi, "E ready": (d.can_fire.values > 0.5) * P}, P


def start_rewards(d, s, ground, event, gamma, blur=0.0):
    """{candidate w: D + w dense term}, D the hit pay h, the dense term alone at w = inf."""
    _, end, _, _ = frame(d)
    candidates, _ = candidate_terms(d, ground, gamma, end, blur)
    hit = d.hit.values.astype(float)
    return {f"{cand} w {'inf' if np.isinf(w) else f'{w:g}'}": shaped(hit, dense, w)
            for cand, dense in candidates.items() for w in WEIGHTS}


def replay(name, prefix, ground, gamma, decay, blur):
    d = load(prefix)
    velocities(d)
    cut, end, lives, parities = frame(d)
    candidates, P = candidate_terms(d, ground, gamma, end, blur)
    s = d.shells.values.astype(float)
    hit = d.hit.values.astype(float)
    cs = cells(d, end)
    print(f"##### {name}  {prefix.split('/')[-1]}  decisions {len(d)}  P mean {P[s > 0].mean():.3f}"
          f" (p95 {np.percentile(P[s > 0], 95):.3f})")
    print("  cells n: " + "  ".join(f"{k} {int(m.sum())}" for k, (_, m) in cs.items() if "held" not in k))
    out = {}
    for cand, dense in candidates.items():
        dense_ret = backward_sum(dense, decay, end)
        event_ret = backward_sum(hit, decay, end)
        print(f"  {cand}: dense mean {dense[s > 0].mean():+.4f} sd {dense[s > 0].std():.4f} (armed)")
        for w in WEIGHTS:
            out[(cand, w)] = credits(shaped(event_ret, dense_ret, w), cs, lives, parities)
    names = [k for k in cs if not k.startswith("turn 100") and "held 100-150" not in k]
    print(f"  {'cell (limit)':<20}" + "".join(f"{c[:11]:>17}" for c in candidates))
    for cell in names:
        print(f"  {cell:<20}" + "".join(f"{'/'.join(f'{v:+.1f}' for v in out[(c, np.inf)][cell]):>17}"
                                        for c in candidates))
    return out, list(candidates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--blur", type=float, default=0.0, help="rad, angular blur b of the kernel of A, D, E")
    args = ap.parse_args()
    decay = args.gamma * args.lam
    if not known_answer(f"{args.probes}/{KNOWN}", decay):
        return
    ground = Ground(args.heightmap)
    results = {}
    for name, prefix in EXPORTS:
        if args.only and name not in args.only:
            continue
        results[name], candidates = replay(name, f"{args.probes}/{prefix}", ground, args.gamma, decay, args.blur)
    if not {"save_9", "save_19", "save_36"} <= set(results):
        return
    print("##### verdict at the limit: cells passed at save_36 | at save_9 | at save_19")
    for cand in candidates:
        c = {s: results[s][(cand, np.inf)] for s in ("save_36", "save_9", "save_19")}
        fails = [cell for cell, sign in RULE.items()
                 if not (passes(c["save_36"], cell, sign)
                         and (passes(c["save_9"], cell, sign) or passes(c["save_19"], cell, sign)))]
        marks = " ".join(f"{cell}:{''.join('y' if passes(c[s], cell, sign) else '.' for s in c)}"
                         for cell, sign in RULE.items())
        print(f"  {cand:<12} {marks}\n  {'':<12} -> {'RETAINED' if not fails else 'fails on ' + ', '.join(fails)}")


if __name__ == "__main__":
    main()
