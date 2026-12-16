"""Removal test of three whole dense rewards (idea-scout, 2026-12-16), replayed on probe exports (no launch).

Usage: dense_candidates_replay.py [--probes outputs/train_570_ppo_liquid/probes] [--only save_36 ...]
Needs <prefix>.csv, <prefix>_rewards.csv (with hit, kill, received, death) and <prefix>_centre.csv of EXPORTS.
Aim level of tank i on enemy j (every other tank alive at the same step):
  e  = angle of the gun axis (rebuilt from the chassis attitude and the turret angles) off the firing solution: low
       ballistic arc from the pivot to the chassis of j continued at its velocity over the shell's flight
  th = atan(R / range), R = HALF_SIZE;  l = ln(pi / max(e, th)) / ln(pi / th) in [0, 1]
  v  = line of sight from i's eye to j's chassis over the height map (decor shapes not modelled)
Rewards replayed per decision, a = 1 while the tank holds a shell, h / k / b / x the run's hit pay, kill, damage
received, death (the run's reward is 3 h + k + b + x):
  1 held   : c a max_j v l_ij               + 3 h + k
  4 seconds: c (gamma Phi' - Phi) + run,  Phi = a gamma^(T / 0.1 s), T = min_j max(0, range - D) / V
             + max(yaw error / w_yaw, elevation error / w_elev) + flight time; V, w_yaw, w_elev the p99 of the
             export's tank speed and turret and gun rates; no line of sight, as stated by the candidate
  5 who    : c sum_j v (a l_ij - a_j l_ji)  + 3 h + 3 b + x
`inf` = the dense term alone (the limit). Credit = slope of the gesture's noise on the critic-free lambda-return,
in se robust inside a tank life, episodes all / even / odd; armed decisions, step >= 10.
  turn  : gun noise toward the nearest enemy 30-150 deg off, by its range; `held` = summed over 10 decisions
  lay   : the same within 5 deg
  fire  : fire - p_fire, ready decisions: within 2 deg of the nearest by range, nearest 20 deg or more off, and
          (sampled frames of the centre file, nothing in the field) a decor shape covering the centre >= 0.10,
          an empty centre < 0.02
Rule (stated before reading, plan `2026-12-16_dense-reward` T1), at the limit: a cell passes at a save when all
episodes are beyond 2 se in its direction and both parities have its sign (turn and lay: the instant or the held
reading). A candidate is retained iff every cell passes at save_36 and at save_9 or save_19:
  turn 0-60, 60-100 > +2; lay 0-60, 60-100 > +2; lay 100-150, 150-250 > +2; fire aligned 100-150, 150-250 > +2;
  fire aligned < 100 > +2; fire 20 off < -2; fire shape < -2 and fire empty < -2.
save_56 and side 1000 are read and reported, outside the rule.
Known answers first (stop if not met): the run's reward on `save_36_side500_ep16_allframes` gives +2.8 se for the
aligned shot under 100 m and +0.5 se for the shot 20 deg or more off (`replacement_reward_replay.py`, recorded);
rebuilt gun elevation equals the exported one (p95 under 0.1 deg); rebuilt bearing and range of the nearest equal
the exported yaw and distance (median gaps under 1 deg and 1 m).
Exposes `start_rewards(d, s, ground, event, gamma)` for `start_retest.py`: each candidate at each w, `4 seconds` on the event reward.
"""

import argparse

import numpy as np
import pandas as pd

from muzzle_shot_removal import DECISION, KEY, PIVOT_HEIGHT, CHASSIS_HEIGHT, gun_axis, shaped
from replacement_reward_replay import backward_sum, cluster_t
from weighted_potential_replay import EYE_ABOVE_PIVOT, G, SPEED, Ground, low_elevation

EXPORTS = (
    ("save_9", "save_9_side500_shapes24"),
    ("save_19", "save_19_side500_shapes24"),
    ("save_36", "save_36_side500_shapes12"),
    ("save_56", "save_56_side500_shapes24"),
    ("save_36 side 1000", "save_36_side1000_shapes4"),
)
KNOWN = "save_36_side500_ep16_allframes"
HALF_SIZE = 2.4
# m: range under which a shot hits 0.5 or more on 570 save_36
EFFECTIVE_RANGE = 60.0
WEIGHTS = (0.003, 0.03, 0.3, np.inf)
HOLD = 10
SIGHT_SAMPLES = np.linspace(0.05, 0.95, 16)
RULE = {"turn 0-60": +1, "turn 60-100": +1, "lay 0-60": +1, "lay 60-100": +1, "lay 100-150": +1,
        "lay 150-250": +1, "fire al 100-150": +1, "fire al 150-250": +1, "fire al <100": +1, "fire 20 off": -1,
        "fire shape": -1, "fire empty": -1}


def aim_level(e, rng):
    th = np.arctan(HALF_SIZE / np.maximum(rng, 1e-3))
    return np.log(np.pi / np.maximum(e, th)) / np.log(np.pi / th)


def load(prefix, components=True):
    d = pd.read_csv(prefix + ".csv", sep=";")
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    d = d.merge(r, on=KEY + ["step"], how="left")
    try:
        c = pd.read_csv(prefix + "_centre.csv", sep=";", usecols=KEY + ["step", "cls", "cover"])
        d = d.merge(c, on=KEY + ["step"], how="left")
    except FileNotFoundError:
        d["cls"], d["cover"] = np.nan, np.nan
    cols = ["reward", "done", "truncated"] + (["hit", "kill", "received", "death"] if components else [])
    d[cols] = d[cols].fillna(0)
    return d.sort_values(KEY + ["step"]).reset_index(drop=True)


def velocities(d):
    g = d.groupby(KEY)
    forward = g.step.shift(-1) == d.step + 1
    backward = g.step.shift(1) == d.step - 1
    for axis, col in (("vx", "position_x"), ("vz", "position_z")):
        d[axis] = np.where(forward, (g[col].shift(-1) - d[col]) / DECISION,
                           np.where(backward, (d[col] - g[col].shift(1)) / DECISION, 0.0))


def rates(d):
    """p99 of the tank speed (m/s) and of the turret and gun rates (rad/s) over consecutive decisions."""
    g = d.groupby(KEY)
    ok = (g.step.shift(1) == d.step - 1).values
    yaw = np.abs((d.turret_yaw - g.turret_yaw.shift(1) + 180) % 360 - 180).values[ok]
    elev = np.abs(d.canon_relative_elevation - g.canon_relative_elevation.shift(1)).values[ok]
    return (np.percentile(np.hypot(d.vx, d.vz), 99), np.radians(np.percentile(yaw, 99)) / DECISION,
            np.radians(np.percentile(elev, 99)) / DECISION)


def pair_terms(d, ground, speed, w_yaw, w_elev):
    """Per row: max seen level, held level (sum), level held on it, min time to a hit; and the known-answer gaps."""
    n = len(d)
    axis = gun_axis(d)
    gy = ground(d.position_x.values, d.position_z.values)
    x, z, vx, vz = (d[c].values for c in ("position_x", "position_z", "vx", "vz"))
    armed = (d.shells > 0).values.astype(float)
    best, holds, held, t_min = np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, np.inf)
    near_range, near_bearing = np.full(n, np.inf), np.full(n, np.nan)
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
        lvl = aim_level(e, rng)
        eye = gy[a] + PIVOT_HEIGHT + EYE_ABOVE_PIVOT
        top = ground(x[b], z[b]) + CHASSIS_HEIGHT
        seen = np.hypot(dx0, dz0) > 6.0
        for f in SIGHT_SAMPLES:
            seen &= eye + f * (top - eye) >= ground(x[a] + f * dx0, z[a] + f * dz0) - 0.5
        sl = seen * lvl
        np.maximum.at(best, a, sl)
        np.add.at(holds, a, sl)
        np.add.at(held, b, sl * armed[a])
        yaw_err = np.abs((az - gun_az[a] + np.pi) % (2 * np.pi) - np.pi)
        t = (np.maximum(0, rng - EFFECTIVE_RANGE) / speed + np.maximum(yaw_err / w_yaw, np.abs(el - gun_el[a]) / w_elev)
             + rng / SPEED)
        np.minimum.at(t_min, a, t)
        # every pair of a step lies in one chunk: the nearest is final after the minimum
        r0 = np.hypot(dx0, dz0)
        np.minimum.at(near_range, a, r0)
        is_near = r0 == near_range[a]
        near_bearing[a[is_near]] = np.degrees((np.arctan2(dx0, dz0) - gun_az[a] + np.pi) % (2 * np.pi) - np.pi)[is_near]
    gap_el = np.degrees(gun_el) - d.canon_elevation.values
    fin = np.isfinite(near_range)
    checks = (np.percentile(np.abs(gap_el), 95),
              np.nanmedian(np.minimum(np.abs((near_bearing - d.yaw.values + 180) % 360 - 180),
                                      np.abs((near_bearing + d.yaw.values + 180) % 360 - 180))[fin]),
              np.median(np.abs(near_range - d.distance.values)[fin]))
    return best, holds, held, t_min, checks


def cells(d, end):
    """{cell: (noise, mask)}."""
    z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x
    future = d.groupby(KEY).yaw.shift(-5)
    turn = ((future - d.yaw + 180) % 360) - 180
    small = (~end) & future.notna() & (turn.abs() < 90)
    z = (z * -np.sign(np.corrcoef(d.act_canon_x[small], turn[small])[0, 1]) * np.sign(d.yaw)).clip(-4, 4)
    life = pd.Series(np.concatenate([[0], np.cumsum(end[:-1].astype(int))]))
    held = z.groupby(life).transform(lambda v: v[::-1].rolling(HOLD, min_periods=HOLD).sum()[::-1]).values
    z, u = z.values, (d.fire - d.p_fire).values
    ok = ((d.shells > 0) & (d.step >= 10)).values & ~end
    ready = ok & (d.can_fire > 0.5).values
    dist, ay = d.distance.values, d.yaw.abs().values
    out = {}
    for lo, hi in ((0, 60), (60, 100), (100, 150)):
        m = ok & (dist >= lo) & (dist < hi) & (ay >= 30) & (ay < 150)
        out[f"turn {lo}-{hi}"], out[f"turn held {lo}-{hi}"] = (z, m), (held, m)
    for lo, hi in ((0, 60), (60, 100), (100, 150), (150, 250)):
        m = ok & (dist >= lo) & (dist < hi) & (ay < 5)
        out[f"lay {lo}-{hi}"], out[f"lay held {lo}-{hi}"] = (z, m), (held, m)
    out["fire al <100"] = (u, ready & (ay < 2) & (dist < 100))
    for lo, hi in ((100, 150), (150, 250)):
        out[f"fire al {lo}-{hi}"] = (u, ready & (ay < 2) & (dist >= lo) & (dist < hi))
    out["fire 20 off"] = (u, ready & (ay >= 20))
    nothing = (d.cls == "nothing").values
    out["fire shape"] = (u, ready & nothing & (d.cover >= 0.10).values)
    out["fire empty"] = (u, ready & nothing & (d.cover < 0.02).values)
    return out


def credits(ret, cs, lives, parities):
    return {name: tuple(cluster_t(noise[m & p], ret[m & p], lives[m & p]) for p in parities)
            for name, (noise, m) in cs.items()}


def passes(c, name, sign):
    """The cell passes at the save: all episodes beyond 2 se in its direction, both parities of its sign."""
    def one(v):
        return np.isfinite(v[0]) and sign * v[0] > 2 and sign * v[1] > 0 and sign * v[2] > 0
    if name.startswith(("turn", "lay")):
        held = name.split(" ", 1)
        return one(c[name]) or one(c[f"{held[0]} held {held[1]}"])
    return one(c[name])


def frame(d):
    nxt = d.groupby(KEY).step.shift(-1)
    cut = ((d.done > 0) | (d.truncated > 0)).values
    end = cut | (nxt.isna() | (nxt != d.step + 1)).values
    lives = (d.episode.astype(str) + "_" + d.tank.astype(str)).values
    parities = (np.ones(len(d), bool), (d.episode % 2 == 0).values, (d.episode % 2 == 1).values)
    return cut, end, lives, parities


def known_answer(prefix, decay):
    """The recorded cells count every armed decision; this script's fire cells keep the ready ones."""
    d = load(prefix, components=False)
    _, end, lives, parities = frame(d)
    ret = backward_sum(d.reward.values.astype(float), decay, end)
    u = (d.fire - d.p_fire).values
    armed = ((d.shells > 0) & (d.step >= 10)).values & ~end
    ay, dist = d.yaw.abs().values, d.distance.values
    c = credits(ret, {"al": (u, armed & (ay < 2) & (dist < 100)), "off": (u, armed & (ay >= 20))}, lives, parities)
    ready = credits(ret, cells(d, end), lives, parities)
    ok = abs(c["al"][0] - 2.8) < 0.3 and abs(c["off"][0] - 0.5) < 0.3
    print(f"  known answer, run's reward on {prefix.split('/')[-1]}, recorded cells: aligned < 100 m {c['al'][0]:+.1f} se"
          f" (2.8), 20 deg off {c['off'][0]:+.1f} se (0.5) -> {'met' if ok else 'NOT MET'};"
          f" ready decisions only: {ready['fire al <100'][0]:+.1f} / {ready['fire 20 off'][0]:+.1f}")
    return ok


def candidate_terms(d, ground, gamma, end, run):
    """{candidate: (dense term, event part)} per row, `run` the reward `4 seconds` adds to; and (V, w_yaw, w_elev,
    known-answer gaps)."""
    speed, w_yaw, w_elev = rates(d)
    best, holds, held, t_min, checks = pair_terms(d, ground, speed, w_yaw, w_elev)
    armed = (d.shells > 0).values.astype(float)
    phi = armed * np.where(np.isfinite(t_min), gamma ** (t_min / DECISION), 0.0)
    phi_next = np.where(end, 0.0, np.r_[phi[1:], 0.0])
    h, k, b, x = (d[c].values for c in ("hit", "kill", "received", "death"))
    candidates = {
        "1 held": (armed * best, 3 * h + k),
        "4 seconds": (gamma * phi_next - phi, run),
        "5 who": (armed * holds - held, 3 * h + 3 * b + x),
    }
    return candidates, (speed, w_yaw, w_elev, checks)


def start_rewards(d, s, ground, event, gamma):
    """{candidate w: event part + w dense term}, the dense term alone at w = inf."""
    _, end, _, _ = frame(d)
    candidates, _ = candidate_terms(d, ground, gamma, end, event)
    return {f"{cand} w {'inf' if np.isinf(w) else f'{w:g}'}": shaped(events.astype(float), dense, w)
            for cand, (dense, events) in candidates.items() for w in WEIGHTS}


def replay(name, prefix, ground, gamma, decay):
    d = load(prefix)
    velocities(d)
    cut, end, lives, parities = frame(d)
    candidates, (speed, w_yaw, w_elev, checks) = candidate_terms(d, ground, gamma, end, d.reward.values)
    print(f"##### {name}  {prefix.split('/')[-1]}  decisions {len(d)}  V {speed:.1f} m/s  turret {np.degrees(w_yaw):.0f}"
          f" deg/s  gun {np.degrees(w_elev):.0f} deg/s")
    ok = checks[0] < 0.1 and checks[1] < 1 and checks[2] < 1
    print(f"  known answers: gun elevation p95 gap {checks[0]:.3f} deg, nearest bearing median gap {checks[1]:.2f} deg,"
          f" nearest range median gap {checks[2]:.2f} m -> {'met' if ok else 'NOT MET'}")
    armed = (d.shells > 0).values.astype(float)
    cs = cells(d, end)
    print("  cells n: " + "  ".join(f"{k} {int(m.sum())}" for k, (_, m) in cs.items() if "held" not in k))
    run = backward_sum(d.reward.values.astype(float), decay, end)
    out = {"run": credits(run, cs, lives, parities)}
    for cand, (dense, events) in candidates.items():
        print(f"  {cand}: dense term mean {dense[armed > 0].mean():+.4f}, sd {dense[armed > 0].std():.4f} (armed)")
        dense_ret, event_ret = backward_sum(dense, decay, end), backward_sum(events.astype(float), decay, end)
        for w in WEIGHTS:
            out[(cand, w)] = credits(shaped(event_ret, dense_ret, w), cs, lives, parities)
    names = [k for k in cs if not k.startswith("turn 100") and "held 100-150" not in k]
    print(f"  {'cell':<20}" + f"{'run':>17}" + "".join(f"{c[:9] + (' inf' if np.isinf(w) else f' {w:g}'):>17}"
                                                        for c in candidates for w in WEIGHTS))
    for cell in names:
        print(f"  {cell:<20}" + f"{'/'.join(f'{v:+.1f}' for v in out['run'][cell]):>17}" + "".join(
            f"{'/'.join(f'{v:+.1f}' for v in out[(c, w)][cell]):>17}" for c in candidates for w in WEIGHTS))
    return out, list(candidates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    decay = args.gamma * args.lam
    if not known_answer(f"{args.probes}/{KNOWN}", decay):
        return
    ground = Ground(args.heightmap)
    results = {}
    for name, prefix in EXPORTS:
        if args.only and name not in args.only:
            continue
        results[name], candidates = replay(name, f"{args.probes}/{prefix}", ground, args.gamma, decay)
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
        print(f"  {cand:<10} {marks}\n  {'':<10} -> {'RETAINED' if not fails else 'fails on ' + ', '.join(fails)}")


if __name__ == "__main__":
    main()
