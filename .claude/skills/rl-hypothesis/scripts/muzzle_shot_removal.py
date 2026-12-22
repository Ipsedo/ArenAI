"""Removal test of a muzzle-judged shot added to the run's reward, replayed on probe exports (no launch).

Usage: muzzle_shot_removal.py [--probes outputs/train_570_ppo_liquid/probes] [--heightmap resources/heightmap/heightmap6.png]
Needs <prefix>.csv, <prefix>_rewards.csv, <prefix>_shots.csv for the four exports of EXPORTS.
Reward replayed, per tank and decision: r' = r + w f (2q - 1)
  r : the run's reward            f : shells leaving the gun at this decision
  q : hit probability of a shell leaving now, fitted on the real shells of the other parity of episodes
      table    : hit / shell by angle of the gun line to its best enemy and by its distance (lagged exports)
      geometry : hit / shell by the passing distance of the virtual shell and by a blocked arc (true-pose export):
                 gun axis rebuilt from the chassis attitude and the turret angles (degrees), ballistic arc from the
                 pivot, every living enemy continued at its velocity, arc tested against the height map
Read for each w of WEIGHTS (inf = the muzzle term alone):
  pay    : mean pay of a shell, hit/shell * H + w * mean(2q - 1), H the mean reward of the landing decision per hit
  credit : slope of the trigger's noise (fire - p_fire) on the critic-free lambda-return of r', armed decisions,
           in se robust inside a tank life, episodes all / even / odd
Rule (stated before reading): w passes iff shots under q 0.3 are charged beyond -2 se at saves 2 / 19 / 36, shots
above q 0.5 stay paid beyond +2 se at save_36, and the mean shell of saves 0 and 2 is paid 0 or more. `strict` asks
the threshold of all episodes and of each parity, `pooled` of all episodes only.
Exposes `start_rewards(d, s, ground, event, gamma)` for `start_retest.py`: event + w f (2q - 1), q by table, each w of WEIGHTS.
"""

import argparse

import numpy as np
import pandas as pd

from probe_shots import read_shots
from replacement_reward_replay import backward_sum, cluster_t
from weighted_potential_replay import G, SPEED, Ground

EXPORTS = (
    ("save_0", "save_0_side500_feat", "table"),
    ("save_2", "save_2_side500", "table"),
    ("save_19", "save_19_side500", "table"),
    ("save_36", "save_36_side500_nolag_ep16_allframes", "geometry"),
)
WEIGHTS = (0.0, 0.05, 0.07, 0.25, 0.5, 1.0, np.inf)
Q_LEVELS = ((0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01))
LOW, HIGH = (0, 0.3), (0.5, 1.01)
ANGLE_BANDS = [0, 1, 2, 3, 5, 10, 20, 181]
DISTANCE_BANDS = [0, 60, 100, 150, 250, 1e9]
MISS_BANDS = [0, 1, 2, 3, 4, 6, 8, 12, 20, 40, 1e9]
PIVOT_HEIGHT, CHASSIS_HEIGHT, DECISION = 4.5, 2.5, 0.1
KEY = ["episode", "tank"]


def auc(score, hit):
    order = np.argsort(score)
    rank = np.empty(len(order))
    rank[order] = np.arange(1, len(order) + 1)
    n1 = hit.sum()
    return (rank[hit].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(hit) - n1))


def gun_axis(d):
    """World direction of the gun, from the chassis attitude and the turret angles (degrees)."""
    h, p, roll = (np.radians(d[c].values) for c in ("chassis_heading", "chassis_pitch", "chassis_roll"))
    forward = np.stack([np.sin(h) * np.cos(p), np.sin(p), np.cos(h) * np.cos(p)], 1)
    flat_right = np.stack([np.cos(h), np.zeros(len(d)), -np.sin(h)], 1)
    a = np.arcsin(np.clip(np.sin(roll) / np.maximum(np.cos(p), 1e-6), -1, 1))
    right = np.cos(a)[:, None] * flat_right + np.sin(a)[:, None] * np.cross(forward, flat_right)
    up = np.cross(forward, right)
    yaw, elevation = np.radians(d.turret_yaw.values), np.radians(d.canon_relative_elevation.values)
    return (np.sin(yaw) * np.cos(elevation))[:, None] * right + np.sin(elevation)[:, None] * up \
        + (np.cos(yaw) * np.cos(elevation))[:, None] * forward


def virtual_shell(d, ground):
    """Per decision (rows sorted by tank life): passing distance of a shell leaving now, m, and blocked arc.

    The target is the living enemy the arc passes closest to, each continued at its velocity.
    Returns (frame with `miss`, `blocked`, `miss_band`; gun axis; bearing of the nearest enemy off the gun, deg).
    """
    d = d.sort_values(KEY + ["step"]).reset_index(drop=True)
    g = d.groupby(KEY)
    forward = g.step.shift(-1) == d.step + 1
    backward = g.step.shift(1) == d.step - 1
    for axis, col in (("vx", "position_x"), ("vz", "position_z")):
        d[axis] = np.where(forward, (g[col].shift(-1) - d[col]) / DECISION,
                           np.where(backward, (d[col] - g[col].shift(1)) / DECISION, 0.0))
    axis = gun_axis(d)
    d["dx"], d["dy"], d["dz"] = axis[:, 0], axis[:, 1], axis[:, 2]
    d["gy"] = ground(d.position_x.values, d.position_z.values)
    d["row"] = np.arange(len(d))
    cols = ["episode", "step", "tank", "row", "position_x", "position_z", "vx", "vz"]
    pr = d[cols + ["dx", "dy", "dz", "gy"]].merge(d[cols], on=["episode", "step"], suffixes=("", "_t"))
    pr = pr[pr.tank != pr.tank_t]
    wx, wz = SPEED * pr.dx.values - pr.vx_t.values, SPEED * pr.dz.values - pr.vz_t.values
    ex, ez = pr.position_x.values - pr.position_x_t.values, pr.position_z.values - pr.position_z_t.values
    t = np.clip(-(ex * wx + ez * wz) / (wx * wx + wz * wz), 0, 8.0)
    side = np.hypot(ex + wx * t, ez + wz * t)
    shell_y = pr.gy.values + PIVOT_HEIGHT + SPEED * pr.dy.values * t - 0.5 * G * t * t
    target_y = ground(pr.position_x_t.values + pr.vx_t.values * t, pr.position_z_t.values + pr.vz_t.values * t)
    pr["t"], pr["ex"], pr["ez"] = t, ex, ez
    pr["miss"] = np.where(t > 0, np.hypot(side, shell_y - target_y - CHASSIS_HEIGHT), 1e6)
    pr["range"] = np.hypot(ex, ez)
    best = pr.loc[pr.groupby("row").miss.idxmin()]
    k = np.linspace(0.05, 0.95, 16)[None, :]
    tt = best.t.values[:, None] * k
    arc_y = best.gy.values[:, None] + PIVOT_HEIGHT + SPEED * best.dy.values[:, None] * tt - 0.5 * G * tt * tt
    arc_ground = ground(best.position_x.values[:, None] + SPEED * best.dx.values[:, None] * tt,
                        best.position_z.values[:, None] + SPEED * best.dz.values[:, None] * tt)
    d["miss"], d["blocked"] = 1e6, 0
    d.loc[best.row.values, "miss"] = best.miss.values
    d.loc[best.row.values, "blocked"] = ((arc_y - arc_ground).min(1) < 0).astype(int)
    d["miss_band"] = pd.cut(d.miss, MISS_BANDS, right=False, labels=False)
    near = pr.loc[pr.groupby("row").range.idxmin()]
    bearing = np.full(len(d), np.nan)
    bearing[near.row.values] = np.degrees(np.arctan2(-near.ex.values, -near.ez.values)
                                          - np.arctan2(near.dx.values, near.dz.values))
    return d, axis, (bearing + 180) % 360 - 180


def load(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";")
    r = pd.read_csv(prefix + "_rewards.csv", sep=";", usecols=["episode", "step", "tank", "reward", "done", "truncated"])
    s = read_shots(prefix + "_shots.csv")
    d = d.merge(r, on=["episode", "step", "tank"], how="left").sort_values(KEY + ["step"]).reset_index(drop=True)
    fired = s.groupby(KEY + ["fire_step"]).size().rename("fired").reset_index().rename(columns={"fire_step": "step"})
    hits = s.groupby(KEY + ["land_step"]).hit.sum().rename("hits").reset_index().rename(columns={"land_step": "step"})
    d = d.merge(fired, on=KEY + ["step"], how="left").merge(hits, on=KEY + ["step"], how="left")
    d[["fired", "hits", "reward", "done", "truncated"]] = d[["fired", "hits", "reward", "done", "truncated"]].fillna(0)
    return d, s


def held_out_q(d, s, cells):
    """q of each decision and of each shell: hit / shell of its cell among the shells of the other parity."""
    d["q"], s["q"] = 0.0, 0.0
    for parity in (0, 1):
        table = s[s.episode % 2 != parity].groupby(cells).hit.mean().rename("cell_q")
        for frame in (d, s):
            m = frame.episode % 2 == parity
            frame.loc[m, "q"] = frame[m].join(table, on=cells).cell_q.fillna(0).values


def table_q(d, s):
    d["angle_band"] = pd.cut(d.best_angle, ANGLE_BANDS, right=False, labels=False)
    d["distance_band"] = pd.cut(d.best_distance, DISTANCE_BANDS, right=False, labels=False)
    s["angle_band"] = pd.cut(s.fire_best_angle, ANGLE_BANDS, right=False, labels=False)
    s["distance_band"] = pd.cut(s.fire_best_distance, DISTANCE_BANDS, right=False, labels=False)
    held_out_q(d, s, ["angle_band", "distance_band"])
    return d, s


def geometry_q(d, s, ground):
    d, axis, bearing = virtual_shell(d, ground)
    gap = np.degrees(np.arcsin(np.clip(axis[:, 1], -1, 1))) - d.canon_elevation.values
    yaw = d.yaw.values
    same = np.nanmedian(np.abs((bearing - yaw + 180) % 360 - 180))
    opposite = np.nanmedian(np.abs((bearing + yaw + 180) % 360 - 180))
    print(f"  known answers: rebuilt gun elevation - exported, p95 |.| {np.percentile(np.abs(gap), 95):.3f} deg;"
          f" rebuilt bearing of the nearest - exported yaw, median |.| {min(same, opposite):.2f} deg")
    # the shell's `miss` becomes the passing distance of the virtual shell of its fire decision
    virtual = d[KEY + ["step", "miss", "blocked", "miss_band"]].rename(columns={"step": "fire_step"})
    s = s.drop(columns="miss").merge(virtual, on=KEY + ["fire_step"], how="left").dropna(subset=["miss_band"])
    held_out_q(d, s, ["miss_band", "blocked"])
    clear = s[s.blocked == 0]
    print(f"  q against the real shells: held-out AUC {auc(s.q.values, (s.hit >= 0.5).values):.3f};"
          f" clear arc passing under 2 m hits {clear[clear.miss < 2].hit.mean():.2f} (n {int((clear.miss < 2).sum())}),"
          f" blocked arc {s[s.blocked == 1].hit.mean():.2f} (n {int((s.blocked == 1).sum())})")
    print("  hit / shell by passing distance, m [clear | blocked]: " + "  ".join(
        f"{lo:g}-{hi if hi < 1e8 else 'inf'}: {clear[(clear.miss >= lo) & (clear.miss < hi)].hit.mean():.2f}"
        f" | {s[(s.blocked == 1) & (s.miss >= lo) & (s.miss < hi)].hit.mean():.2f}"
        for lo, hi in zip(MISS_BANDS[:-1], MISS_BANDS[1:])))
    return d, s


def muzzle_term(fired, q):
    """f (2q - 1): shells leaving the gun, each paid by its calibrated hit probability."""
    return fired * (2 * q - 1)


def shaped(base, term, w):
    """base + w term, the term alone at w = inf; on rewards or on their (linear) returns."""
    return term if np.isinf(w) else base + w * term


def start_rewards(d, s, ground, event, gamma):
    """{w: event + w f (2q - 1)}, q by table (start exports are lagged)."""
    q = table_q(d.copy(), s.copy())[0].q.values
    term = muzzle_term(d.fired.values.astype(float), q)
    return {f"w {label(w)}": shaped(event, term, w) for w in WEIGHTS}


def credit(d, gamma, lam):
    """{w: {q cell: (all, even, odd)}}, cells = Q_LEVELS + LOW + HIGH; credit of the trigger's noise in se."""
    nxt = d.groupby(KEY).step.shift(-1)
    end = ((d.done > 0) | (d.truncated > 0) | nxt.isna() | (nxt != d.step + 1)).values
    lives = (d.episode.astype(str) + "_" + d.tank.astype(str)).values
    noise = (d.fire - d.p_fire).values
    ok = ((d.shells > 0) & (d.step >= 10)).values & ~end
    run = backward_sum(d.reward.values.astype(float), gamma * lam, end)
    muzzle = backward_sum(muzzle_term(d.fired, d.q).values.astype(float), gamma * lam, end)
    parities = (np.ones(len(d), bool), (d.episode % 2 == 0).values, (d.episode % 2 == 1).values)
    out, counts = {}, {}
    for w in WEIGHTS:
        ret = shaped(run, muzzle, w)
        out[w] = {}
        for lo, hi in Q_LEVELS + (LOW, HIGH):
            m = ok & (d.q.values >= lo) & (d.q.values < hi)
            counts[(lo, hi)] = int(m.sum())
            out[w][(lo, hi)] = tuple(cluster_t(noise[m & p], ret[m & p], lives[m & p]) for p in parities)
    return out, counts


def label(w):
    return "inf" if np.isinf(w) else f"{w:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    ground = Ground(args.heightmap)
    pay, credits = {}, {}
    for name, prefix, kind in EXPORTS:
        d, s = load(f"{args.probes}/{prefix}")
        print(f"##### {name}  {prefix}  q: {kind}  episodes {d.episode.nunique()}  decisions {len(d)}  shells {len(s)}")
        d, s = geometry_q(d, s, ground) if kind == "geometry" else table_q(d, s)
        landing = d[d.hits > 0]
        hit_pay, hit_rate, muzzle = landing.reward.sum() / landing.hits.sum(), s.hit.mean(), (2 * s.q - 1).mean()
        print(f"  hit / shell {hit_rate:.3f}; H {hit_pay:.2f} (n {len(landing)}); mean q at the muzzle {s.q.mean():.3f};"
              f" mean 2q - 1 {muzzle:+.2f}; shells at q >= 0.5 {(s.q >= 0.5).mean():.2f}; w of a mean shell paid 0:"
              f" {hit_rate * hit_pay / -muzzle:.3f}")
        pay[name] = {w: shaped(hit_rate * hit_pay, muzzle, w) for w in WEIGHTS}
        credits[name], counts = credit(d, args.gamma, args.lam)
        print(f"  {'credit, se: all / even / odd':<30}" + "".join(f"{'w ' + label(w):>20}" for w in WEIGHTS))
        for cell in Q_LEVELS + (LOW, HIGH):
            print(f"  q {cell[0]:.1f}-{min(cell[1], 1):.1f}  n {counts[cell]:<17}" + "".join(
                f"{'/'.join(f'{x:+.1f}' for x in credits[name][w][cell]):>20}" for w in WEIGHTS))
        print(f"  {'mean pay of a shell':<30}" + "".join(f"{pay[name][w]:>+20.3f}" for w in WEIGHTS))

    print("##### verdict: charged under q 0.3 (saves 2 / 19 / 36) | paid above q 0.5 (save_36) | mean shell paid (saves 0 / 2)")
    for w in WEIGHTS:
        low = [credits[n][w][LOW] for n in ("save_2", "save_19", "save_36")]
        high = credits["save_36"][w][HIGH]
        paid = all(pay[n][w] >= 0 for n in ("save_0", "save_2"))
        line = []
        for rule, keep in (("strict", slice(0, 3)), ("pooled", slice(0, 1))):
            charged = all(x < -2 for c in low for x in c[keep])
            rewarded = all(x > 2 for x in high[keep])
            line.append(f"{rule}: {'yes' if charged else 'no':>3} | {'yes' if rewarded else 'no':>3} | {'yes' if paid else 'no':>3}"
                        f" -> {'PASSES' if charged and rewarded and paid else 'fails'}")
        print(f"  w {label(w):<5} " + "    ".join(line))


if __name__ == "__main__":
    main()
