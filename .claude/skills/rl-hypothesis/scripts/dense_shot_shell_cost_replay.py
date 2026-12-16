"""Removal test of a dense simulated-shot reward and a shell cost paid at landing, replayed on probe exports (no launch).

Usage: dense_shot_shell_cost_replay.py [--probes outputs/train_570_ppo_liquid/probes] [--only save_2 ...]
Needs the exports of muzzle_shot_removal.EXPORTS. Reward replayed, per tank and decision:
  r' = r + w a q + sum over the tank's shells landing at this decision of (A g(d) - c)
  r : the run's reward            a : 1 while the tank holds a shell
  q : exp(-m^2 / 2 sq^2), m the passing distance of the shell that would leave now (ballistic arc, every living
      enemy continued at its velocity, the enemy it passes closest to), 0 when the terrain blocks the arc
  g : exp(-d^2 / 2 sg^2), d the closest approach of the real shell to the nearest enemy (`group_miss`, m)
Poses of saves 0 / 2 / 19 are one frame late (lagged exports); save_36 is on true poses.
Read, in se robust inside a tank life, episodes all / even / odd, on the critic-free lambda-return of r':
  turn, lay : credit of the gun noise toward the nearest enemy, armed, under 100 m: turn (30-150 deg off), fine
              lay (< 5 deg); `held` = the noise summed over the next 10 decisions
  fire      : credit of the trigger's noise where the calibrated hit probability of muzzle_shot_removal is under
              0.3 and above 0.5
  pay       : mean pay of a shell, hit/shell * H + A mean g - c
`inf` rows are the limits: the dense term alone, the bell alone (A), the price alone (c).
Rules (stated before reading):
  dense : passes iff turn and fine lay (instant or held) are credited beyond +2 se at save_36 on all episodes and
          on each parity, and on all episodes at saves 2 and 19
  cost  : passes iff shots under 0.3 are charged beyond -2 se at saves 2 / 19 / 36, shots above 0.5 stay paid
          beyond +2 se at save_36 (all episodes and each parity), and the mean shell of saves 0 and 2 is paid >= 0
Exposes `start_rewards(d, s, ground, event, gamma)` for `start_retest.py`: every dense and cost row, r = the event reward.
"""

import argparse

import numpy as np
import pandas as pd

from muzzle_shot_removal import EXPORTS, HIGH, KEY, LOW, geometry_q, load, shaped, table_q, virtual_shell
from replacement_reward_replay import backward_sum, cluster_t
from weighted_potential_replay import Ground

DENSE_WIDTHS = (2.0, 4.0, 8.0)
DENSE_WEIGHTS = (0.0, 0.003, 0.01, 0.03, np.inf)
COST_WIDTHS = (4.0, 8.0)
COSTS = ((0.0, 0.0), (0.1, 0.02), (0.1, 0.05), (0.1, 0.1), (0.3, 0.05), (0.3, 0.1), (0.3, 0.3), (np.inf, 0.0),
         (0.0, np.inf))
AIM = ("turn", "turn held", "lay", "lay held")
FIRE = ("fire q<0.3", "fire q>=0.5")
HOLD = 10


def dense_note(miss, blocked, armed, width):
    """Note of the shell that would leave now: a bell of its passing distance, 0 behind the terrain or when dry."""
    return armed * (1 - blocked) * np.exp(-miss ** 2 / (2 * width ** 2))


def cost_mix(base, bell, count, a, cost):
    """base + A bell - c count; the bell alone at A = inf, the price alone (-count) at c = inf."""
    if np.isinf(a):
        return bell
    if np.isinf(cost):
        return -count
    return base + a * bell - cost * count


def start_rewards(d, s, ground, event, gamma):
    """{dense row or cost row: reward per row of d}, on the event reward."""
    shell, _, _ = virtual_shell(d.assign(start_row=np.arange(len(d))), ground)
    shell = shell.sort_values("start_row")
    armed = (d.shells > 0).values.astype(float)
    out = {}
    for width in DENSE_WIDTHS:
        note = dense_note(shell.miss.values, shell.blocked.values, armed, width)
        out.update({f"dense {width:g} m w {label(w)}": shaped(event, note, w) for w in DENSE_WEIGHTS})
    land = landing(d[KEY + ["step"]], s, COST_WIDTHS)
    for width in COST_WIDTHS:
        out.update({f"cost {width:g} m A {label(a)} c {label(cost)}":
                    cost_mix(event, land[f"g{width:g}"].values, land.landed.values, a, cost) for a, cost in COSTS})
    return out


def landing(d, shots, widths):
    """Per decision: the tank's shells landing there (`landed`) and the sum of their bells (`g<width>`)."""
    s = shots[KEY + ["land_step"]].rename(columns={"land_step": "step"}).assign(landed=1.0)
    for width in widths:
        s[f"g{width:g}"] = np.exp(-shots.group_miss.values ** 2 / (2 * width ** 2))
    cols = ["landed"] + [f"g{width:g}" for width in widths]
    out = d.merge(s.fillna(0).groupby(KEY + ["step"])[cols].sum().reset_index(), on=KEY + ["step"], how="left")
    out[cols] = out[cols].fillna(0)
    return out


def gestures(d, end):
    """{cell: (noise, mask)} of the gun and trigger noises, armed decisions."""
    z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x
    future = d.groupby(KEY).yaw.shift(-5)
    turn = ((future - d.yaw + 180) % 360) - 180
    small = (~end) & future.notna() & (turn.abs() < 90)
    z = (z * -np.sign(np.corrcoef(d.act_canon_x[small], turn[small])[0, 1]) * np.sign(d.yaw)).clip(-4, 4)
    life = pd.Series(np.concatenate([[0], np.cumsum(end[:-1].astype(int))]))
    held = z.groupby(life).transform(lambda v: v[::-1].rolling(HOLD, min_periods=HOLD).sum()[::-1]).values
    z, u = z.values, (d.fire - d.p_fire).values
    ok = ((d.shells > 0) & (d.step >= 10)).values & ~end
    near, off, q = ok & (d.distance.values < 100), d.yaw.abs().values, d.q.values
    flank, laid = near & (off >= 30) & (off < 150), near & (off < 5)
    return {"turn": (z, flank), "turn held": (held, flank), "lay": (z, laid), "lay held": (held, laid),
            "fire q<0.3": (u, ok & (q >= LOW[0]) & (q < LOW[1])), "fire q>=0.5": (u, ok & (q >= HIGH[0]) & (q < HIGH[1]))}


def credits(ret, cells, names, lives, parities):
    out = {}
    for name in names:
        noise, mask = cells[name]
        out[name] = tuple(cluster_t(noise[mask & p], ret[mask & p], lives[mask & p]) for p in parities)
    return out


def label(x):
    return "inf" if np.isinf(x) else f"{x:g}"


def show(c):
    return "/".join(f"{x:+.1f}" for x in c)


def replay(name, prefix, kind, ground, decay):
    d, shots = load(prefix)
    if kind == "geometry":
        d, _ = geometry_q(d, shots.copy(), ground)
    else:
        d, _, _ = virtual_shell(d, ground)
        d, _ = table_q(d, shots.copy())
    d = landing(d, shots, COST_WIDTHS)
    nxt = d.groupby(KEY).step.shift(-1)
    end = ((d.done > 0) | (d.truncated > 0) | nxt.isna() | (nxt != d.step + 1)).values
    lives = (d.episode.astype(str) + "_" + d.tank.astype(str)).values
    parities = (np.ones(len(d), bool), (d.episode % 2 == 0).values, (d.episode % 2 == 1).values)
    cells = gestures(d, end)
    armed = (d.shells > 0).values.astype(float)
    run = backward_sum(d.reward.values.astype(float), decay, end)
    count = backward_sum(d.landed.values, decay, end)
    hit_rate = shots.hit.mean()
    hit_pay = d[d.hits > 0].reward.sum() / max(d.hits.sum(), 1e-9)
    print(f"##### {name}  {prefix.split('/')[-1]}  poses: {'true' if kind == 'geometry' else 'one frame late'}"
          f"  decisions {len(d)}  shells {len(shots)}  hit / shell {hit_rate:.3f}  H {hit_pay:.2f}")
    print("  cells n: " + "  ".join(f"{k} {int(m.sum())}" for k, (_, m) in cells.items()))
    out = {}

    print(f"  {'dense: width m, w':<22}" + "".join(f"{k:>18}" for k in AIM + FIRE) + f"{'mean armed q':>14}")
    for width in DENSE_WIDTHS:
        q = dense_note(d.miss.values, d.blocked.values, armed, width)
        term = backward_sum(q, decay, end)
        for w in DENSE_WEIGHTS:
            c = credits(shaped(run, term, w), cells, AIM + FIRE, lives, parities)
            out[("dense", width, w)] = c
            print(f"  {f'{width:g} m, w {label(w)}':<22}" + "".join(f"{show(c[k]):>18}" for k in AIM + FIRE)
                  + f"{q[armed > 0].mean():>14.3f}")

    names = ("turn", "lay") + FIRE
    print(f"  {'cost: width m, A, c':<22}" + "".join(f"{k:>18}" for k in names) + f"{'mean g':>9}{'pay':>9}")
    for width in COST_WIDTHS:
        bell = backward_sum(d[f"g{width:g}"].values, decay, end)
        mean_g = np.exp(-shots.group_miss.fillna(1e6) ** 2 / (2 * width ** 2)).mean()
        for a, cost in COSTS:
            ret, pay = cost_mix(run, bell, count, a, cost), cost_mix(hit_rate * hit_pay, mean_g, 1.0, a, cost)
            c = credits(ret, cells, names, lives, parities)
            out[("cost", width, a, cost)] = (c, pay)
            print(f"  {f'{width:g} m, A {label(a)}, c {label(cost)}':<22}" + "".join(f"{show(c[k]):>18}" for k in names)
                  + f"{mean_g:>9.3f}{pay:>+9.3f}")
    return out


def above(c, parities=3):
    return all(x > 2 for x in c[:parities])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--only", nargs="*", help="export names to replay; the verdict needs the four")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    ground = Ground(args.heightmap)
    results = {name: replay(name, f"{args.probes}/{prefix}", kind, ground, args.gamma * args.lam)
               for name, prefix, kind in EXPORTS if not args.only or name in args.only}
    if len(results) < len(EXPORTS):
        return

    print("##### verdict, dense: turn | fine lay at save_36 (all and each parity), at saves 2 and 19 (all)")
    for width in DENSE_WIDTHS:
        for w in DENSE_WEIGHTS:
            key = ("dense", width, w)
            marks = []
            for gesture in ("turn", "lay"):
                late = results["save_36"][key]
                early = all(above(results[n][key][gesture], 1) or above(results[n][key][gesture + " held"], 1)
                            for n in ("save_2", "save_19"))
                marks.append((above(late[gesture]) or above(late[gesture + " held"])) and early)
            print(f"  {width:g} m, w {label(w):<6} turn {'yes' if marks[0] else 'no':>3} | lay {'yes' if marks[1] else 'no':>3}"
                  f" -> {'PASSES' if all(marks) else 'fails'}")

    print("##### verdict, cost: charged under 0.3 (saves 2 / 19 / 36) | paid above 0.5 (save_36) | mean shell paid (saves 0 / 2)")
    for width in COST_WIDTHS:
        for a, cost in COSTS:
            key = ("cost", width, a, cost)
            charged = all(x < -2 for n in ("save_2", "save_19", "save_36") for x in results[n][key][0]["fire q<0.3"])
            rewarded = above(results["save_36"][key][0]["fire q>=0.5"])
            paid = all(results[n][key][1] >= 0 for n in ("save_0", "save_2"))
            print(f"  {width:g} m, A {label(a):<4} c {label(cost):<5} {'yes' if charged else 'no':>3} |"
                  f" {'yes' if rewarded else 'no':>3} | {'yes' if paid else 'no':>3}"
                  f" -> {'PASSES' if charged and rewarded and paid else 'fails'}")


if __name__ == "__main__":
    main()
