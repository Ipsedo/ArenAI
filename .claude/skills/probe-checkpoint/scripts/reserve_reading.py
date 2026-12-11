"""Reserve reading of probe exports: shells fired by t, first empty reserve, emptied by t."""
import argparse
import math

import pandas as pd

STEP_SECONDS = 0.1
FIRED_BY = (1, 2, 3, 5, 10, 20, 30)
EMPTIED_BY = (3, 5, 10, 20, 30)
DECISION_COLUMNS = ["episode", "step", "tank", "shells", "best_angle", "best_distance",
                    "can_fire", "p_fire"]


def first_empty_steps(decisions):
    tanks = sorted(decisions.tank.unique())
    return decisions[decisions.shells <= 0].groupby("tank").step.min().reindex(tanks)


def episode_reading(decisions, shots):
    nb_tanks = decisions.tank.nunique()
    steps = lambda seconds: seconds / STEP_SECONDS
    empty = first_empty_steps(decisions)
    out = {}
    for t in FIRED_BY:
        out[f"shells fired per tank by {t} s"] = (shots.fire_step < steps(t)).sum() / nb_tanks
    out["shells fired per tank, whole episode"] = len(shots) / nb_tanks
    out["tank-episodes that empty"] = empty.notna().mean()
    out["first empty reserve, median s"] = empty.median() * STEP_SECONDS
    for t in EMPTIED_BY:
        out[f"emptied by {t} s"] = (empty < steps(t)).mean()
    for t in (10, 30):
        alive = decisions[decisions.step == steps(t)]
        out[f"dry among tanks alive at {t} s"] = (alive.shells <= 0).mean() if len(alive) else math.nan
    out["hit / shell"] = (shots.group_hits / shots.group_size).sum() / max(len(shots), 1)
    out["shots fired >= 20 deg off axis"] = (shots.fire_best_angle >= 20).mean()
    out["shots fired < 5 deg"] = (shots.fire_best_angle < 5).mean()
    armed = decisions[(decisions.can_fire > 0) & (decisions.shells > 0) & (decisions.step >= 10)]
    close = armed[(armed.best_angle < 5) & (armed.best_distance < 40)]
    out["armed p_fire, < 5 deg and < 40 m"] = close.p_fire.mean()
    out["armed p_fire, >= 20 deg off axis"] = armed[armed.best_angle >= 20].p_fire.mean()
    out["median life s"] = decisions.groupby("tank").step.max().median() * STEP_SECONDS
    out["episode length s"] = decisions.step.max() * STEP_SECONDS
    return out


def export_reading(prefix):
    decisions = pd.read_csv(prefix + ".csv", sep=";", usecols=DECISION_COLUMNS)
    shots = pd.read_csv(prefix + "_shots.csv", sep=";")
    episodes = sorted(decisions.episode.unique())
    rows = pd.DataFrame([
        episode_reading(decisions[decisions.episode == e], shots[shots.episode == e])
        for e in episodes
    ])
    pooled = pd.concat([
        first_empty_steps(decisions[decisions.episode == e]) for e in episodes
    ]).dropna() * STEP_SECONDS
    return rows, pooled


def delta_over_se(a, b):
    se = math.sqrt(a.std() ** 2 / len(a) + b.std() ** 2 / len(b))
    return (a.mean() - b.mean()) / se if se > 0 else math.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", nargs="+",
                        help="<run>/probes/save_K_side<S> without extension; first = the one read")
    args = parser.parse_args()

    readings = [export_reading(p) for p in args.prefix]
    for prefix, (rows, _) in zip(args.prefix, readings):
        print(f"{prefix} : {len(rows)} episodes")
    print("mean ± sd over episodes ; (x) = (first − this) / se of the difference")
    first = readings[0][0]
    for measure in first.columns:
        line = f"{measure:38s}"
        for i, (rows, _) in enumerate(readings):
            cell = f"{rows[measure].mean():8.3f} ± {rows[measure].std():.3f}"
            if i:
                cell += f" ({delta_over_se(first[measure], rows[measure]):+.1f})"
            line += f" | {cell}"
        print(line)
    line = f"{'first empty reserve, pooled p10/p50/p90 s':38s}"
    for _, pooled in readings:
        line += " | " + "/".join(f"{pooled.quantile(q):.1f}" for q in (0.1, 0.5, 0.9))
    print(line)


if __name__ == "__main__":
    main()
