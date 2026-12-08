"""Does the trigger track the hit probability?

Usage: trigger_vs_hit.py <probe prefix> [<probe prefix> ...]
Needs <prefix>.csv and <prefix>_shots.csv. A: p_fire vs hit/shell by (target distance x alignment) cell.
B: net shells per shot at 2 shells per hit. C: gun motion over the fire decision.
"""
import sys, numpy as np, pandas as pd
pres = sys.argv[1:]
D, S = [], []
for k, pre in enumerate(pres):
    d = pd.read_csv(pre+".csv", sep=";", usecols=["episode","step","tank","distance","yaw","pitch","best_angle","best_distance","can_fire","shells","p_fire","fire","act_canon_x","act_canon_y","mu_canon_x","mu_canon_y"])
    s = pd.read_csv(pre+"_shots.csv", sep=";"); d["episode"] += 1000*k; s["episode"] += 1000*k
    D.append(d); S.append(s)
d = pd.concat(D).sort_values(["episode","tank","step"]).reset_index(drop=True); s = pd.concat(S)
s["hit"] = s.group_hits/s.group_size
arm = (d.can_fire > 0) & (d.shells > 0) & (d.step >= 10) & (d.distance > 0)
DB = ((0, 60), (60, 100), (100, 150), (150, 250)); AB = ((0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 180))
print("A. cell = distance of best-aligned target x its angle: p_fire (armed decisions) | hit/shell (shots) | n shots")
cells = []
for lo, hi in DB:
    row = []
    for a, b in AB:
        m = arm & (d.best_distance >= lo) & (d.best_distance < hi) & (d.best_angle >= a) & (d.best_angle < b)
        c = s[(s.fire_best_distance >= lo) & (s.fire_best_distance < hi) & (s.fire_best_angle >= a) & (s.fire_best_angle < b)]
        row.append(f"{d.p_fire[m].mean():.2f} | {c.hit.mean():.2f} | {len(c)}")
        if len(c) >= 40: cells.append((lo, a, d.p_fire[m].mean(), c.hit.mean(), len(c), m.sum()))
    print(f"{lo}-{hi} m: " + "  ||  ".join(row))
c = pd.DataFrame(cells, columns=["d", "a", "p_fire", "hit", "n", "nd"])
print("Spearman(p_fire, hit) over cells:", round(c.p_fire.rank().corr(c.hit.rank()), 3), "n cells", len(c))
print(c.sort_values("hit").round(3).to_string(index=False))
print("\nB. shells: per shot, shells returned = 2 x hit; per distance band of the best-aligned target (all shots)")
for lo, hi in DB:
    m = s[(s.fire_best_distance >= lo) & (s.fire_best_distance < hi)]
    print(f"{lo}-{hi} | shots {len(m)} ({len(m)/len(s):.3f}) | hit/shell {m.hit.mean():.3f} | net shells per shot {2*m.hit.mean()-1:+.2f}")
print("\nC. gun motion over the fire decision (nearest = best target, |yaw| < 1 deg at fire): band | n | median |d yaw| | median |d pitch| deg | hit if both < 0.3 | hit otherwise")
n1 = d.groupby(["episode","tank"]).shift(-1)
d["dyaw"] = (((n1.yaw-d.yaw+180) % 360)-180).abs(); d["dpitch"] = (n1.pitch-d.pitch).abs(); d["ok1"] = (n1.step == d.step+1) & (n1.distance > 0) & ((n1.distance-d.distance).abs() < 5)
j = s.merge(d.rename(columns={"step": "fire_step"})[["episode","tank","fire_step","dyaw","dpitch","ok1","pitch","act_canon_x","act_canon_y","mu_canon_x","mu_canon_y"]], on=["episode","tank","fire_step"], how="left")
j = j[(j.fire_best_distance-j.fire_distance).abs() < 1]
for lo, hi in DB:
    m = j[(j.fire_distance >= lo) & (j.fire_distance < hi) & (j.fire_yaw.abs() < 1) & (j.ok1 == True)]
    if len(m) < 20: continue
    still = (m.dyaw < 0.3) & (m.dpitch < 0.3)
    print(f"{lo}-{hi} | {len(m)} | {m.dyaw.median():.2f} | {m.dpitch.median():.2f} | {m.hit[still].mean():.2f} (n {still.sum()}) | {m.hit[~still].mean():.2f} (n {(~still).sum()}) | median |act yaw| {m.act_canon_x.abs().median():.2f} |act el| {m.act_canon_y.abs().median():.2f}")
