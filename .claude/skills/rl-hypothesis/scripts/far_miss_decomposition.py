"""Why far shots miss: elevation bias / spread against the ballistic drop, target and shooter motion, zoom.

Usage: far_miss_decomposition.py <probe prefix> [<probe prefix> ...]
Needs <prefix>.csv (decisions with positions) and <prefix>_shots.csv. Shots whose best-aligned target is the nearest enemy.
e_el = fire_pitch + drop(d) in deg, drop = atan(g d / 2 v^2): > 0 gun too low, < 0 gun too high.
"""
import sys, numpy as np, pandas as pd
G, V, DT = 9.8, 250.0, 0.1
BANDS = ((0, 60), (60, 100), (100, 150), (150, 400))
frames = []
for k, pre in enumerate(sys.argv[1:]):
    d = pd.read_csv(pre+".csv", sep=";", usecols=["episode","step","tank","position_x","position_z","p_zoom","canon_elevation","chassis_pitch","chassis_roll","sigma_canon_y","mu_canon_y","act_canon_y"])
    s = pd.read_csv(pre+"_shots.csv", sep=";")
    d["episode"] += 1000*k; s["episode"] += 1000*k
    pos = d.set_index(["episode","step","tank"])[["position_x","position_z"]]
    def vel(ep, st, tk):
        try: a, b = pos.loc[(ep, st-1, tk)].values, pos.loc[(ep, st+1, tk)].values
        except KeyError: return np.array([np.nan, np.nan])
        return (b-a)/(2*DT)
    by_step = {key: g for key, g in d.groupby(["episode","step"])[["tank","position_x","position_z"]]}
    rows = []
    for r in s.itertuples():
        g = by_step.get((r.episode, r.fire_step))
        if g is None: rows.append((np.nan,)*4); continue
        me = g[g.tank == r.tank]
        if len(me) == 0: rows.append((np.nan,)*4); continue
        p = me[["position_x","position_z"]].values[0]
        o = g[g.tank != r.tank]
        dist = np.hypot(o.position_x.values-p[0], o.position_z.values-p[1])
        j = int(o.tank.values[dist.argmin()])
        los = (o[["position_x","position_z"]].values[dist.argmin()]-p)/max(dist.min(), 1e-6)
        vt, vs = vel(r.episode, r.fire_step, j), vel(r.episode, r.fire_step, r.tank)
        lat = lambda v: abs(v[0]*los[1]-v[1]*los[0])
        rows.append((lat(vt), np.hypot(*vt), np.hypot(*vs), lat(vt-vs)))
    s[["target_lateral","target_speed","shooter_speed","relative_lateral"]] = rows
    s = s.merge(d.rename(columns={"step": "fire_step"}), on=["episode","fire_step","tank"], how="left")
    frames.append(s)
s = pd.concat(frames)
s["hit"] = s.group_hits/s.group_size
s["drop_deg"] = np.degrees(np.arctan(G*s.fire_distance/(2*V*V)))
s["e_el"] = s.fire_pitch+s.drop_deg
near = s[(s.fire_best_distance-s.fire_distance).abs() < 1]
print(f"shots {len(s)}, target = nearest {len(near)}")
print("\n1. yaw-aligned (|yaw| < 1 deg) shots on the nearest: band | n | hit | drop deg | median e_el | IQR e_el | median sigma_canon_y | p_zoom")
for lo, hi in BANDS:
    m = near[(near.fire_distance >= lo) & (near.fire_distance < hi) & (near.fire_yaw.abs() < 1)]
    if len(m) < 20: print(f"{lo}-{hi} | {len(m)} | -"); continue
    q = m.e_el.quantile([.25, .5, .75]).values
    print(f"{lo}-{hi} | {len(m)} | {m.hit.mean():.3f} | {m.drop_deg.median():.2f} | {q[1]:+.2f} | {q[2]-q[0]:.2f} | {m.sigma_canon_y.median():.3f} | {m.p_zoom.mean():.2f}")
print("\n2. hit by elevation error e_el (yaw-aligned, nearest): band | e_el bin: hit (n)")
EB = (-9, -2, -1, -0.5, 0, 0.5, 1, 2, 9)
for lo, hi in BANDS:
    m = near[(near.fire_distance >= lo) & (near.fire_distance < hi) & (near.fire_yaw.abs() < 1)]
    if len(m) < 20: continue
    cells = []
    for a, b in zip(EB[:-1], EB[1:]):
        c = m[(m.e_el >= a) & (m.e_el < b)]
        cells.append(f"[{a},{b}): {c.hit.mean():.2f} ({len(c)})" if len(c) >= 10 else f"[{a},{b}): - ({len(c)})")
    print(f"{lo}-{hi} | " + " | ".join(cells))
print("\n3. hit by yaw error (|e_el| < 0.5 deg, nearest): band | |yaw| bin: hit (n)")
YB = (0, 0.5, 1, 2, 5, 180)
for lo, hi in BANDS:
    m = near[(near.fire_distance >= lo) & (near.fire_distance < hi) & (near.e_el.abs() < 0.5)]
    cells = []
    for a, b in zip(YB[:-1], YB[1:]):
        c = m[(m.fire_yaw.abs() >= a) & (m.fire_yaw.abs() < b)]
        cells.append(f"[{a},{b}): {c.hit.mean():.2f} ({len(c)})" if len(c) >= 10 else f"[{a},{b}): - ({len(c)})")
    print(f"{lo}-{hi} | " + " | ".join(cells))
print("\n4. well-aimed shots (|yaw| < 1, |e_el| < 0.5, nearest): band | n | hit | hit by relative lateral speed < 2 / 2-6 / > 6 m/s (n) | lateral travel during flight, median m")
for lo, hi in BANDS:
    m = near[(near.fire_distance >= lo) & (near.fire_distance < hi) & (near.fire_yaw.abs() < 1) & (near.e_el.abs() < 0.5)]
    if len(m) < 20: print(f"{lo}-{hi} | {len(m)} | -"); continue
    cells = []
    for a, b in ((0, 2), (2, 6), (6, 99)):
        c = m[(m.relative_lateral >= a) & (m.relative_lateral < b)]
        cells.append(f"{c.hit.mean():.2f} ({len(c)})" if len(c) >= 10 else f"- ({len(c)})")
    print(f"{lo}-{hi} | {len(m)} | {m.hit.mean():.3f} | " + " / ".join(cells) + f" | {(m.relative_lateral*m.fire_distance/V).median():.2f}")
print("\n5. share of shots on the nearest inside the aim window (|yaw| < 1 and |e_el| < 0.5): band | n shots | inside | yaw ok only | elevation ok only | target lateral speed median | shooter speed median")
for lo, hi in BANDS:
    m = near[(near.fire_distance >= lo) & (near.fire_distance < hi)]
    if len(m) < 20: continue
    y, e = m.fire_yaw.abs() < 1, m.e_el.abs() < 0.5
    print(f"{lo}-{hi} | {len(m)} | {(y&e).mean():.3f} | {(y&~e).mean():.3f} | {(~y&e).mean():.3f} | {m.target_lateral.median():.1f} | {m.shooter_speed.median():.1f}")
