"""Is the line of fire to the target cut by the terrain? Hit/shell of shots with a clear vs blocked ballistic path.

Usage: fire_line_clearance.py <heightmap png> <probe prefix> [<probe prefix> ...]
Needs <prefix>.csv (positions) and <prefix>_shots.csv. Shots whose best-aligned target is the nearest enemy.
Path: low ballistic arc from the gun pivot (ground + 4.5 m) to the target chassis (ground + 2.5 m), sampled every 2 m
against the height map only (tanks and wrecks do not occlude); clearance = min over the path of (arc - ground), m.
Also the straight eye-to-eye sight line (pivot + 1.5 m on both tanks), as the aim potential tests it.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from weighted_potential_replay import Ground, low_elevation, SPEED, G
H_PIVOT, H_CHASSIS, EYE = 4.5, 2.5, 1.5
ground = Ground(sys.argv[1])
BANDS = ((0, 60), (60, 100), (100, 150), (150, 250))
for pre in sys.argv[2:]:
    d = pd.read_csv(pre+".csv", sep=";", usecols=["episode","step","tank","position_x","position_z"])
    s = pd.read_csv(pre+"_shots.csv", sep=";")
    s = s[(s.fire_best_distance-s.fire_distance).abs() < 1].copy()
    s["hit"] = s.group_hits/s.group_size
    by = {k: g for k, g in d.groupby(["episode","step"])}
    clear, sight, flight = [], [], []
    for r in s.itertuples():
        g = by.get((r.episode, r.fire_step))
        me = g[g.tank == r.tank] if g is not None else []
        if len(me) == 0: clear.append(np.nan); sight.append(np.nan); continue
        p = me[["position_x","position_z"]].values[0]; o = g[g.tank != r.tank][["position_x","position_z"]].values
        dist = np.hypot(o[:, 0]-p[0], o[:, 1]-p[1]); t = o[dist.argmin()]; h = dist.min()
        y0, y1 = float(ground(p[0], p[1]))+H_PIVOT, float(ground(t[0], t[1]))+H_CHASSIS
        el = float(low_elevation(np.array([h]), np.array([y1-y0]))[0])
        x = np.arange(4.0, max(h-5.0, 4.1), 2.0)
        gx, gz = p[0]+(t[0]-p[0])*x/h, p[1]+(t[1]-p[1])*x/h
        gy = ground(gx, gz)
        arc = y0+x*np.tan(el)-G*x*x/(2*SPEED**2*np.cos(el)**2)
        clear.append(np.nan if np.isnan(el) else float((arc-gy).min()))
        line = (y0+EYE)+(y1-H_CHASSIS+H_PIVOT+EYE-(y0+EYE))*x/h
        sight.append(float((line-gy).min()))
    s["clear"], s["sight"] = clear, sight
    s = s.dropna(subset=["clear"])
    print(f"\n== {pre.rsplit('/', 1)[-1]}: shots on the nearest {len(s)}")
    print("band | n | hit | fire path blocked (clearance < 0) | hit if clearance > 1 m (n) | hit if clearance < 0 (n) | sight line clear | hit by clearance bin < -2 / -2..0 / 0..1 / 1..3 / > 3 m")
    for lo, hi in BANDS:
        m = s[(s.fire_distance >= lo) & (s.fire_distance < hi)]
        if len(m) < 20: continue
        a, b = m[m.clear > 1], m[m.clear < 0]
        bins = [m[(m.clear >= x0) & (m.clear < x1)] for x0, x1 in ((-99, -2), (-2, 0), (0, 1), (1, 3), (3, 99))]
        print(f"{lo}-{hi} | {len(m)} | {m.hit.mean():.3f} | {(m.clear < 0).mean():.3f} | {a.hit.mean():.3f} ({len(a)}) | {b.hit.mean():.3f} ({len(b)}) | {(m.sight > 0).mean():.3f} | " + " / ".join(f"{c.hit.mean():.2f} ({len(c)})" for c in bins))
