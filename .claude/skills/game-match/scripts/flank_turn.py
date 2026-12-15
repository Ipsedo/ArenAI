"""Flank turn in game: what the turret does when the nearest target is off the gun.

Usage: flank_turn.py <name>=<match export prefix> ...   (reads <prefix>_tanks.csv, ~1 s per export)

Rows: living tanks, second >= 1. Cells: nearest target < 60 m / 60-150 m x off the gun by 22.5-45 deg,
45-135 deg (flank), > 135 deg (behind). The turret column is the joystick (after the cubic aim response);
toward = it reduces |nearest_yaw| (sign control printed: must be negative / positive). Shares are
mean +- sd over matches; "gun <10deg within N s" counts spells of the cell, from their first decision.
The idle player sits at (0, 40): it is the nearest target when its distance equals nearest_distance.
"""
import sys, numpy as np, pandas as pd
P = (0.0, 40.0)
def load(prefix):
    d = pd.read_csv(prefix + "_tanks.csv", sep=";")
    d["dp"] = np.hypot(d.x - P[0], d.z - P[1])
    d["near_player"] = (d.dp - d.nearest_distance).abs() < 3.0
    d["ay"] = d.nearest_yaw.abs()
    d["toward"] = -d.turret * np.sign(d.nearest_yaw)   # >0 = command toward nearest
    d = d.sort_values(["match", "tank", "second"]).reset_index(drop=True)
    return d
def per_match(d, mask, f):
    out = []
    for m, g in d[mask].groupby("match"):
        if len(g) >= 20: out.append(f(g))
    return (np.mean(out), np.std(out), len(out)) if out else (np.nan, np.nan, 0)
def fmt(t): return f"{t[0]:.3f}±{t[1]:.3f}"
def onsets(d, cond, horizon, ok_angle=10.0):
    """spells where cond holds; from each spell's first row, does the gun reach ok_angle of the nearest within horizon s"""
    res = []
    for (m, t), g in d.groupby(["match", "tank"]):
        c = cond[g.index].to_numpy(); sec = g.second.to_numpy(); ay = g.ay.to_numpy(); al = g.alive.to_numpy()
        start = np.flatnonzero(c & ~np.r_[False, c[:-1]])
        last = -1e9
        for i in start:
            if sec[i] - last < horizon: continue
            last = sec[i]
            j = np.searchsorted(sec, sec[i] + horizon)
            if j >= len(sec) or not al[i:j].all(): continue
            hit = np.flatnonzero(ay[i:j] < ok_angle)
            res.append((m, 1 if len(hit) else 0, (sec[i + hit[0]] - sec[i]) if len(hit) else np.nan))
    r = pd.DataFrame(res, columns=["match", "ok", "t"])
    return r
names = []
rows = {}
for a in sys.argv[1:]:
    name, prefix = a.split("=")
    d = load(prefix); names.append(name)
    alive = (d.alive == 1) & (d.second >= 1.0)
    R = {}
    for lab, dist in (("<60m", d.nearest_distance < 60), ("60-150m", (d.nearest_distance >= 60) & (d.nearest_distance < 150))):
        for alab, ang in (("22-45", (d.ay >= 22.5) & (d.ay < 45)), ("45-135 flank", (d.ay >= 45) & (d.ay < 135)), (">135 behind", d.ay >= 135)):
            m = alive & dist & ang
            R[f"{lab} {alab} | n"] = f"{int(m.sum())}"
            R[f"{lab} {alab} | share of decisions"] = f"{m.sum()/alive.sum():.3f}"
            R[f"{lab} {alab} | cmd toward (>0.05)"] = fmt(per_match(d, m, lambda g: (g.toward > 0.05).mean()))
            R[f"{lab} {alab} | cmd away (<-0.05)"] = fmt(per_match(d, m, lambda g: (g.toward < -0.05).mean()))
            R[f"{lab} {alab} | mean cmd toward (deg/decision)"] = fmt(per_match(d, m, lambda g: 18 * g.toward.mean()))
            for h in (3.0, 10.0):
                r = onsets(d, m, h)
                R[f"{lab} {alab} | gun <10deg within {h:.0f}s (n)"] = f"{r.ok.mean():.3f} ({len(r)})" if len(r) else "nan"
    # the idle player is the nearest target, close, on the flank
    m = alive & d.near_player & (d.nearest_distance < 60) & (d.ay >= 45)
    R["PLAYER nearest <60m, >45deg | n decisions"] = f"{int(m.sum())}"
    R["PLAYER | cmd toward"] = fmt(per_match(d, m, lambda g: (g.toward > 0.05).mean()))
    R["PLAYER | cmd away"] = fmt(per_match(d, m, lambda g: (g.toward < -0.05).mean()))
    for h in (3.0, 10.0):
        r = onsets(d, m, h)
        R[f"JOUEUR | gun <10deg within {h:.0f}s (n)"] = f"{r.ok.mean():.3f} ({len(r)})" if len(r) else "nan"
    m2 = alive & d.near_player & (d.nearest_distance < 60)
    R["PLAYER nearest <60m | time with gun <5deg"] = fmt(per_match(d, m2, lambda g: (g.ay < 5).mean()))
    R["PLAYER nearest <60m | time off the field >22.5"] = fmt(per_match(d, m2, lambda g: (g.ay > 22.5).mean()))
    # sanity sign: strong command toward => |yaw| decreases next decision
    g = d[alive].copy(); g["day"] = g.groupby(["match", "tank"]).ay.shift(-1) - g.ay
    s = g[(g.ay > 30) & (g.ay < 150)]
    R["sign control: d|yaw| if cmd toward>0.5 / away<-0.5 (deg/decision)"] = f"{s[s.toward>0.5].day.mean():.2f} / {s[s.toward<-0.5].day.mean():.2f}"
    R["|cmd| median, flank <60m"] = f"{d[alive & (d.nearest_distance<60) & (d.ay>=45)].turret.abs().median():.3f}"
    rows[name] = R
print(pd.DataFrame(rows).to_string())
