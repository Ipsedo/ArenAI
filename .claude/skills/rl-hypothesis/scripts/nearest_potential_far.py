"""Does the nearest-enemy aim potential pay far aiming, and what does it weigh in the advantage?

Usage: nearest_potential_far.py <probe prefix> <save folder>
Needs <prefix>.csv (decisions with `aim_p` and `value`) and <prefix>_rewards.csv. Bands on the NEAREST living enemy.
A: potential on / peak by distance band. B: turret credit, critic-free (F one-step, event lambda-return E, E + c F).
C: decisions aligned < 5 deg on a target beyond 100 m that is not the nearest. D: same credit with the run's critic (GAE).
E: trigger and hold once aligned < 2 deg, by target distance, target = the nearest or not.
"""
import sys, numpy as np, pandas as pd, torch
pre, save = sys.argv[1], sys.argv[2]
GAMMA, LAM = 0.998, 0.95
var = float(dict(torch.jit.load(f"{save}/return_scaler.pt").named_buffers())["var"])
cols = ["episode","step","tank","distance","yaw","pitch","best_angle","best_distance","can_fire","shells",
        "mu_canon_x","sigma_canon_x","act_canon_x","aim_p","p_fire"]
d = pd.read_csv(pre+".csv", sep=";", usecols=cols).merge(pd.read_csv(pre+"_rewards.csv", sep=";"), on=["episode","step","tank"], how="left")
d = d.sort_values(["episode","tank","step"]).reset_index(drop=True)
nxt = d.groupby(["episode","tank"]).shift(-1)
end = ((d.done>0)|(d.truncated>0)|nxt.step.isna()|(nxt.step!=d.step+1)).values
key = d.episode.values*1000+d.tank.values
def lam_sum(x, lam):
    out = np.zeros(len(x)); run = 0.
    for i in range(len(x)-1, -1, -1):
        if i == len(x)-1 or key[i] != key[i+1] or end[i]: run = 0.
        run = x[i]+GAMMA*lam*run; out[i] = run
    return out
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 30 else float("nan")
z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999))-d.mu_canon_x)/d.sigma_canon_x
turn = ((nxt.yaw-d.yaw+180) % 360)-180
live = (d.distance > 0) & (nxt.distance > 0) & ~end
small = live & (turn.abs() < 40)
toward = z*(-np.sign(corr(d.act_canon_x[small], turn[small]))*np.sign(d.yaw))
armed = live & (d.shells > 0) & (d.can_fire > 0) & (d.step >= 10) & (z.abs() < 4)
F = (np.where(end, 0., GAMMA*nxt.aim_p.fillna(0))-d.aim_p).values/np.sqrt(var)
E = lam_sum(d.reward.fillna(0).values/np.sqrt(var), LAM)
print(f"n {len(d)} armed {armed.sum()} | sigma_R {np.sqrt(var):.4f} | sd on armed: GAE-free event lambda-return {E[armed].std():.4f}, shaping F x1 {F[armed].std():.5f}, ratio {F[armed].std()/E[armed].std():.4f}")
BANDS = ((0,60),(60,100),(100,150),(150,200),(200,1e9))
print("\nA. potential by distance of the nearest living enemy (armed)")
print("band | n | share | aim_p>0 | mean aim_p | aim_p, |yaw|<5 | aim_p, |yaw|>90 | nearest<5deg | p_fire")
for lo, hi in BANDS:
    m = armed & (d.distance >= lo) & (d.distance < hi)
    a = d.aim_p[m]; y = d.yaw[m].abs()
    print(f"{lo}-{hi:g} | {m.sum()} | {m.sum()/armed.sum():.3f} | {(a>1e-6).mean():.3f} | {a.mean():.3f} | {a[y<5].mean():.3f} (n {int((y<5).sum())}) | {a[y>90].mean():.3f} | {(y<5).mean():.3f} | {d.p_fire[m].mean():.3f}")
print("\nB. turret credit: corr(z toward nearest, credit), |yaw| 30-90 / 90-180")
print("band | F one-step (c=inf) | E only (c=0) | E + 1 F (run 570) | E + 100 F (run 568)")
for lo, hi in BANDS[:4]:
    row = []
    for cname, A in (("F", F), ("E", E), ("E+F", E+F), ("E+100F", E+100*F)):
        cells = []
        for ylo, yhi in ((30, 90), (90, 181)):
            m = (armed & (d.distance >= lo) & (d.distance < hi) & (d.yaw.abs() >= ylo) & (d.yaw.abs() < yhi)).values
            cells.append(f"{corr(toward[m], A[m]):+.3f}")
        row.append(" / ".join(cells))
    m = (armed & (d.distance >= lo) & (d.distance < hi) & (d.yaw.abs() >= 30)).values
    print(f"{lo}-{hi:g} (n {m.sum()}, se ~{1/np.sqrt(max(m.sum()/2,1)):.3f}) | " + " | ".join(row))
print("\nC. aligned (<5 deg) on a target beyond 100 m: is it the potential's target?")
far = armed & (d.best_angle < 5) & (d.best_distance >= 100)
other = far & (d.distance < d.best_distance-10)
same = far & ~(d.distance < d.best_distance-10)
print(f"aligned-far armed decisions {far.sum()} ({far.sum()/armed.sum():.3f} of armed); a closer enemy exists {other.sum()/max(far.sum(),1):.3f}")
print(f"mean aim_p: far target is the nearest {d.aim_p[same].mean():.3f} (n {same.sum()}) | a closer enemy exists {d.aim_p[other].mean():.3f} (n {other.sum()}); |yaw to nearest| median there {d.yaw[other].abs().median():.0f} deg, nearest distance median {d.distance[other].median():.0f} m")
print(f"share of all armed decisions aligned <5 deg on any target: {(armed&(d.best_angle<5)).sum()/armed.sum():.3f}; on the nearest: {(armed&(d.yaw.abs()<5)).sum()/armed.sum():.3f}")
# D. with the run's critic: GAE_0.95 on events
v = pd.read_csv(pre+".csv", sep=";", usecols=["episode","step","tank","value"]).sort_values(["episode","tank","step"]).reset_index(drop=True).value
vn = v.groupby(key).shift(-1).fillna(0).values
delta = d.reward.fillna(0).values/np.sqrt(var) + np.where(end, 0., GAMMA*vn) - v.values
G = lam_sum(delta, LAM)
print(f"\nD. critic GAE: corr(value, event lambda-return) {corr(v.values[armed], E[armed]):+.3f}; sd on armed: GAE {G[armed].std():.4f}, F {F[armed].std():.5f}, ratio {F[armed].std()/G[armed].std():.4f}")
print("band | GAE only | GAE + 1 F (570) | GAE + 100 F")
for lo, hi in BANDS[:4]:
    row = []
    for A in (G, G+F, G+100*F):
        cells = []
        for ylo, yhi in ((30, 90), (90, 181)):
            m = (armed & (d.distance >= lo) & (d.distance < hi) & (d.yaw.abs() >= ylo) & (d.yaw.abs() < yhi)).values
            cells.append(f"{corr(toward[m], A[m]):+.3f}")
        row.append(" / ".join(cells))
    print(f"{lo}-{hi:g} | " + " | ".join(row))
# E. trigger and hold once aligned, target = the nearest or another enemy
e = pd.read_csv(pre+".csv", sep=";", usecols=["episode","step","tank","distance","yaw","best_angle","best_distance","can_fire","shells","p_fire"]).sort_values(["episode","tank","step"]).reset_index(drop=True)
n15 = e.groupby(["episode","tank"]).shift(-15)
ok = (n15.step == e.step+15) & (n15.distance > 0)
arm = (e.can_fire > 0) & (e.shells > 0) & (e.step >= 10) & (e.distance > 0)
print("\nE. aligned < 2 deg on the best target (armed): band | target | n | p_fire | still < 5 deg on a target within 25 m of that range after 15 steps | nearest < 5 deg after 15 steps")
for lo, hi in ((0, 60), (60, 100), (100, 150), (150, 250)):
    al = arm & (e.best_angle < 2) & (e.best_distance >= lo) & (e.best_distance < hi)
    for name, m in (("nearest", al & (e.distance >= e.best_distance-10)), ("other", al & (e.distance < e.best_distance-10))):
        if m.sum() < 30: print(f"{lo}-{hi} | {name} | {m.sum()} | -"); continue
        k = m & ok
        hold = ((n15.best_angle < 5) & ((n15.best_distance-e.best_distance).abs() < 25))[k].mean()
        print(f"{lo}-{hi} | {name} | {m.sum()} | {e.p_fire[m].mean():.3f} | {hold:.3f} | {(n15.yaw.abs()[k] < 5).mean():.3f}")
