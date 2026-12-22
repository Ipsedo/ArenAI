"""How often no enemy is within 30 deg of the gun, and the advantage's push on the turret toward the nearest enemy there.
Usage: front_enemy_push.py <run>/save_K <name>=<probe export prefix>..."""
import sys, numpy as np, pandas as pd, torch
GAMMA, LAM = 0.998, 0.95
s = float(np.sqrt(float(dict(torch.jit.load(f'{sys.argv[1]}/return_scaler.pt').named_buffers())['var']) + 1e-8))
rng = np.random.default_rng(0)
for arg in sys.argv[2:]:
    name, p = arg.split('=', 1)
    d = pd.read_csv(p + '.csv', sep=';', usecols=['episode', 'step', 'tank', 'value', 'yaw', 'distance', 'best_angle', 'shells', 'mu_canon_x', 'sigma_canon_x', 'act_canon_x'])
    r = pd.read_csv(p + '_rewards.csv', sep=';')
    m = r.merge(d, on=['episode', 'step', 'tank'], how='inner').sort_values(['episode', 'tank', 'step'])
    out = []
    for (ep, tk), g in m.groupby(['episode', 'tank'], sort=False):
        n = len(g)
        if n < 8 or (np.diff(g.step.values) != 1).any(): continue
        end = ((g.done.values + g.truncated.values) > 0).astype(float)
        if end[-1] == 0: continue
        rew, V = g.reward.values / s, g.value.values
        A = np.zeros(n); a = 0.0
        for t in range(n - 1, -1, -1):
            cont = 1.0 - end[t]; vn = V[t + 1] if t + 1 < n else 0.0
            a = rew[t] + GAMMA * vn * cont - V[t] + GAMMA * LAM * cont * a; A[t] = a
        eps = (np.arctanh(np.clip(g.act_canon_x.values, -0.999999, 0.999999)) - g.mu_canon_x.values) / g.sigma_canon_x.values
        out.append(pd.DataFrame(dict(ep=ep, step=g.step.values, A=A, toward=-np.sign(g.yaw.values) * eps, ay=np.abs(g.yaw.values), best=g.best_angle.values, dist=g.distance.values, armed=g.shells.values > 0)))
    o = pd.concat(out); o = o[o.dist > 0]; sdA = o.A.std()
    off = o[o.ay >= 30]
    pops = {'gun 30+ deg off the nearest enemy': off,
            '  of which another enemy within 10 deg of the gun': off[off.best < 10],
            '  of which another enemy within 10-30 deg': off[(off.best >= 10) & (off.best < 30)],
            '  of which nobody within 30 deg of the gun': off[off.best >= 30],
            '  nobody within 30 deg, tank still armed': off[(off.best >= 30) & off.armed]}
    print(f'=== {name}: {len(o)} decisions, {o.ep.nunique()} episodes; first decision of the episode: nobody within 30 deg of the gun for {(o[o.step == 0].best >= 30).mean():.2f} of the tanks')
    for lab, b in pops.items():
        ids = b.ep.unique(); idx = {e: np.where(b.ep.values == e)[0] for e in ids}
        f = lambda bb: np.mean(bb.toward.values * (bb.A.values - bb.A.values.mean())) / sdA
        v = [f(b.iloc[np.concatenate([idx[e] for e in rng.choice(ids, len(ids))])]) for _ in range(100)]
        print(f'  {lab}: share of all decisions {len(b)/len(o):.3f}, push toward the nearest / sd(A) {f(b):+.4f} ± {np.std(v):.4f}')
