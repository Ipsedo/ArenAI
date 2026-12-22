"""Policy-gradient push on the turret toward the nearest enemy, split by what pays it.
cov(turret noise toward the enemy, advantage part), x1000, in return units per unit of standardised noise.
Usage: turret_push_parts.py <run>/save_K <probe export prefix>..."""
import sys, numpy as np, pandas as pd, torch
GAMMA, LAM = 0.998, 0.95
s = float(np.sqrt(float(dict(torch.jit.load(f'{sys.argv[1]}/return_scaler.pt').named_buffers())['var']) + 1e-8))
rng = np.random.default_rng(0)
for p in sys.argv[2:]:
    d = pd.read_csv(p + '.csv', sep=';', usecols=['episode', 'step', 'tank', 'value', 'yaw', 'distance', 'mu_canon_x', 'sigma_canon_x', 'act_canon_x'])
    r = pd.read_csv(p + '_rewards.csv', sep=';')
    m = r.merge(d, on=['episode', 'step', 'tank'], how='inner').sort_values(['episode', 'tank', 'step'])
    m['shaping'] = m.reward - 3 * m.hit - m.kill - m.received - m.death
    out = []
    for (ep, tk), g in m.groupby(['episode', 'tank'], sort=False):
        n = len(g)
        if n < 8 or (np.diff(g.step.values) != 1).any(): continue
        end = ((g.done.values + g.truncated.values) > 0).astype(float)
        if end[-1] == 0: continue
        F = g.shaping.values / s; E = g.reward.values / s - F; V = g.value.values
        AF = np.zeros(n); AE = np.zeros(n); AV = np.zeros(n); D1 = np.zeros(n); af = ae = av = 0.0
        phi = np.zeros(n); ph = 0.0
        for t in range(n - 1, -1, -1):
            cont = 1.0 - end[t]; vn = V[t + 1] if t + 1 < n else 0.0
            af = F[t] + GAMMA * LAM * cont * af
            ae = E[t] + GAMMA * LAM * cont * ae
            av = GAMMA * vn * cont - V[t] + GAMMA * LAM * cont * av
            ph = GAMMA * ph * cont - g.shaping.values[t]
            AF[t], AE[t], AV[t], phi[t] = af, ae, av, ph
        # one-step credit of the potential: Phi two decisions later minus now (the turret shows a command one decision late)
        d2 = (np.r_[phi[2:], [np.nan, np.nan]] - phi) / s
        u = np.arctanh(np.clip(g.act_canon_x.values, -0.999999, 0.999999))
        eps = (u - g.mu_canon_x.values) / g.sigma_canon_x.values
        out.append(pd.DataFrame(dict(ep=ep, toward=-np.sign(g.yaw.values) * eps, AF=AF, AE=AE, AV=AV, d2=d2, ay=np.abs(g.yaw.values), dist=g.distance.values,
                                     left=np.arange(n)[::-1])))
    o = pd.concat(out); o = o[o.dist > 0]; o['A'] = o.AF + o.AE + o.AV
    sdA = o.A.std()
    print(f'=== {p.split("/")[-1]}: {len(o)} decisions, sd of the advantage {sdA:.3f}')
    rows = []
    for lo, hi in [(5, 30), (30, 90), (90, 180)]:
        b = o[(o.ay > lo) & (o.ay <= hi)]
        eps_ids = b.ep.unique(); idx = {e: np.where(b.ep.values == e)[0] for e in eps_ids}
        def cov(col, bb=b): return 1000 * np.mean(bb.toward.values * (bb[col].values - bb[col].values.mean()))
        def se(col):
            v = []
            for _ in range(100):
                i = np.concatenate([idx[e] for e in rng.choice(eps_ids, len(eps_ids))]); bb = b.iloc[i]; v.append(cov(col, bb))
            return np.std(v)
        k = b[b.d2.notna()]
        rows.append((f'{lo}-{hi}', len(b), f"{cov('A'):+.1f} ± {se('A'):.1f}", f"{cov('AF'):+.1f} ± {se('AF'):.1f}", f"{cov('AE'):+.1f} ± {se('AE'):.1f}", f"{cov('AV'):+.1f} ± {se('AV'):.1f}",
                     f"{1000*np.mean(k.toward.values*(k.d2.values-k.d2.values.mean())):+.1f}", f"{cov('A')/1000/sdA:+.3f}",
                     f"{cov('AF', b[b.left > 40]):+.1f}", f"{cov('AF', b[b.left <= 20]):+.1f}"))
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows, columns=['|yaw|', 'n', 'push, total', 'from the potential', 'from hits/kills/received', 'from the critic', 'potential, one-step limit', 'total / sd(A)',
                                      'potential, >4 s before the end', 'potential, last 2 s']).to_string(index=False))
