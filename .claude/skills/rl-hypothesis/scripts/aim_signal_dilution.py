"""Where the aim help's own signal is lost: correlation between the turret noise toward the off-view enemy and the aim help credited in several ways.
Usage: aim_signal_dilution.py <run>/save_K <name>=<probe export prefix>..."""
import sys, numpy as np, pandas as pd, torch
GAMMA = 0.998
s = float(np.sqrt(float(dict(torch.jit.load(f'{sys.argv[1]}/return_scaler.pt').named_buffers())['var']) + 1e-8))
rng = np.random.default_rng(0)
def gae(x, end, lam, V=None):
    n = len(x); out = np.zeros(n); a = 0.0
    for t in range(n - 1, -1, -1):
        cont = 1.0 - end[t]
        d = x[t] if V is None else x[t] + GAMMA * (V[t + 1] if t + 1 < n else 0.0) * cont - V[t]
        a = d + GAMMA * lam * cont * a; out[t] = a
    return out
for arg in sys.argv[2:]:
    name, p = arg.split('=', 1)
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
        F = g.shaping.values / s; R = g.reward.values / s; V = g.value.values
        phi = np.zeros(n); ph = 0.0
        for t in range(n - 1, -1, -1):
            ph = GAMMA * ph * (1.0 - end[t]) - g.shaping.values[t]; phi[t] = ph
        Fnc = F.copy(); Fnc[-1] = (GAMMA - 1.0) * phi[-1] / s          # no payment at the cut: the potential is kept, not zeroed
        eps = (np.arctanh(np.clip(g.act_canon_x.values, -0.999999, 0.999999)) - g.mu_canon_x.values) / g.sigma_canon_x.values
        cols = dict(ep=ep, toward=-np.sign(g.yaw.values) * eps, ay=np.abs(g.yaw.values), dist=g.distance.values, left=np.arange(n)[::-1],
                    step2=np.r_[phi[2:], [np.nan, np.nan]] - phi, A=gae(R, end, 0.95, V), E95=gae(R - F, end, 0.95, V))
        for lam in (0.0, 0.5, 0.8, 0.95):
            cols[f'F{lam}'] = gae(F, end, lam); cols[f'N{lam}'] = gae(Fnc, end, lam)
        out.append(pd.DataFrame(cols))
    o = pd.concat(out); o = o[(o.dist > 0) & (o.ay >= 30)]
    ids = o.ep.unique(); idx = {e: np.where(o.ep.values == e)[0] for e in ids}
    def c(col, b=o):
        k = b[b[col].notna()]; return np.corrcoef(k.toward, k[col])[0, 1]
    def se(col):
        return np.std([c(col, o.iloc[np.concatenate([idx[e] for e in rng.choice(ids, len(ids))])]) for _ in range(60)])
    print(f'=== {name}: {len(o)} off-view decisions, {len(ids)} episodes — correlation with the turret noise toward the enemy')
    for lab, col in [('aim error two decisions later minus now (the immediate effect)', 'step2'),
                     ('aim help credited over 1 decision (lambda 0)', 'F0.0'), ('lambda 0.5', 'F0.5'), ('lambda 0.8', 'F0.8'), ('lambda 0.95, as trained', 'F0.95'),
                     ('lambda 0.95, without the payment at the episode cut', 'N0.95'), ('lambda 0.8, without the payment at the cut', 'N0.8'), ('lambda 0.5, without the payment at the cut', 'N0.5'),
                     ('whole learning signal (hits, critic and aim help), as trained', 'A')]:
        print(f'   {lab}: {c(col):+.3f} ± {se(col):.3f}')
    far = o[o.left > 40]
    print(f'   lambda 0.95, decisions more than 4 s before the cut only: {c("F0.95", far):+.3f} (n={len(far)}); sd of the aim help credited (lambda 0.95): {o["F0.95"].std():.3f}, without the cut payment {o["N0.95"].std():.3f}; sd of the rest of the signal {o.E95.std():.3f}')
