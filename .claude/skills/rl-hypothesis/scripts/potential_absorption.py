"""Has the critic absorbed the aim potential placed inside the reward?

Usage: potential_absorption.py <run>/save_K <probe export prefix>...
Discounted return G = events part GE + (-phi/s) exactly (phi rebuilt backward from the shaping, phi(end) = 0, s the
return scale of the save). With V = V0 + b (-phi/s): slope of (G - V) on -phi/s = 1 - b; on tanks dry for 20+ decisions
(no hit possible, GE ~ 0) the slope of V on -phi/s is b itself. b = 1 absorbed, b = 0 ignored.
"""
import sys, numpy as np, pandas as pd, torch
GAMMA = 0.998
save_dir = sys.argv[1]
s = float(np.sqrt(float(dict(torch.jit.load(f'{save_dir}/return_scaler.pt').named_buffers())['var']) + 1e-8))
rng = np.random.default_rng(0)
for p in sys.argv[2:]:
    d = pd.read_csv(p + '.csv', sep=';', usecols=['episode', 'step', 'tank', 'value', 'shells'])
    r = pd.read_csv(p + '_rewards.csv', sep=';')
    m = r.merge(d, on=['episode', 'step', 'tank'], how='inner').sort_values(['episode', 'tank', 'step'])
    m['shaping'] = m.reward - 3 * m.hit - m.kill - m.received - m.death
    out = []
    for (ep, tk), g in m.groupby(['episode', 'tank'], sort=False):
        n = len(g)
        if n < 5 or (np.diff(g.step.values) != 1).any(): continue
        end = ((g.done.values + g.truncated.values) > 0).astype(float)
        if end[-1] == 0: continue
        ev = (g.reward.values - g.shaping.values) / s
        F = g.shaping.values
        GE = np.zeros(n); phi = np.zeros(n); ge = 0.0; ph = 0.0
        for t in range(n - 1, -1, -1):
            cont = 1.0 - end[t]
            ge = ev[t] + GAMMA * cont * ge
            ph = GAMMA * ph * cont - F[t]
            GE[t], phi[t] = ge, ph
        shells = g.shells.values
        dry_since = np.zeros(n); c = 0
        for t in range(n):
            c = c + 1 if shells[t] == 0 else 0
            dry_since[t] = c
        out.append(pd.DataFrame(dict(ep=ep, V=g.value.values, GE=GE, x=-phi / s, dry_since=dry_since)))
    o = pd.concat(out); o['G'] = o.GE + o.x
    def slope(y, x): return np.polyfit(x, y, 1)[0]
    def boot(f, b0):
        eps = b0.ep.unique(); v = []
        for _ in range(200):
            v.append(f(pd.concat([b0[b0.ep == e] for e in rng.choice(eps, len(eps))])))
        return np.std(v)
    print(f'=== {p}: {len(o)} decisions; scale s={s:.3f}; sd of -phi/s {o.x.std():.3f}, sd of V {o.V.std():.3f}, sd of events return GE {o.GE.std():.3f}')
    for label, sub in [('all decisions', o), ('dry for 20+ decisions (no hit possible)', o[o.dry_since >= 20]), ('armed', o[o.dry_since == 0])]:
        print(f'  -- {label}: n={len(sub)}, mean V {sub.V.mean():+.3f}, mean G {sub.G.mean():+.3f}, mean GE {sub.GE.mean():+.3f}, mean -phi/s {sub.x.mean():+.3f}')
        for name, f in [('identity check, oracle critic without potential (V:=GE): slope of G-V on -phi/s (expect 1)', lambda b: slope(b.G - b.GE, b.x)),
                        ('placebo, potential shuffled: slope of G-V', lambda b: slope((b.G - b.V).values, rng.permutation(b.x.values))),
                        ('MEASURE 1-b: slope of (G - V) on -phi/s  (0 = critic has absorbed the potential, 1 = ignores it)', lambda b: slope(b.G - b.V, b.x)),
                        ('MEASURE b: slope of V on -phi/s', lambda b: slope(b.V, b.x)),
                        ('events return GE on -phi/s (the confound: 0 = none)', lambda b: slope(b.GE, b.x)),
                        ('share of the variance of G explained by V (R2)', lambda b: 1 - ((b.G - b.V) ** 2).mean() / b.G.var())]:
            print(f'     {name}: {f(sub):+.3f} ± {boot(f, sub):.3f}')
