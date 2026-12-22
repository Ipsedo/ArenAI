"""Windows of 20 decisions starting off view (30-150 deg off the nearest enemy): the window's mean turret noise toward the enemy
against the gun's closing over the window and against the GAE advantage at the window's first decision.
Usage: held_noise_windows.py <run>/save_K <name>=<probe export prefix>..."""
import sys, numpy as np, pandas as pd, torch
GAMMA, LAM, W = 0.998, 0.95, 20
s = float(np.sqrt(float(dict(torch.jit.load(f'{sys.argv[1]}/return_scaler.pt').named_buffers())['var']) + 1e-8))
rng = np.random.default_rng(0)
for arg in sys.argv[2:]:
    name, p = arg.split('=', 1)
    d = pd.read_csv(p + '.csv', sep=';', usecols=['episode', 'step', 'tank', 'value', 'yaw', 'distance', 'mu_canon_x', 'sigma_canon_x', 'act_canon_x'])
    r = pd.read_csv(p + '_rewards.csv', sep=';')
    m = r.merge(d, on=['episode', 'step', 'tank'], how='inner').sort_values(['episode', 'tank', 'step'])
    out = []; allA = []
    for (ep, tk), g in m.groupby(['episode', 'tank'], sort=False):
        n = len(g)
        if n < W + 2 or (np.diff(g.step.values) != 1).any() or g.step.values[0] != 0: continue
        end = ((g.done.values + g.truncated.values) > 0).astype(float)
        if end[-1] == 0: continue
        rew, V = g.reward.values / s, g.value.values
        A = np.zeros(n); a = 0.0
        for t in range(n - 1, -1, -1):
            cont = 1.0 - end[t]; vn = V[t + 1] if t + 1 < n else 0.0
            a = rew[t] + GAMMA * vn * cont - V[t] + GAMMA * LAM * cont * a; A[t] = a
        allA.append(A)
        yaw = g.yaw.values; dist = g.distance.values
        eps = (np.arctanh(np.clip(g.act_canon_x.values, -0.999999, 0.999999)) - g.mu_canon_x.values) / g.sigma_canon_x.values
        for w in range(W, n - W, W):
            if dist[w] <= 0 or dist[w + W] <= 0 or not (30 <= abs(yaw[w]) < 150): continue
            sg = -np.sign(yaw[w])
            e = sg * eps[w:w + W]
            out.append((ep, e.mean(), np.corrcoef(e[:-1], e[1:])[0, 1], abs(yaw[w]) - abs(yaw[w + W]), A[w], dist[w]))
    sdA = np.concatenate(allA).std()
    o = pd.DataFrame(out, columns=['ep', 'held', 'ac1', 'closing', 'A', 'dist']); o['A'] = o.A / sdA
    def stats(b):
        return (b.held.std(), b.ac1.mean(), np.corrcoef(b.held, b.closing)[0, 1], np.polyfit(b.held, b.closing, 1)[0], np.corrcoef(b.held, b.A)[0, 1], np.polyfit(b.held, b.A, 1)[0],
                b.closing[b.held > b.held.quantile(0.8)].median(), b.closing[b.held < b.held.quantile(0.2)].median(), b.A[b.held > b.held.quantile(0.8)].mean() - b.A[b.held < b.held.quantile(0.2)].mean())
    def se(b):
        eps_ids = b.ep.unique(); v = [stats(pd.concat([b[b.ep == e] for e in rng.choice(eps_ids, len(eps_ids))])) for _ in range(100)]
        return np.std(np.array(v), axis=0)
    lab = ['sd of window-mean noise', 'lag-1 autocorrelation of the noise', 'corr(noise, closing)', 'closing deg per unit noise', 'corr(noise, advantage)', 'advantage (sd) per unit noise',
           'closing, top 20 % noise toward (deg, median)', 'closing, bottom 20 %', 'advantage, top 20 % minus bottom 20 % (sd)']
    print(f'=== {name}: {len(o)} off-view windows of {W} decisions, {o.ep.nunique()} episodes')
    half = o.ep < np.median(o.ep.unique())
    for nm, b in [('all', o), ('first half of the episodes', o[half]), ('second half', o[~half])]:
        st, e = stats(b), se(b)
        print(f'  -- {nm} (n={len(b)})'); 
        for l, x, y in zip(lab, st, e): print(f'     {l}: {x:+.3f} ± {y:.3f}')
