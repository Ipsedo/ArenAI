"""Policy-gradient push on the turret, per bucket of yaw off the nearest enemy.

Usage: turret_push.py <run>/save_K <probe export prefix>...
Correlation between the GAE advantage (gamma 0.998, lambda 0.95, the save's return scale and critic) and the sampled
turret noise counted toward the target; the same with the shaping-only advantage; a shuffled placebo.
"""
import sys, numpy as np, pandas as pd, torch
GAMMA, LAM = 0.998, 0.95
save_dir = sys.argv[1]
s = float(np.sqrt(float(dict(torch.jit.load(f'{save_dir}/return_scaler.pt').named_buffers())['var']) + 1e-8))
rng = np.random.default_rng(0)
for p in sys.argv[2:]:
    d = pd.read_csv(p + '.csv', sep=';', usecols=['episode', 'step', 'tank', 'value', 'yaw', 'distance', 'mu_canon_x', 'sigma_canon_x', 'act_canon_x'])
    r = pd.read_csv(p + '_rewards.csv', sep=';')
    m = r.merge(d, on=['episode', 'step', 'tank'], how='inner').sort_values(['episode', 'tank', 'step'])
    m['shaping'] = m.reward - 3 * m.hit - m.kill - m.received - m.death
    out = []
    for (ep, tk), g in m.groupby(['episode', 'tank'], sort=False):
        n = len(g)
        if n < 5 or (np.diff(g.step.values) != 1).any(): continue
        end = ((g.done.values + g.truncated.values) > 0).astype(float)
        if end[-1] == 0: continue
        rew, F, V = g.reward.values / s, g.shaping.values / s, g.value.values
        A = np.zeros(n); AF = np.zeros(n); a = af = 0.0
        for t in range(n - 1, -1, -1):
            cont = 1.0 - end[t]; vn = V[t + 1] if t + 1 < n else 0.0
            a = rew[t] + GAMMA * vn * cont - V[t] + GAMMA * LAM * cont * a
            af = F[t] + GAMMA * LAM * cont * af
            A[t], AF[t] = a, af
        u = np.arctanh(np.clip(g.act_canon_x.values, -0.999999, 0.999999))
        eps = (u - g.mu_canon_x.values) / g.sigma_canon_x.values
        out.append(pd.DataFrame(dict(ep=ep, A=A, AF=AF, eps=eps, yaw=g.yaw.values, dist=g.distance.values)))
    o = pd.concat(out); o = o[o.dist > 0]
    o['A'] = (o.A - o.A.mean()) / o.A.std()
    # a positive command raises the yaw to the target (checked on these exports): toward = -sign(yaw) * eps
    o['toward'] = -np.sign(o.yaw) * o.eps
    print(f'=== {p}: {len(o)} decisions; sd of eps {o.eps.std():.2f} (expect 1)')
    rows = []
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 45), (45, 90), (90, 180)]:
        b = o[(o.yaw.abs() > lo) & (o.yaw.abs() <= hi)]
        eps_ids = b.ep.unique()
        def c(x, col): return np.corrcoef(x[col], x.toward)[0, 1]
        bs = [c(pd.concat([b[b.ep == e] for e in rng.choice(eps_ids, len(eps_ids))]), 'A') for _ in range(100)]
        rows.append((f'{lo}-{hi}', len(b), round(c(b, 'A'), 3), round(float(np.std(bs)), 3), round(c(b, 'AF'), 3),
                     round(np.corrcoef(b.A, rng.permutation(b.toward.values))[0, 1], 3)))
    print(pd.DataFrame(rows, columns=['|yaw| deg', 'n', 'corr(advantage, noise toward target)', 'se', 'same, shaping-only advantage', 'placebo shuffled']).to_string(index=False))
