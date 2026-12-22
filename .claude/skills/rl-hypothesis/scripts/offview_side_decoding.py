"""Side (left / right) of the nearest enemy decoded linearly from what the actor computes.
Usage: offview_side_decoding.py <name>=<probe prefix>... (exports with --features and --panorama_features); Adam logistic regression, 8 folds by episode, se by bootstrap of episodes."""
import sys, numpy as np, pandas as pd, torch
torch.set_num_threads(8)
CELLS = (('in view 5-30 deg, first second (control)', 5, 30, 0, 100, 0, 10),
         ('off view 30-150 deg, < 60 m', 30, 150, 0, 60, 10, 10**6),
         ('off view 30-150 deg, 60-100 m', 30, 150, 60, 100, 10, 10**6),
         ('off view 30-150 deg, 100-200 m', 30, 150, 100, 200, 10, 10**6))
def rows(path, d):
    a = np.fromfile(path, dtype=np.float32); a = a.reshape(len(d), a.size // len(d))
    assert (a[:, 0] == d.episode.values).all() and (a[:, 1] == d.step.values).all() and (a[:, 2] == d.tank.values).all()
    return a[:, 3:]
def auc(s, t):
    r = pd.Series(s).rank().values; n1 = t.sum(); n0 = len(t) - n1
    return (r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
def oof(x, y, ep, K=8):
    eps = np.unique(ep); np.random.default_rng(0).shuffle(eps); s = np.zeros(len(y))
    for f in range(K):
        te = np.isin(ep, eps[f::K]); tr = ~te
        xt = torch.tensor(x[tr]); m, sd = xt.mean(0), xt.std(0) + 1e-6
        xt = (xt - m) / sd; yt = torch.tensor(y[tr], dtype=torch.float32)
        w = torch.zeros(x.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.02)
        for _ in range(300):
            opt.zero_grad()
            (torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + 1e-3 * (w ** 2).sum()).backward(); opt.step()
        with torch.no_grad(): s[te] = (((torch.tensor(x[te]) - m) / sd) @ w + b).numpy()
    return s
def with_se(s, y, ep, rng):
    eps = np.unique(ep); idx = {e: np.where(ep == e)[0] for e in eps}; v = []
    for _ in range(200):
        i = np.concatenate([idx[e] for e in rng.choice(eps, len(eps))]); v.append(auc(s[i], y[i]))
    return f'{auc(s, y):.3f} ± {np.nanstd(v):.3f}'
for arg in sys.argv[1:]:
    name, p = arg.split('=', 1)
    d = pd.read_csv(p + '.csv', sep=';', usecols=['episode', 'step', 'tank', 'yaw', 'distance', 'mu_canon_x'])
    feat = rows(p + '.features', d); pano = rows(p + '.panorama', d)
    X = {'heads input h': feat[:, :128], 'panorama enc.': pano, 'camera enc.': feat[:, 128:]}
    yaw, dist, ep, mu, step = d.yaw.values, d.distance.values, d.episode.values, d.mu_canon_x.values, d.step.values
    rng = np.random.default_rng(1)
    print(f'##### {name}: {len(d)} decisions, {len(np.unique(ep))} episodes')
    out = []
    for label, blo, bhi, dlo, dhi, slo, shi in CELLS:
        sel = (np.abs(yaw) >= blo) & (np.abs(yaw) < bhi) & (dist >= dlo) & (dist < dhi) & (dist > 0) & (step >= slo) & (step < shi)
        n = int(sel.sum()); y = yaw[sel] > 0
        if n < 400: continue
        te = d[sel].groupby(['episode', 'tank']).ngroups
        row = [label, n, te] + [with_se(oof(x[sel], y, ep[sel]), y, ep[sel], rng) for x in X.values()]
        ys = rng.permutation(y)
        row.append(with_se(oof(X['heads input h'][sel], ys, ep[sel]), ys, ep[sel], rng))
        row.append(with_se(-mu[sel], y, ep[sel], rng))
        out.append(row)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(out, columns=['cell', 'n', 'tank-ep'] + list(X) + ['shuffled (h)', 'turret mean command, toward']).to_string(index=False))
