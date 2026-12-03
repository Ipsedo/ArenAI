"""Replay of LearningProgressCurriculum (5b481cf0) on synthetic per-bin hit/shell series."""
import numpy as np
from collections import deque

K, M, EPS, SHELLS = 6, 32, 0.2, 320

def slope(t, x):
    t = np.asarray(t, float); x = np.asarray(x, float)
    ct = t - t.mean()
    v = (ct * ct).sum()
    return 0.0 if v <= 0 else abs((ct * (x - x.mean())).sum() / v)

def run(mean_fn, nb_episodes, seed, own_rank):
    rng = np.random.default_rng(seed)
    bins = [deque(maxlen=M) for _ in range(K)]
    counts = np.zeros(K, int)
    p = np.full(K, 1 / K)
    hist, exit_ep = [], None
    for e in range(nb_episodes):
        b = rng.choice(K, p=p)
        h = mean_fn(b, counts[b], e)
        x = rng.binomial(SHELLS, h) / SHELLS
        bins[b].append((counts[b] if own_rank else e, x))
        counts[b] += 1
        if all(len(q) == M for q in bins):
            if exit_ep is None: exit_ep = e
            alp = np.array([slope(*zip(*q)) for q in bins])
            p = (1 - EPS) * alp / alp.sum() + EPS / K if alp.sum() > 0 else np.full(K, 1 / K)
            hist.append(p.copy())
    return np.array(hist), exit_ep

LEVEL = np.array([0.11, 0.07, 0.05, 0.03, 0.02, 0.015])
flat = lambda b, n, e: LEVEL[b]
# bin 1 learns with its own practice (4e-4 per own episode, cap 0.35), bin 0 flat
learn1 = lambda b, n, e: min(0.35, LEVEL[1] + 4e-4 * n) if b == 1 else LEVEL[b]
equal = lambda b, n, e: 0.05

for name, fn in (("A flat, 566 levels (no progress anywhere)", flat),
                 ("B flat, equal level 0.05 in every bin", equal),
                 ("C bin 1 learns 4e-4 per own episode, others flat", learn1)):
    for own in (False, True):
        ps, top, exits = [], [], []
        for s in range(40):
            h, ex = run(fn, 1500, s, own)
            tail = h[-500:].mean(0)
            ps.append(tail); top.append(tail.max()); exits.append(ex)
        ps = np.array(ps)
        print(f"{name} | t = {'rank inside the bin' if own else 'global episode index (run 566)'}")
        print("   mean p_bin (last 500 ep, 40 seeds):", np.round(ps.mean(0), 3),
              " mean of max p:", round(float(np.mean(top)), 3),
              " argmax counts:", np.bincount(ps.argmax(1), minlength=K), " bootstrap exit ep:", int(np.mean(exits)))
