"""Hits and gun path by the gun's starting offset (yaw off the nearest enemy at decision 0).

Usage: start_offset_reading.py <name>=<probe export prefix>...
Per starting-offset bucket: hits per tank-episode (exact, from _rewards.csv), share of the hits, median |yaw| at
0 / 0.5 / 1.0 / 1.5 s, share within 1 and 3 deg at 1.5 s. Read sampled against --deterministic exports to bound what
the sampling noise costs the lay.
"""
import sys, numpy as np, pandas as pd
BINS = [0, 1, 3, 10, 30, 90, 180.01]
LAB = ['<1', '1-3', '3-10', '10-30', '30-90', '>=90']
for arg in sys.argv[1:]:
    name, p = arg.split('=', 1)
    d = pd.read_csv(p + '.csv', sep=';', usecols=['episode', 'step', 'tank', 'yaw', 'distance', 'shells'])
    r = pd.read_csv(p + '_rewards.csv', sep=';', usecols=['episode', 'step', 'tank', 'hits', 'fired'])
    d = d[d.distance > 0]
    start = d[d.step == 0].assign(b=lambda x: pd.cut(x.yaw.abs(), BINS, labels=LAB, right=False))[['episode', 'tank', 'b', 'yaw']].rename(columns={'yaw': 'yaw0'})
    h = r.groupby(['episode', 'tank']).agg(hits=('hits', 'sum'), fired=('fired', 'sum')).reset_index()
    early = r[r.step < 15].groupby(['episode', 'tank']).hits.sum().rename('hits_early').reset_index()
    t = start.merge(h, on=['episode', 'tank']).merge(early, on=['episode', 'tank'], how='left').fillna({'hits_early': 0})
    ep_len = d.groupby('episode').step.max().mean() + 1
    print(f'=== {name}: {len(t)} tank-episodes, {t.episode.nunique()} episodes, mean episode {ep_len/10:.1f} s, hits per tank-episode {t.hits.mean():.3f}, hit/shell {t.hits.sum()/max(t.fired.sum(),1):.3f}')
    d = d.merge(start[['episode', 'tank', 'b']], on=['episode', 'tank'])
    rows = []
    for b in LAB:
        tb = t[t.b == b]; db = d[d.b == b]
        if len(tb) == 0: continue
        per_ep = tb.groupby('episode').hits.mean()
        def med(step):
            x = db[db.step == step].yaw.abs()
            return round(float(x.median()), 1) if len(x) else float('nan')
        def within(step, deg):
            x = db[db.step == step].yaw.abs()
            return round(float((x < deg).mean()), 2) if len(x) else float('nan')
        rows.append((b, len(tb), round(len(tb) / len(t), 2), round(tb.hits.mean(), 2), round(per_ep.std() / np.sqrt(len(per_ep)), 2), round(tb.hits.sum() / t.hits.sum(), 2) if t.hits.sum() else 0,
                     round(tb.hits_early.sum() / max(tb.hits.sum(), 1), 2), med(0), med(5), med(10), med(15), within(15, 1), within(15, 3)))
    print(pd.DataFrame(rows, columns=['start off (deg)', 'n', 'share', 'hits/tank-ep', 'se', 'share of hits', 'of which <1.5 s', '|yaw| med t=0', '0.5 s', '1.0 s', '1.5 s', '<1deg @1.5s', '<3deg @1.5s']).to_string(index=False))
    w = d[(d.step >= 5) & (d.step < 20)]
    print(f'  decisions 0.5-2.0 s: within 1 deg {(w.yaw.abs() < 1).mean():.3f}, within 3 deg {(w.yaw.abs() < 3).mean():.3f}, median |yaw| {w.yaw.abs().median():.1f} deg (n={len(w)})')
