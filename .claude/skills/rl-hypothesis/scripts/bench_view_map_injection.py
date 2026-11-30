"""Bench A: does a supervised presence map of the main view let a policy-gradient head learn the side of a far target?

Usage: bench_view_map_injection.py <run actor.pt>
Data: 551 s20 forced-zoom frames with projected sightings (2026-11-23), map trained on them (block 4, footprint).
Inputs compared, each frozen: supervised map (8x16 probabilities), the run's PG-trained main CNN (flattened),
an untrained CNN. Task: sign of the screen abscissa of the nearest visible enemy (turn left / right), linear head
trained by REINFORCE with Gaussian action and advantage SNR rho; plus supervised linear decoding as upper bound.
"""

import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

P = "outputs/comparisons/2026-11-23_origine_balayage/data/banc_551_s20_zoom"
MAP = P + "_carte_d4_f1.pt"
H, W, NT = 128, 256, 32
BUCKETS = [(0, 60), (60, 100), (100, 200), (200, 400)]
SIGMA = 0.36
dev = "cuda"

d = pd.read_csv(P + ".csv", sep=";", usecols=["episode", "step", "tank"])
N = len(d)
rec = 40 + 3 * H * W
fr = np.memmap(P + ".frames", dtype=np.uint8, mode="r", shape=(N, rec))
sg = np.fromfile(P + ".sightings", dtype=np.float32).reshape(N, 4 + 5 * (NT - 1))
nb = sg[:, 3].astype(int)
S = sg[:, 4:].reshape(N, NT - 1, 5)
ok = np.arange(NT - 1)[None, :] < nb[:, None]
u, v, cw, dist, f = S[..., 0], S[..., 1], S[..., 2], S[..., 3], S[..., 4]
vis = ok & (cw > 1) & (np.abs(u) < 1) & (np.abs(v) < 1) & ((1 - f) * dist < 8)
dvis = np.where(vis, dist, np.inf)
j = dvis.argmin(1)
t_dist = dvis.min(1)
t_u = u[np.arange(N), j]
has = np.isfinite(t_dist) & (t_dist < 400) & (np.abs(t_u) > 0.03)
ep = d.episode.values
test = ep == ep.max()
idx = np.where(has)[0]
print(f"frames {N}, with a visible enemy < 400 m off-centre {len(idx)}, test episode {ep.max()}")


def block(i, o, g):
    return [nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.GroupNorm(g, o), nn.SiLU()]


def map_net():
    net = nn.Sequential(*block(3, 16, 2), *block(16, 32, 4), *block(32, 64, 8), *block(64, 128, 16), nn.Conv2d(128, 1, 1))
    net.load_state_dict(torch.load(MAP, map_location="cpu"))
    return net.to(dev).eval(), lambda z: torch.sigmoid(z).flatten(1), lambda X: X / 255.0


def run_cnn(path):
    net = nn.Sequential(*block(3, 16, 2), *block(16, 32, 4), *block(32, 64, 8), *block(64, 128, 16),
                        *block(128, 128, 16), *block(128, 128, 16), *block(128, 128, 16), nn.Flatten())
    if path:
        sd = {n: p.detach() for n, p in torch.jit.load(path, map_location="cpu").named_parameters()}
        own = net.state_dict()
        for k in own:
            own[k] = sd["vision_encoder.cnn." + k]
        net.load_state_dict(own)
    return net.to(dev).eval(), lambda z: z, lambda X: X * (2 / 255.0) - 1


def encode(spec):
    net, post, pre = spec
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), 512):
            k = idx[s : s + 512]
            X = torch.from_numpy(np.ascontiguousarray(fr[k, 40:])).to(dev).view(-1, 3, H, W).float()
            out.append(post(net(pre(X))).cpu())
    return torch.cat(out).to(dev)


def auc(score, target):
    r = pd.Series(score).rank().values
    n1 = target.sum()
    return (r[target].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(target) - n1))


def evaluate(z, tr, te, s_np, rho, epochs=40, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    z = (z - z[tr].mean(0)) / (z[tr].std(0) + 1e-6)
    s = torch.from_numpy(s_np).to(dev)
    lin = nn.Linear(z.shape[1], 1).to(dev)
    opt = torch.optim.Adam(lin.parameters(), 2e-3)
    noise = SIGMA * np.sqrt(1 / rho**2 - 1)
    tri = np.where(tr)[0]
    for _ in range(epochs):
        p = rng.permutation(tri)
        for i in range(0, len(p), 256):
            k = p[i : i + 256]
            mu = lin(z[k])[:, 0]
            a = (mu + SIGMA * torch.randn_like(mu)).detach()
            adv = -0.5 * (a - s[k]) ** 2 + noise * torch.randn_like(a)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            loss = (adv * (a - mu) ** 2 / (2 * SIGMA**2)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        good = lin(z)[:, 0].sign().cpu().numpy() == s_np
    dd = t_dist[idx]
    return [float(good[te & (dd >= lo) & (dd < hi)].mean()) for lo, hi in BUCKETS]


def supervised(z, tr, te, s_np):
    zz = (z - z[tr].mean(0)) / (z[tr].std(0) + 1e-6)
    lin = nn.Linear(z.shape[1], 1).to(dev)
    opt = torch.optim.Adam(lin.parameters(), 3e-3, weight_decay=1e-4)
    t = torch.from_numpy((s_np > 0).astype(np.float32)).to(dev)
    trt = torch.from_numpy(tr).to(dev)
    for _ in range(800):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(lin(zz[trt])[:, 0], t[trt]).backward()
        opt.step()
    sc = lin(zz)[:, 0].detach().cpu().numpy()
    dd = t_dist[idx]
    return [auc(sc[te & (dd >= lo) & (dd < hi)], (s_np > 0)[te & (dd >= lo) & (dd < hi)]) for lo, hi in BUCKETS]


if __name__ == "__main__":
    tr, te = ~test[idx], test[idx]
    s_np = np.sign(t_u[idx]).astype(np.float32)
    dd = t_dist[idx]
    print("test frames per bucket", [int((te & (dd >= lo) & (dd < hi)).sum()) for lo, hi in BUCKETS], flush=True)
    inputs = {"supervised map 8x16 (128)": map_net(), "run PG CNN (flat)": run_cnn(sys.argv[1]), "untrained CNN (flat)": run_cnn(None)}
    rows = []
    for name, spec in inputs.items():
        torch.manual_seed(0)
        z = encode(spec)
        a = supervised(z, tr, te, s_np)
        print(f"{name:28s} supervised side AUC " + "  ".join(f"{x:.3f}" for x in a), flush=True)
        for rho in (0.9999, 0.05, 0.02):
            for seed in (0, 1):
                r = evaluate(z, tr, te, s_np, rho, seed=seed)
                rows.append(dict(input=name, rho=rho, seed=seed, **{f"{lo}-{hi}": round(x, 3) for (lo, hi), x in zip(BUCKETS, r)}))
                print(f"{name:28s} PG rho {rho:<6} seed {seed}  side accuracy " + "  ".join(f"{x:.3f}" for x in r), flush=True)
    pd.DataFrame(rows).to_csv("outputs/train_557_ppo_liquid/probes/seen_vs_stop/bench_view_map_injection.csv", index=False)
