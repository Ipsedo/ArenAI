"""Bench: does a chassis-fixed panorama let a weak policy-gradient signal teach the encoder the side of an off-field enemy?

Usage: bench_panorama_frame.py <panoramas.bin> <out.csv> [--decisions N] [--rhos 1,0.05,0.015] [--seeds 2] [--time_slice]

Data: probe `--panoramas` export (header episode, step, tank, nearest distance m, its yaw in the gun frame deg,
gun yaw in the chassis frame deg; then uint8 [3, 64, 1024]). The canon-frame panorama is the export itself; the
chassis-fixed one is the same image rolled by the gun yaw (level 360° views ⟹ exact up to one column).
Task (one-step bandit, as banc_bandit 2026-11-26): s = sign(yaw of nearest), a = μ + σξ, r = −½(a − s)²; the
advantage is A = ρ·ξs + √(1−ρ²)·noise, so corr(A, ξ·s) = ρ (measured and reported); ρ 1 = exact gesture signal. Encoder = the agent's
PanoramaEncoder (4 circular stride-2 blocks, GroupNorm, SiLU, height fold, 256 values) learned from scratch; head =
MLP on [encoding, cos ψ, sin ψ] in both frames, so only the image frame differs.
Metric: accuracy of sign(μ) at each quarter of training, on a 2 000-panorama train subset and on held-out episodes, out of field (|yaw| ≥ 40°), by distance 0-60 / 60-100 / 100-200 m.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W, C = 64, 1024, 3
HEADER = 6
REC = np.dtype([("h", "<f4", (HEADER,)), ("p", "u1", (C * H * W,))])
BANDS = [(0, 60), (60, 100), (100, 200)]
SIGMA = 0.5


class PanoramaEncoder(nn.Module):
    def __init__(self, channels=((3, 16), (16, 32), (32, 64), (64, 64)), groups=(2, 4, 8, 8), out_c=4):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(i, o, 3, stride=2, bias=False) for i, o in channels)
        self.norms = nn.ModuleList(nn.GroupNorm(g, o) for g, (_, o) in zip(groups, channels))
        rows = H
        for _ in channels:
            rows = (rows - 1) // 2 + 1
        self.fold = nn.Conv2d(channels[-1][1], out_c, (rows, 1))

    def forward(self, x):
        x = x.float() * (2 / 255) - 1
        for conv, norm in zip(self.convs, self.norms):
            x = F.pad(x, (1, 1, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, 1, 1))
            x = F.silu(norm(conv(x)))
        return F.silu(self.fold(x)).flatten(1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = PanoramaEncoder()
        self.head = nn.Sequential(nn.Linear(256 + 2, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, pano, psi):
        return self.head(torch.cat([self.encoder(pano), torch.cos(psi)[:, None], torch.sin(psi)[:, None]], 1))[:, 0]


def roll_sign(data, shift_cols):
    """Gun-yaw roll sign that makes successive chassis-frame panoramas of a tank most alike."""
    h = pd.DataFrame(data["h"][:, :3], columns=["episode", "step", "tank"])
    h["i"] = np.arange(len(h))
    h = h.sort_values(["episode", "tank", "step"])
    pairs = [(a, b) for (a, b, same) in zip(h.i.values[:-1], h.i.values[1:],
                                            (h.episode.values[:-1] == h.episode.values[1:])
                                            & (h.tank.values[:-1] == h.tank.values[1:])) if same]
    rng = np.random.default_rng(0)
    pairs = [pairs[k] for k in rng.choice(len(pairs), min(400, len(pairs)), replace=False)]
    score = {}
    for sign in (1, -1):
        d = 0.0
        for a, b in pairs:
            pa = np.roll(data["p"][a].reshape(C, H, W), sign * shift_cols[a], axis=2).astype(np.int16)
            pb = np.roll(data["p"][b].reshape(C, H, W), sign * shift_cols[b], axis=2).astype(np.int16)
            d += np.abs(pa - pb).mean()
        score[sign] = d / len(pairs)
    raw = np.mean([np.abs(data["p"][a].astype(np.int16) - data["p"][b].astype(np.int16)).mean() for a, b in pairs])
    print(f"successive-panorama L1: canon frame {raw:.2f}, chassis +ψ {score[1]:.2f}, chassis −ψ {score[-1]:.2f}")
    return min(score, key=score.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panoramas")
    ap.add_argument("out")
    ap.add_argument("--decisions", type=int, default=834_000)
    ap.add_argument("--rhos", default="1,0.05,0.015")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--time_slice", action="store_true", help="time 200 updates and exit")
    args = ap.parse_args()
    dev = "cuda"

    data = np.memmap(args.panoramas, dtype=REC, mode="r")
    hdr = pd.DataFrame(np.asarray(data["h"]), columns=["episode", "step", "tank", "distance", "yaw", "psi"])
    shift = np.rint(hdr.psi.values / 360 * W).astype(int)
    sign = roll_sign(data, shift)

    use = (hdr.distance > 0) & (hdr.distance < 200) & (hdr.yaw.abs() >= 40)
    test_ep = hdr.episode >= hdr.episode.max() - 1
    train_i = np.flatnonzero(use & ~test_ep)
    test_i = np.flatnonzero(use & test_ep)
    print(f"records {len(hdr)}, off-field < 200 m: train {len(train_i)}, test {len(test_i)}; roll sign {sign:+d}")

    pano = torch.from_numpy(np.array(data["p"]).reshape(-1, C, H, W))
    psi = torch.tensor(np.radians(hdr.psi.values), dtype=torch.float32)
    side = torch.tensor(np.sign(hdr.yaw.values), dtype=torch.float32)
    shift_t = torch.tensor(sign * shift)
    print(f"bands test n: " + ", ".join(f"{lo}-{hi} {((hdr.distance.values[test_i] >= lo) & (hdr.distance.values[test_i] < hi)).sum()}" for lo, hi in BANDS))

    def batch(idx, frame):
        p = pano[idx].to(dev, non_blocking=True)
        if frame == "chassis":
            cols = (torch.arange(W, device=dev)[None] - shift_t[idx].to(dev)[:, None]) % W
            p = p.gather(3, cols[:, None, None, :].expand(-1, C, H, -1))
        return p, psi[idx].to(dev), side[idx].to(dev)

    rows = []
    for frame in ("canon", "chassis"):
        for rho in [float(r) for r in args.rhos.split(",")]:
            for seed in range(args.seeds):
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                pol = Policy().to(dev)
                opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
                steps = 200 if args.time_slice else args.decisions // args.batch
                corr_num = []
                train_eval = rng.choice(train_i, 2000, replace=False)
                dist = hdr.distance.values[test_i]
                t0 = time.time()

                def evaluate(done):
                    with torch.no_grad():
                        acc_of = lambda idx: (torch.cat([pol(*batch(idx[k:k + 512], frame)[:2]).cpu().sign()
                                                         for k in range(0, len(idx), 512)]) == side[idx]).numpy()
                        right, train_right = acc_of(test_i), acc_of(train_eval)
                    row = dict(frame=frame, rho=rho, seed=seed, decisions=done * args.batch,
                               rho_measured=float(np.mean(corr_num)), minutes=(time.time() - t0) / 60,
                               train_acc=train_right.mean())
                    for lo, hi in BANDS:
                        m = (dist >= lo) & (dist < hi)
                        row[f"acc_{lo}_{hi}"] = right[m].mean()
                    print(row, flush=True)
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(args.out, sep=";", index=False)

                for k in range(1, steps + 1):
                    p, ps, s = batch(rng.choice(train_i, args.batch), frame)
                    mu = pol(p, ps)
                    xi = torch.randn_like(mu)
                    with torch.no_grad():
                        # A = ρ·(right gesture ξ·s) + noise: corr(A, ξ·s) = ρ by construction
                        good = xi * s
                        adv = rho * good + np.sqrt(max(1 - rho ** 2, 0)) * torch.randn_like(good)
                        corr_num.append(torch.corrcoef(torch.stack([adv, good]))[0, 1].item())
                    loss = -(adv * (xi / SIGMA) * mu).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if not args.time_slice and k % (steps // 4) == 0:
                        evaluate(k)
                if args.time_slice:
                    dt = time.time() - t0
                    print(f"{frame} 200 updates × {args.batch}: {dt:.1f} s ⟹ full run {dt / 200 * args.decisions / args.batch / 60:.1f} min")

if __name__ == "__main__":
    main()
