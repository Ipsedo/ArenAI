"""Can the actor's vision encoder, as built, carry the fine aim error when it is trained for it? Does resolution count?

Usage: fine_error_supervised.py <probe prefix> [--epochs N] [--folds K] [--fraction F] [--arms same,spatial,crop,...]
Needs <prefix>.csv, <prefix>.features and <prefix>.frames (probe --features --frames: 10-float header then the
3 x 128 x 256 uint8 frame the agent sees). Population: step >= 10, nearest living enemy within 5 deg in yaw and
in pitch of the gun axis (as fine_error_readout.py, without the sight test).
Arms, all out-of-fold by tank-episode on the same rows, target = signed yaw and pitch error (deg):
  same     : the actor's CNN architecture (7 stride-2 convolutions, 128 x 1 x 2 output) + linear, from scratch
  spatial  : control keeping an 8 x 16 map (4 stride-2 convolutions) + MLP, from scratch — is it in the frame at all
  crop     : positive control, the 96 x 96 centre of the frame at full resolution (rows 16-112, columns 80-176:
             the +-5 deg window is about +-32 px zoomed) + small CNN, from scratch — are label and frame aligned
  <arm>_half : the same network on the frame averaged over 2 x 2 pixel blocks and repeated back to 128 x 256
             (same framing, same network, half the pixels per side) — the resolution test
  features : ridge on the trained actor's main-view encoding and head inputs (the readout of fine_error_readout.py)
Mirror augmentation (frame flipped, yaw negated); test predictions taken at the best epoch of an inner validation
split by tank-episode. --fraction keeps that share of the training tank-episodes (learning curve).
Rule written before the first run, yaw RMSE at 60-150 m: same <= 0.6 deg => the architecture can, the learning
signal never shaped it; same >= 1.2 deg and spatial <= 0.6 deg => the encoder as built cannot (from this many
frames); both >= 1.2 deg => the frame or the label does not carry it, instrument undecided.
Resolution rule, written before the half-resolution run: <arm>_half RMSE >= 1.25 x <arm> RMSE on a reader that
reads <= 1.2 deg => pixels are on the steep part, resolution is a lever; within 10 % => it is not.
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fine_error_readout import NH, ridge_oof, score  # noqa: E402

BANDS = ((0, 60), (60, 100), (100, 150), (60, 150), (0, 250))
WINDOW = 5.0
SHAPE = (3, 128, 256)
RECORD = np.dtype([("header", "<f4", 10), ("frame", "u1", SHAPE)])


def block(i, o, groups):
    return [nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.GroupNorm(groups, o), nn.SiLU()]


def same_architecture():
    channels, groups = (3, 16, 32, 64, 128, 128, 128, 128), (2, 4, 8, 16, 16, 16, 16)
    layers = [m for i in range(7) for m in block(channels[i], channels[i + 1], groups[i])]
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(256, 2))


def spatial_control():
    layers = [m for i, o, g in ((3, 16, 2), (16, 32, 4), (32, 64, 8), (64, 128, 16)) for m in block(i, o, g)]
    return nn.Sequential(*layers, nn.Conv2d(128, 8, 1), nn.SiLU(), nn.Flatten(), nn.Linear(8 * 8 * 16, 128), nn.SiLU(), nn.Linear(128, 2))


class Centre(nn.Module):
    def forward(self, x):
        return x[:, :, 16:112, 80:176]


class HalfResolution(nn.Module):
    def forward(self, x):
        return nn.functional.interpolate(nn.functional.avg_pool2d(x, 2), scale_factor=2, mode="nearest")


def centre_crop():
    layers = [nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.GroupNorm(2, 16), nn.SiLU()]
    layers += [m for i, o, g in ((16, 32, 4), (32, 64, 8), (64, 64, 8)) for m in block(i, o, g)]
    return nn.Sequential(Centre(), *layers, nn.Conv2d(64, 8, 1), nn.SiLU(), nn.Flatten(), nn.Linear(8 * 12 * 12, 128), nn.SiLU(), nn.Linear(128, 2))


def half(make):
    return lambda: nn.Sequential(HalfResolution(), make())


ARMS = {"same": same_architecture, "spatial": spatial_control, "crop": centre_crop}
ARMS |= {f"{name}_half": half(make) for name, make in list(ARMS.items())}


def normalised(frames, device):
    return frames.to(device).float().mul_(2.0 / 255.0).add_(-1.0)


def predict(model, frames, rows, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(normalised(frames[rows[i : i + 512]], device)) for i in range(0, len(rows), 512)])


def train(make, frames, target, tr, va, te, epochs, seed, device):
    torch.manual_seed(seed)
    model = make().to(device)
    mean, sd = target[tr].mean(0), target[tr].std(0)
    y = ((target - mean) / sd).to(device)
    mean, sd = mean.to(device), sd.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * (len(tr) // 128 + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=steps)
    mirror = torch.tensor([-1.0, 1.0], device=device)
    best, kept = np.inf, None
    for _ in range(epochs):
        model.train()
        for batch in tr[torch.randperm(len(tr))].split(128):
            x, t = normalised(frames[batch], device), y[batch]
            flip = torch.rand(len(batch), device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            t = torch.where(flip[:, None], t * mirror, t)
            loss = nn.functional.mse_loss(model(x), t)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        error = ((predict(model, frames, va, device) - y[va]) ** 2).mean().item()
        if error < best:
            best, kept = error, predict(model, frames, te, device) * sd + mean
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--arms", default="same,spatial,crop")
    args = ap.parse_args()
    start = time.time()

    d = pd.read_csv(args.prefix + ".csv", sep=";")
    feat = np.fromfile(args.prefix + ".features", dtype=np.float32)
    feat = feat.reshape(len(d), feat.size // len(d))[:, 3:]
    records = np.memmap(args.prefix + ".frames", dtype=RECORD, mode="r")
    head = pd.DataFrame(np.asarray(records["header"][:, :3]).astype(int), columns=["episode", "step", "tank"])
    head["record"] = np.arange(len(head))
    d["row"] = np.arange(len(d))
    m = d.merge(head, on=["episode", "step", "tank"])
    m = m[(m.step >= 10) & (m.yaw.abs() < WINDOW) & (m.pitch.abs() < WINDOW)].reset_index(drop=True)
    groups = (m.episode.values * 1000 + m.tank.values).astype(int)
    target_np = m[["yaw", "pitch"]].values.astype(np.float32)
    device = torch.device("cuda")
    frames = torch.from_numpy(np.ascontiguousarray(records["frame"][m.record.values]))
    target = torch.from_numpy(target_np)
    print(f"##### {args.prefix.rsplit('/', 1)[-1]}: frames {len(records)}, in the population {len(m)}, tank-episodes {len(np.unique(groups))}, "
          f"epochs {args.epochs}, folds {args.folds}, training share {args.fraction:g}, loaded in {time.time() - start:.0f} s", flush=True)

    rng = np.random.default_rng(0)
    ug = np.unique(groups)
    rng.shuffle(ug)
    arms = {name: ARMS[name] for name in args.arms.split(",")}
    names = list(arms)
    pred = {name: np.full_like(target_np, np.nan) for name in arms}
    for f in range(args.folds):
        test = np.isin(groups, ug[f::5])
        rest = ug[~np.isin(ug, ug[f::5])]
        rest = rest[: max(int(len(rest) * args.fraction), 10)]
        val = np.isin(groups, rest[::7])
        fit = np.isin(groups, rest) & ~val
        tr, va, te = (torch.from_numpy(np.where(x)[0]) for x in (fit, val, test))
        for name, make in arms.items():
            t0 = time.time()
            pred[name][test] = train(make, frames, target, tr, va, te, args.epochs, f, device).cpu().numpy()
            rmse = np.sqrt(((pred[name][test] - target_np[test]) ** 2).mean(0))
            print(f"fold {f} {name}: train {int(fit.sum())}, test {int(test.sum())}, yaw / pitch RMSE {rmse[0]:.2f} / {rmse[1]:.2f} deg, {time.time() - t0:.0f} s", flush=True)

    done = ~np.isnan(pred[names[0]][:, 0])
    rows = feat[m.row.values[done]].astype(np.float64)
    for k, t in enumerate(("yaw", "pitch")):
        y = target_np[done, k].astype(np.float64)
        pred[f"main-view {t}"] = ridge_oof(rows[:, NH:], y, groups[done])
        pred[f"head {t}"] = ridge_oof(rows[:, :NH], y, groups[done])
    print("band | n | target | sd deg | " + " | ".join(f"{name} RMSE (R2)" for name in names) + " | trained actor main-view RMSE (R2) | trained actor head inputs RMSE (R2)")
    dist = m.distance.values[done]
    for lo, hi in BANDS:
        band = (dist >= lo) & (dist < hi)
        if band.sum() < 100:
            continue
        for k, t in enumerate(("yaw", "pitch")):
            y = target_np[done][band, k]
            cells = [score(pred[name][done][band, k], y) for name in names]
            cells += [score(pred[f"main-view {t}"][band], y), score(pred[f"head {t}"][band], y)]
            print(f"{lo}-{hi} | {int(band.sum())} | {t} | {y.std():.2f} | " + " | ".join(f"{r:.2f} ({q:.2f})" for r, q in cells))
    print(f"total {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
