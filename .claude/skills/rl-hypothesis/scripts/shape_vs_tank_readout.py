"""Can a decor shape in the centre of the view be told from a tank on target — by the policy, by its features, by the image?

Usage: shape_vs_tank_readout.py <probe prefix> [--epochs 12] [--folds 4] [--seed 0]
Needs <prefix>.csv, <prefix>.features and <prefix>.frames (probe --features --frames).
Two classes of ready decisions, by the image proxy of centre_shape_fire.py:
  shape : no enemy and no wreck within 22.5 deg of the gun, centre of the view covered at 0.10 or more
  tank  : gun within 2 deg of an enemy under 100 m, centre covered at 0.05 or more
AUC of tank against shape, out of fold by episode (episode % folds):
  policy    : the policy's own p_fire
  features  : ridge readout of the main-view encoding (256) and of the input of the action heads (128)
  same      : the policy's main-view architecture trained on the frames with the labels (fine_error_supervised.py)
  crop      : a small network on the central 96 x 96 px
  placebo   : `crop` trained on shuffled labels (must read 0.5)
`same` and `crop` near 1 with `features` under them: the image holds the difference and the policy's encoder does
not extract it. `same` and `crop` at the level of `features`: the image bounds it.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from centre_shape_fire import RECORD, centre_cover
from fine_error_supervised import centre_crop, same_architecture


def auc(y, score):
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    n1 = (y > 0.5).sum()
    return (rank[y > 0.5].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def ridge_scores(x, y, fold, folds, penalty=10.0):
    score = np.zeros(len(y))
    for k in range(folds):
        te = fold == k
        mean, sd = x[~te].mean(0), x[~te].std(0) + 1e-6
        a, b = (x[~te] - mean) / sd, (x[te] - mean) / sd
        t = np.where(y[~te] > 0.5, 1.0, -1.0)
        score[te] = b @ np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ (t - t.mean()))
    return score


def supervised_scores(make, frames, y, fold, folds, epochs, seed, device):
    score = np.zeros(len(y))
    labels = torch.from_numpy(y.astype(np.int64))
    rng = np.random.default_rng(seed)
    for k in range(folds):
        torch.manual_seed(seed + k)
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        model = make().to(device)
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        for _ in range(epochs):
            for batch in torch.from_numpy(rng.permutation(tr)).split(128):
                x = frames[batch].to(device).float().mul_(2.0 / 255.0).add_(-1.0)
                if torch.rand(()) < 0.5:
                    x = x.flip(-1)
                loss = nn.functional.cross_entropy(model(x), labels[batch].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            out = [model(frames[b].to(device).float().mul_(2.0 / 255.0).add_(-1.0)) for b in torch.from_numpy(te).split(512)]
        logits = torch.cat(out)
        score[te] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cols = ["episode", "step", "tank", "best_angle", "best_distance", "can_fire", "p_fire", "wreck_angle"]
    d = pd.read_csv(args.prefix + ".csv", sep=";", usecols=cols)
    feat = np.fromfile(args.prefix + ".features", dtype=np.float32)
    feat = feat.reshape(len(d), feat.size // len(d))
    assert (feat[:, :3].astype(int) == d[["episode", "step", "tank"]].values).all()
    d["row"] = np.arange(len(d))
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    g = d.groupby(["episode", "tank"])
    recent = sum((g.best_angle.shift(k) < 5).fillna(False) for k in (1, 2, 3)) > 0
    ready = d.can_fire > 0.5
    d["cls"] = np.select([ready & (d.best_angle >= 22.5) & (d.wreck_angle >= 22.5) & ~recent,
                          ready & (d.best_angle < 2) & (d.best_distance < 100)], ["shape", "tank"], "other")
    records = np.memmap(args.prefix + ".frames", dtype=RECORD, mode="r")
    head = pd.DataFrame(np.asarray(records["header"][:, :3]).astype(int), columns=["episode", "step", "tank"])
    d = d.merge(head.assign(record=np.arange(len(head))), on=["episode", "step", "tank"])
    pick = d[d.cls != "other"]
    pick = pick.assign(cover=[centre_cover(np.asarray(records["frame"][int(r)])) for r in pick.record.values])
    pick = pick[((pick.cls == "shape") & (pick.cover >= 0.10)) | ((pick.cls == "tank") & (pick.cover >= 0.05))]
    y = (pick.cls == "tank").values.astype(float)
    fold = (pick.episode % args.folds).values
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"##### {args.prefix.rsplit('/', 1)[-1]}: shape {int((y == 0).sum())}, tank {int(y.sum())}, episodes {pick.episode.nunique()},"
          f" folds {args.folds}, epochs {args.epochs}, {device}")
    print(f"  p_fire >= 0.5: tank {(pick.p_fire[y == 1] >= 0.5).mean():.3f}, shape {(pick.p_fire[y == 0] >= 0.5).mean():.3f}")
    print(f"  policy   : AUC {auc(y, pick.p_fire.values):.3f}")
    x = feat[pick.row.values].astype(np.float64)
    heads = ridge_scores(x[:, 3:131], y, fold, args.folds)
    print(f"  features : main-view encoding AUC {auc(y, ridge_scores(x[:, 131:387], y, fold, args.folds)):.3f},"
          f" input of the action heads AUC {auc(y, heads):.3f}")
    frames = torch.from_numpy(np.ascontiguousarray(records["frame"][pick.record.values]))
    scores = {}
    for name, make in (("same", same_architecture), ("crop", centre_crop)):
        scores[name] = supervised_scores(make, frames, y, fold, args.folds, args.epochs, args.seed, device)
        print(f"  {name:<9}: AUC {auc(y, scores[name]):.3f}")
    shuffled = np.random.default_rng(args.seed).permutation(y)
    print(f"  placebo  : AUC {auc(shuffled, supervised_scores(centre_crop, frames, shuffled, fold, args.folds, args.epochs, args.seed, device)):.3f}")
    shapes = pick[y == 0].assign(image=scores["crop"][y == 0], policy=heads[y == 0], sure=lambda f: f.p_fire >= 0.5)
    for column, label in (("policy", "the policy's features"), ("image", "the image reader")):
        quartile = pd.qcut(shapes[column], 4, labels=["least tank-like", "q2", "q3", "most tank-like"])
        print(f"  shapes by quartile of {label}, share p_fire >= 0.5: " + "  ".join(
            f"{k}: {v:.3f}" for k, v in shapes.groupby(quartile, observed=True).sure.mean().items()))
    passed = {name: s[y == 0] > np.quantile(s[y == 1], 0.05) for name, s in (("image", scores["crop"]), ("policy", heads))}
    print(f"  shapes ranked above the 5 % least tank-like tanks: image reader {passed['image'].mean():.3f},"
          f" the policy's head-input readout {passed['policy'].mean():.3f}")
    fired = shapes.sure.values
    print(f"  of the {int(fired.sum())} shape decisions with p_fire >= 0.5, ranked under that threshold (a tank would not be):"
          f" image reader {1 - passed['image'][fired].mean():.3f}, the policy's readout {1 - passed['policy'][fired].mean():.3f}")
    rng, episodes, gaps = np.random.default_rng(args.seed), pick.episode.values, []
    rows = {e: np.flatnonzero(episodes == e) for e in np.unique(episodes)}
    for _ in range(500):
        take = np.concatenate([rows[e] for e in rng.choice(list(rows), len(rows))])
        gaps.append(auc(y[take], scores["crop"][take]) - auc(y[take], heads[take]))
    print(f"  AUC image reader - the policy's head-input readout: {auc(y, scores['crop']) - auc(y, heads):+.3f},"
          f" bootstrap over episodes sd {np.std(gaps):.3f}, share of resamples above 0: {(np.array(gaps) > 0).mean():.2f}")


if __name__ == "__main__":
    main()
