"""Far-aim reading of probe exports: per target-distance bucket, aligned time and shot outcome.

Usage: far_aim_reading.py <name>=<export prefix> [...]
Prefix = <run>/probes/save_K_side<S>[_suffix] (reads <prefix>.csv and <prefix>_shots.csv).
"""
import csv
import statistics as st
import sys

from shot_export import shot_rows

BUCKETS = [(0, 60), (60, 100), (100, 150), (150, 250), (250, 1e9)]
ALIGNED_DEG = 5.0
MIN_STEP = 10


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter=";"))


def bucket(d):
    for lo, hi in BUCKETS:
        if lo <= d < hi:
            return (lo, hi)
    return None


def per_episode(values):
    # values: {episode: (num, den)} -> mean over pooled, sd over episodes
    num = sum(n for n, _ in values.values())
    den = sum(d for _, d in values.values())
    eps = [n / d for n, d in values.values() if d > 0]
    sd = st.pstdev(eps) if len(eps) > 1 else float("nan")
    return (num / den if den else float("nan")), sd, len(eps), den


def read(prefix):
    dec = rows(prefix + ".csv")
    shots = shot_rows(prefix + "_shots.csv")
    out = {}
    for b in BUCKETS:
        armed = {}
        for r in dec:
            if int(r["step"]) < MIN_STEP or float(r["can_fire"]) < 0.5 or float(r["shells"]) <= 0:
                continue
            d = float(r["best_distance"])
            if d < 0 or bucket(d) != b:
                continue
            e = armed.setdefault(r["episode"], [0, 0])
            e[0] += float(r["best_angle"]) < ALIGNED_DEG
            e[1] += 1
        fired = {}
        hits = {}
        angles = []
        for s in shots:
            d = float(s["fire_best_distance"])
            if d < 0 or bucket(d) != b:
                continue
            f = fired.setdefault(s["episode"], [0, 0])
            f[0] += 1
            h = hits.setdefault(s["episode"], [0.0, 0])
            h[0] += float(s["hit"])
            h[1] += 1
            angles.append(float(s["fire_best_angle"]))
        out[b] = {
            "aligned": per_episode({k: tuple(v) for k, v in armed.items()}),
            "shots": sum(v[0] for v in fired.values()),
            "hit": per_episode({k: tuple(v) for k, v in hits.items()}),
            "angle_med": st.median(angles) if angles else float("nan"),
        }
    total = sum(o["shots"] for o in out.values())
    for o in out.values():
        o["share"] = o["shots"] / total if total else float("nan")
    return out


def main():
    data = {}
    for arg in sys.argv[1:]:
        name, prefix = arg.split("=", 1)
        data[name] = read(prefix)
    print("bucket (m)  name            armed<5° (sd)      shots  share  hit/shell (sd)     med angle at fire")
    for b in BUCKETS:
        label = f"{b[0]}-{'' if b[1] > 1e8 else int(b[1])}"
        for name, out in data.items():
            o = out[b]
            a, asd, _, an = o["aligned"]
            h, hsd, _, _ = o["hit"]
            print(f"{label:<11} {name:<15} {a:.3f} ({asd:.3f}) n={an:<6} {o['shots']:>5}  {o['share']:.2f}  "
                  f"{h:.3f} ({hsd:.3f})    {o['angle_med']:.1f}°")


if __name__ == "__main__":
    main()
