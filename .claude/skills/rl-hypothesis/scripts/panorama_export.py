"""Reader of the probe `--panoramas` export, and per-bearing-column enemy labels.

Record: float32 header, then uint8 [3, 64, 1024] panorama (gun frame, column W/2 - yaw * W / 360).
Header v1 (6): episode, step, tank, nearest m, its yaw (gun frame) deg, gun yaw (chassis) deg.
Header v2 (7 + 3 N): v1, gun heading (world) deg, then per tank: alive, canon x, canon z (m).
"""

import numpy as np

C, H, W = 3, 64, 1024
IMAGE = C * H * W


def record_type(path):
    size = np.memmap(path, dtype=np.uint8, mode="r").size
    for n in range(1, 129):
        header = 7 + 3 * n
        if size % (4 * header + IMAGE) == 0:
            first = np.fromfile(path, dtype="<f4", count=header)
            if first[2] < n and set(np.unique(first[7::3])) <= {0.0, 1.0}:
                return np.dtype([("h", "<f4", (header,)), ("p", "u1", (IMAGE,))]), n
    if size % (24 + IMAGE) == 0:
        return np.dtype([("h", "<f4", (6,)), ("p", "u1", (IMAGE,))]), 0
    raise ValueError(f"{path}: size {size} matches no panorama record")


def load(path):
    rec, n = record_type(path)
    return np.memmap(path, dtype=rec, mode="r"), n


def enemy_bearings(h, n, sign):
    """[R, n] yaw deg in the gun frame and distance m of every other tank, nan when dead or self."""
    own = h[:, 2].astype(int)
    alive = h[:, 7::3][:, :n] > 0.5
    x, z = h[:, 8::3][:, :n], h[:, 9::3][:, :n]
    rows = np.arange(len(h))
    dx, dz = x - x[rows, own][:, None], z - z[rows, own][:, None]
    yaw = sign * (np.degrees(np.arctan2(dx, dz)) - h[:, 6:7])
    yaw = (yaw + 180) % 360 - 180
    dist = np.hypot(dx, dz)
    dead = ~alive
    dead[rows, own] = True
    yaw[dead], dist[dead] = np.nan, np.nan
    return yaw, dist


def bearing_sign(h, n):
    """Sign that matches the exported yaw of the nearest enemy; returns (sign, median abs error deg)."""
    use = h[:, 3] > 0
    errors = {}
    for sign in (1, -1):
        yaw, dist = enemy_bearings(h[use], n, sign)
        j = np.nanargmin(dist, axis=1)
        e = (yaw[np.arange(len(j)), j] - h[use, 4] + 180) % 360 - 180
        errors[sign] = float(np.median(np.abs(e)))
    best = min(errors, key=errors.get)
    return best, errors[best]


def column_of(yaw, columns):
    """Encoder column (of `columns` over 360 deg) holding a bearing in the gun frame."""
    px = W / 2 - yaw * W / 360
    return np.rint(px / (W / columns)).astype(int) % columns
