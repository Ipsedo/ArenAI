"""Turret learning bench: does an agent learn to turn, finish its lay and keep its shells, per reward x gun command?

Usage: turret_bench.py [--commands rate,heading] [--rewards today,kill,armed,economy,dealt,bell] [--seeds 5]
                       [--updates 150] [--workers 4] [--oracle] [--out result.json]
No images, no terrain: one target at a time, the game's turret rate (180 deg/s, cubic response, 10 Hz decisions),
the game's shell economy (10 shells, +2 per hit, cap 30), hit probability = 571 save_48's measured hit / shell by
distance x |yaw| (shots on the nearest), shell flight d / 250 m/s, 3 hits kill, a new target at a random bearing and
distance (30-250 m) after a kill, bearing drift 0.5 deg per decision. Observation: in view (|yaw| < 40 deg) the yaw
error with noise 1.6 deg (< 150 m) or 6 deg, else the side only, right 75 % of the time; distance, shells, in-view flag.
Agent: PPO (gamma 0.998, lambda 0.95, clip 0.2, tanh Gaussian gun, Bernoulli fire masked when dry), MLP 64-64.
Commands: rate = the gun turns 18 deg a^3 per decision; heading = a jump of 180 deg a^3 held as a lead, executed at
the turret rate. Rewards (each replaces the others): today (hit +0.45, kill +1), kill (+1), armed (0.1 per armed
decision), economy (hits - fired / 2), dealt (hit +0.45), bell (574: R(d) per landed shell, d = distance x tan|yaw|,
+ kill), simbell_W (W x R(miss) of a virtual shell every decision + R(d) per landed
shell + kill; simbell_nokill_W without kill), bellpot (bell + 3 x (gamma phi' - phi), phi = exp(-miss^2 / 8)). Evaluation (deterministic, 64 episodes): off-field target reached within 5 deg in 3 s, armed decisions
within 1 deg, hit / shell, hits per episode, emptied by 10 s. --oracle evaluates a perfect servo (known answer).
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

DIST_EDGES = np.array([0, 60, 100, 150, 250.01])
YAW_EDGES = np.array([0, 1, 2, 3, 5, 10, 30, 181])
HIT = np.array([[0.74, 0.73, 0.65, 0.67, 0.51, 0.35, 0.35],
                [0.69, 0.59, 0.54, 0.42, 0.30, 0.19, 0.28],
                [0.47, 0.34, 0.17, 0.21, 0.10, 0.07, 0.10],
                [0.18, 0.21, 0.21, 0.21, 0.03, 0.00, 0.00]])
TURRET_STEP = 18.0
EP_LEN, N_ENV, ROLL = 300, 128, 64
GAMMA, LAM = 0.998, 0.95


def hit_prob(d, yaw):
    b = np.clip(np.digitize(d, DIST_EDGES) - 1, 0, 3)
    y = np.clip(np.digitize(np.abs(yaw), YAW_EDGES) - 1, 0, 6)
    return HIT[b, y]


def bell(d):
    return np.exp(-d ** 2 / 8.0) - 0.1 * (1 - np.exp(-d ** 2 / 450.0))


class Env:
    def __init__(self, n, command, reward, rng):
        self.n, self.command, self.reward, self.rng = n, command, reward, rng
        self.reset(np.ones(n, dtype=bool))

    def new_target(self, m):
        k = m.sum()
        self.yaw[m] = self.rng.uniform(-180, 180, k)
        self.dist[m] = self.rng.uniform(30, 250, k)
        self.health[m] = 3
        self.spawn_t[m] = self.t[m]

    def reset(self, m):
        if not hasattr(self, "yaw"):
            self.yaw, self.dist = np.zeros(self.n), np.zeros(self.n)
            self.health, self.shells = np.zeros(self.n, int), np.zeros(self.n, int)
            self.t, self.lead, self.spawn_t = np.zeros(self.n, int), np.zeros(self.n), np.zeros(self.n, int)
            self.pending = np.zeros((self.n, 12))
            self.pending_pass = np.zeros((self.n, 12))
            self.pending_n = np.zeros((self.n, 12))
        self.t[m] = 0
        self.phi = getattr(self, "phi", np.zeros(self.n))
        self.phi[m] = 0
        self.shells[m] = 10
        self.lead[m] = 0
        self.pending[m] = 0
        self.pending_pass[m] = 0
        self.pending_n[m] = 0
        self.new_target(m)

    def obs(self):
        inview = np.abs(self.yaw) < 40
        noise = np.where(self.dist < 150, 1.6, 6.0)
        seen = np.where(inview, self.yaw + self.rng.normal(0, 1, self.n) * noise, 0.0)
        side = np.where(self.rng.uniform(size=self.n) < 0.75, np.sign(self.yaw), -np.sign(self.yaw))
        side = np.where(inview, 0.0, side)
        return np.stack([seen / 40, side, inview.astype(float), self.dist / 250, self.shells / 30,
                         np.abs(self.lead) / 180], 1).astype(np.float32)

    def step(self, a, fire):
        armed = self.shells > 0
        if self.command == "rate":
            turn = TURRET_STEP * a ** 3
        else:
            # each decision adds a jump to the lead, executed at the turret rate
            self.lead = np.clip(self.lead + 180 * a ** 3, -180, 180)
            turn = np.clip(self.lead, -TURRET_STEP, TURRET_STEP)
            self.lead = self.lead - turn
        # aim error moves by the gun turn and by the target drift
        self.yaw = (self.yaw - turn + self.rng.normal(0, 0.5, self.n) + 180) % 360 - 180

        fired = fire & armed
        p = hit_prob(self.dist, self.yaw)
        hit_now = fired & (self.rng.uniform(size=self.n) < p)
        delay = np.clip((self.dist / 250 / 0.1).astype(int), 0, 11)
        idx = np.arange(self.n)
        self.pending[idx[fired], delay[fired]] += hit_now[fired]
        self.pending_n[idx[fired], delay[fired]] += 1
        self.pending_pass[idx[fired], delay[fired]] += bell(self.dist[fired] * np.tan(np.radians(np.minimum(np.abs(self.yaw[fired]), 89))))
        self.shells = self.shells - fired

        hits = self.pending[:, 0].copy()
        landed = self.pending_n[:, 0].copy()
        passed = self.pending_pass[:, 0].copy()
        for arr in (self.pending, self.pending_n, self.pending_pass):
            arr[:, :-1] = arr[:, 1:]
            arr[:, -1] = 0
        self.shells = np.minimum(self.shells + 2 * hits.astype(int), 30)
        self.health = self.health - hits.astype(int)
        kill = self.health <= 0

        miss = self.dist * np.tan(np.radians(np.minimum(np.abs(self.yaw), 89)))
        phi = np.exp(-miss ** 2 / 8.0)
        if self.reward.startswith("simbell"):
            # a virtual shell every decision weighted w, a fired one weighted 1
            w = float(self.reward.split("_")[-1])
            r = w * bell(miss) + passed + (0 if "nokill" in self.reward else kill)
        elif self.reward == "bellpot":
            # 574: bell + potential shaping 3 (gamma phi' - phi), phi = aim quality
            r = passed + kill + 3 * (GAMMA * phi - self.phi)
        else:
            r = {"today": 0.45 * hits + kill, "kill": kill.astype(float), "armed": 0.1 * armed,
                 "economy": hits - 0.5 * fired, "dealt": 0.45 * hits, "bell": passed + kill}[self.reward]
        self.phi = phi
        if kill.any():
            self.new_target(kill)
        self.t += 1
        done = self.t >= EP_LEN
        info = {"armed": armed, "fired": fired, "hits": hits, "landed": landed}
        return r.astype(np.float32), done, info


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.mu, self.log_sigma = nn.Linear(64, 1), nn.Parameter(torch.full((1,), math.log(0.3)))
        self.fire, self.value = nn.Linear(64, 1), nn.Linear(64, 1)

    def dist(self, o):
        h = self.body(o)
        return self.mu(h).squeeze(-1), self.log_sigma.exp().expand(o.shape[0]), self.fire(h).squeeze(-1), self.value(h).squeeze(-1)


def logp(mu, sigma, u, flog, f, armed):
    lp = -0.5 * ((u - mu) / sigma) ** 2 - sigma.log() - 0.5 * math.log(2 * math.pi) - torch.log(1 - torch.tanh(u) ** 2 + 1e-6)
    lpf = torch.where(f > 0.5, torch.nn.functional.logsigmoid(flog), torch.nn.functional.logsigmoid(-flog))
    return lp + lpf * armed


def train(command, reward, seed, updates):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = Env(N_ENV, command, reward, rng)
    agent = Agent()
    opt = torch.optim.Adam(agent.parameters(), lr=3e-4)
    ret_sd = 1.0
    o = torch.tensor(env.obs())
    for _ in range(updates):
        buf = {k: [] for k in ("o", "u", "f", "armed", "lp", "v", "r", "done")}
        for _ in range(ROLL):
            with torch.no_grad():
                mu, sg, fl, v = agent.dist(o)
                u = mu + sg * torch.randn_like(mu)
                f = (torch.rand_like(fl) < torch.sigmoid(fl)).float()
                armed = torch.tensor(env.shells > 0, dtype=torch.float32)
                f = f * armed
                lp = logp(mu, sg, u, fl, f, armed)
            r, done, _ = env.step(torch.tanh(u).numpy(), f.numpy() > 0.5)
            for k, x in zip(buf, (o, u, f, armed, lp, v, torch.tensor(r), torch.tensor(done, dtype=torch.float32))):
                buf[k].append(x)
            if done.any():
                env.reset(done)
            o = torch.tensor(env.obs())
        with torch.no_grad():
            last_v = agent.dist(o)[3]
        B = {k: torch.stack(x) for k, x in buf.items()}
        ret_sd = 0.99 * ret_sd + 0.01 * float(B["r"].std() * 30 + 1e-3)
        rew = B["r"] / ret_sd
        adv = torch.zeros_like(rew)
        gae = torch.zeros(N_ENV)
        for t in reversed(range(ROLL)):
            nv = last_v if t == ROLL - 1 else B["v"][t + 1]
            nd = 1 - B["done"][t]
            delta = rew[t] + GAMMA * nv * nd - B["v"][t]
            gae = delta + GAMMA * LAM * nd * gae
            adv[t] = gae
        target = adv + B["v"]
        flat = {k: v.reshape(-1) if v.dim() == 2 else v.reshape(-1, v.shape[-1]) for k, v in B.items()}
        a_flat, t_flat = adv.reshape(-1), target.reshape(-1)
        a_flat = (a_flat - a_flat.mean()) / (a_flat.std() + 1e-8)
        for _ in range(4):
            perm = torch.randperm(a_flat.numel())
            for i in range(0, a_flat.numel(), 1024):
                j = perm[i:i + 1024]
                mu, sg, fl, v = agent.dist(flat["o"][j])
                lp = logp(mu, sg, flat["u"][j], fl, flat["f"][j], flat["armed"][j])
                ratio = (lp - flat["lp"][j]).exp()
                pl = -torch.min(ratio * a_flat[j], ratio.clamp(0.8, 1.2) * a_flat[j]).mean()
                vl = ((v - t_flat[j]) ** 2).mean()
                loss = pl + 0.5 * vl - 0.001 * sg.log().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
    return evaluate(agent, command, seed)


def evaluate(agent, command, seed, oracle=False):
    rng = np.random.default_rng(10_000 + seed)
    env = Env(64, command, "today", rng)
    reached, tried, within1, armed_n, hits, landed, fired = 0, 0, 0, 0, 0, 0, 0
    emptied10 = np.zeros(64, bool)
    off_start = np.abs(env.yaw) > 40
    for t in range(EP_LEN):
        o = torch.tensor(env.obs())
        if oracle:
            # rate: servo on the error; heading: one jump of the remaining error not yet in the lead
            rest = env.yaw if command == "rate" else env.yaw - env.lead
            a = np.cbrt(np.clip(rest / (TURRET_STEP if command == "rate" else 180), -1, 1))
            fire = np.abs(env.yaw) < 1
        else:
            with torch.no_grad():
                mu, _, fl, _ = agent.dist(o)
            a, fire = torch.tanh(mu).numpy(), (fl > 0).numpy()
        armed = env.shells > 0
        within1 += (armed & (np.abs(env.yaw) < 1)).sum()
        armed_n += armed.sum()
        _, _, info = env.step(a, fire)
        hits += info["hits"].sum()
        landed += info["landed"].sum()
        fired += info["fired"].sum()
        if t == 29:
            reached += ((np.abs(env.yaw) < 5) & off_start).sum()
            tried += off_start.sum()
        if t == 99:
            emptied10 = env.shells == 0
    return {"turned_3s": reached / max(tried, 1), "within_1deg": within1 / max(armed_n, 1),
            "hit_per_shell": hits / max(landed, 1), "hits_per_episode": hits / 64,
            "emptied_10s": float(emptied10.mean()), "fired_per_episode": fired / 64}


def job(args):
    command, reward, seed, updates = args
    return command, reward, seed, train(command, reward, seed, updates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commands", default="rate,heading")
    ap.add_argument("--rewards", default="today,kill,armed,economy,dealt,bell")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--updates", type=int, default=150)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.oracle:
        for c in args.commands.split(","):
            print(c, "oracle", evaluate(None, c, 0, oracle=True))
        return
    jobs = [(c, r, s, args.updates) for c in args.commands.split(",") for r in args.rewards.split(",")
            for s in range(args.seeds)]
    res = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for c, r, s, m in ex.map(job, jobs):
            res.setdefault(f"{c} {r}", []).append(m)
    keys = ["turned_3s", "within_1deg", "hit_per_shell", "hits_per_episode", "emptied_10s"]
    print(f"{'command reward':<18} " + " ".join(f"{k:>18}" for k in keys))
    for name, ms in res.items():
        cells = [f"{np.mean([m[k] for m in ms]):.3f} ± {np.std([m[k] for m in ms]) / np.sqrt(len(ms)):.3f}" for k in keys]
        print(f"{name:<18} " + " ".join(f"{c:>18}" for c in cells))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
