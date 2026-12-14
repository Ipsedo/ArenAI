"""Turret learning bench: does an agent learn to turn, finish its lay and keep its shells, per reward x gun command?

Usage: turret_bench.py [--commands rate,heading] [--rewards today,bell,bellpot,simbell_0.003,...] [--seeds 5]
                       [--updates 400] [--workers 4] [--oracle] [--out result.json]
No images, no terrain. A crowd like the game's: Poisson(9) other tanks within 30-250 m (574 save_11: 8.9 tanks
within 250 m, 29 % of its shots within 2 deg of a tank other than the nearest), random bearings, drift 0.5 deg per
decision, 3 hits kill, a killed tank respawns at a random bearing and distance. The game's turret rate (180 deg/s,
cubic response, 10 Hz decisions), fire cooldown 1/6 s (masked like the game's can_fire), shell economy (10 shells, +2 per hit, cap 30), hit probability = 571 save_48's
measured hit / shell by distance x |yaw|, against the tank closest to the gun line; shell flight d / 250 m/s.
Observation: the in-view tank (|yaw| < 40 deg) closest to the gun line, its yaw error with noise 1.6 deg (< 150 m)
or 6 deg and its distance; none in view: the side of the tank closest to the gun line, right 75 % of the time;
shells, in-view flag, heading lead. Incoming fire as measured on 574 save_11 (hit chance per decision 0.058 for
0-5 s, 0.020 to 10 s, 0.004 to 20 s, ~0 after; 0.13 health per hit), received -0.13 per hit and death -1 added to
every reward as in the game, death ends the life.
Agent as the game's PPO liquid: gamma 0.998, lambda 0.95, clip 0.2, tanh Gaussian gun, Bernoulli fire masked when
dry, entropies held by learned alphas (gun target -1, fire target H(Bernoulli 0.01)), aim shaping c F added to the
advantage after the GAE in return units; MLP 64-64 in place of the vision network.
Commands: rate = the gun turns 18 deg a^3 per decision; heading = a jump of 180 deg a^3 held as a lead.
Miss m of a gun line = min over tanks in front of distance x tan|yaw| (m); R(m) = exp(-m^2/8) - 0.1 (1 - exp(-m^2/450))
(574's ShellPassReward); phi = exp(-m^2/8). Rewards (each replaces the others): today (hit +0.45, kill +1), kill,
armed (0.1 per armed decision), economy (hits - fired / 2), dealt (hit +0.45), bell (R(m) per landed shell + kill),
bellpot (574: bell, and 3 F added to the advantage, F = gamma phi' - phi), simbell_W (W R(m_t) of a virtual shell
every decision + bell), simbell_nokill_W (without kill), simbell_hit_W (+ hit 0.45).
Evaluation (64 episodes started with no tank in view, deterministic and sampled `s_`): a tank within 5 deg by 3 s,
armed decisions within 1 deg of a tank, hit / shell, hits per episode, shells fired >= 20 deg off every tank,
emptied by 10 s. --oracle evaluates a perfect servo on the tank closest to the gun line (known answer).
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
K_MAX, CROWD_MEAN = 16, 9.0
AIM_SHAPING = 3.0
# 574 save_11 side 500: incoming hit chance per decision by step band, health lost per hit
INCOMING = ((50, 0.0584), (100, 0.0202), (200, 0.0043), (400, 0.0007), (10 ** 9, 0.0))
DAMAGE_PER_HIT = 0.13
FIRE_TARGET_H = -(0.01 * math.log(0.01) + 0.99 * math.log(0.99))
GUN_TARGET_H = -1.0


def hit_prob(d, yaw):
    b = np.clip(np.digitize(d, DIST_EDGES) - 1, 0, 3)
    y = np.clip(np.digitize(np.abs(yaw), YAW_EDGES) - 1, 0, 6)
    return HIT[b, y]


def bell(d):
    return np.exp(-d ** 2 / 8.0) - 0.1 * (1 - np.exp(-d ** 2 / 450.0))


class Env:
    def __init__(self, n, command, reward, rng, out_of_view_start=False):
        self.n, self.command, self.reward, self.rng = n, command, reward, rng
        self.out_of_view_start = out_of_view_start
        self.yaw, self.dist = np.zeros((n, K_MAX)), np.ones((n, K_MAX))
        self.health, self.active = np.zeros((n, K_MAX), int), np.zeros((n, K_MAX), bool)
        self.shells, self.t, self.lead = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
        self.cool = np.zeros(n, int)
        self.damage, self.dead = np.zeros(n), np.zeros(n, bool)
        self.pending = np.zeros((n, 12, K_MAX))
        self.pending_pass, self.pending_n = np.zeros((n, 12)), np.zeros((n, 12))
        self.phi = np.zeros(n)
        self.reset(np.ones(n, dtype=bool))

    def place(self, m):
        k = m.sum()
        lo = 40 if self.out_of_view_start else 0
        self.yaw[m] = self.rng.uniform(lo, 180, k) * self.rng.choice([-1, 1], k)
        self.dist[m] = self.rng.uniform(30, 250, k)
        self.health[m] = 3

    def reset(self, m):
        idx = np.where(m)[0]
        count = np.clip(self.rng.poisson(CROWD_MEAN, len(idx)), 1, K_MAX)
        self.active[idx] = np.arange(K_MAX)[None, :] < count[:, None]
        self.place(np.zeros((self.n, K_MAX), bool) | m[:, None])
        self.t[m], self.shells[m], self.lead[m], self.cool[m] = 0, 10, 0, 0
        self.damage[m], self.dead[m] = 0, False
        self.pending[m], self.pending_pass[m], self.pending_n[m] = 0, 0, 0
        self.phi[m] = self.potential()[m]

    def line(self):
        """per env: index of the active tank closest to the gun line, its |yaw|, the gun line's miss (m)."""
        ay = np.where(self.active, np.abs(self.yaw), np.inf)
        j = ay.argmin(1)
        front = self.active & (np.abs(self.yaw) < 89)
        miss = np.where(front, self.dist * np.tan(np.radians(np.minimum(np.abs(self.yaw), 89))), np.inf).min(1)
        return j, ay[np.arange(self.n), j], miss

    def potential(self):
        return np.exp(-self.line()[2] ** 2 / 8.0)

    def obs(self):
        j, ay, _ = self.line()
        i = np.arange(self.n)
        yaw, dist = self.yaw[i, j], self.dist[i, j]
        inview = ay < 40
        noise = np.where(dist < 150, 1.6, 6.0)
        seen = np.where(inview, yaw + self.rng.normal(0, 1, self.n) * noise, 0.0)
        side = np.where(self.rng.uniform(size=self.n) < 0.75, np.sign(yaw), -np.sign(yaw))
        side = np.where(inview, 0.0, side)
        return np.stack([seen / 40, side, inview.astype(float), np.where(inview, dist, 0) / 250, self.shells / 30,
                         np.abs(self.lead) / 180], 1).astype(np.float32)

    def can_fire(self):
        # dry or in the game's 1/6 s cooldown: one shell per two decisions at most
        return (self.shells > 0) & (self.cool == 0) & ~self.dead

    def step(self, a, fire):
        armed = self.can_fire()
        if self.command == "rate":
            turn = TURRET_STEP * a ** 3
        else:
            # each decision adds a jump to the lead, executed at the turret rate
            self.lead = np.clip(self.lead + 180 * a ** 3, -180, 180)
            turn = np.clip(self.lead, -TURRET_STEP, TURRET_STEP)
            self.lead = self.lead - turn
        self.yaw = (self.yaw - turn[:, None] + self.rng.normal(0, 0.5, self.yaw.shape) + 180) % 360 - 180

        j, ay, miss = self.line()
        i = np.arange(self.n)
        fired = fire & armed
        hit_now = fired & (self.rng.uniform(size=self.n) < hit_prob(self.dist[i, j], ay))
        delay = np.clip((self.dist[i, j] / 250 / 0.1).astype(int), 0, 11)
        f = i[fired]
        self.pending[f, delay[f], j[f]] += hit_now[f]
        self.pending_n[f, delay[f]] += 1
        self.pending_pass[f, delay[f]] += bell(np.minimum(miss[f], 1e3))
        self.shells = self.shells - fired
        self.cool = np.where(fired, 1, np.maximum(self.cool - 1, 0))

        hits_k = self.pending[:, 0].copy()
        landed, passed = self.pending_n[:, 0].copy(), self.pending_pass[:, 0].copy()
        for arr in (self.pending, self.pending_n, self.pending_pass):
            arr[:, :-1] = arr[:, 1:]
            arr[:, -1] = 0
        hits = hits_k.sum(1)
        self.shells = np.minimum(self.shells + 2 * hits.astype(int), 30)
        self.health = self.health - hits_k.astype(int)
        killed = self.active & (self.health <= 0)
        kill = killed.sum(1).astype(float)
        if killed.any():
            self.place(killed)
            self.pending[killed[:, None, :].repeat(12, 1)] = 0

        # incoming fire on the living, as in 574's games; death ends the life
        rate = np.select([self.t < lim for lim, _ in INCOMING], [p for _, p in INCOMING])
        incoming = ~self.dead & (self.rng.uniform(size=self.n) < rate)
        self.damage = self.damage + DAMAGE_PER_HIT * incoming
        dies = ~self.dead & (self.damage >= 1)
        self.dead = self.dead | dies
        received, death = -DAMAGE_PER_HIT * incoming, -1.0 * dies

        _, _, miss_after = self.line()
        phi = np.exp(-miss_after ** 2 / 8.0)
        shaping = GAMMA * phi - self.phi
        self.phi = phi
        shaping = np.where(self.dead & ~dies, 0.0, shaping)
        if self.reward.startswith("simbell"):
            # a virtual shell every decision weighted w, a fired one weighted 1
            w = float(self.reward.split("_")[-1])
            r = w * bell(np.minimum(miss_after, 1e3)) + passed + (0 if "nokill" in self.reward else kill)
            if "hit" in self.reward:
                r = r + 0.45 * hits
        else:
            r = {"today": 0.45 * hits + kill, "kill": kill, "armed": 0.1 * armed, "economy": hits - 0.5 * fired,
                 "dealt": 0.45 * hits, "bell": passed + kill, "bellpot": passed + kill}[self.reward]
            if self.reward != "bellpot":
                shaping = np.zeros(self.n)
        r = r + received + death
        self.t += 1
        done = (self.t >= EP_LEN) | dies
        info = {"armed": armed, "fired": fired, "hits": hits, "landed": landed, "shaping": shaping,
                "off": fired & (ay >= 20)}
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


def logp_parts(mu, sigma, u, flog, f):
    lp = -0.5 * ((u - mu) / sigma) ** 2 - sigma.log() - 0.5 * math.log(2 * math.pi) - torch.log(1 - torch.tanh(u) ** 2 + 1e-6)
    lpf = torch.where(f > 0.5, torch.nn.functional.logsigmoid(flog), torch.nn.functional.logsigmoid(-flog))
    return lp, lpf


def train(command, reward, seed, updates):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = Env(N_ENV, command, reward, rng)
    agent = Agent()
    opt = torch.optim.Adam(agent.parameters(), lr=3e-4)
    log_alpha = torch.full((2,), math.log(0.001), requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4)
    ret_sd = 1.0
    o = torch.tensor(env.obs())
    for _ in range(updates):
        buf = {k: [] for k in ("o", "u", "f", "armed", "lp", "v", "r", "done", "shaping")}
        for _ in range(ROLL):
            with torch.no_grad():
                mu, sg, fl, v = agent.dist(o)
                u = mu + sg * torch.randn_like(mu)
                f = (torch.rand_like(fl) < torch.sigmoid(fl)).float()
                armed = torch.tensor(env.can_fire(), dtype=torch.float32)
                f = f * armed
                lp, lpf = logp_parts(mu, sg, u, fl, f)
            r, done, info = env.step(torch.tanh(u).numpy(), f.numpy() > 0.5)
            for k, x in zip(buf, (o, u, f, armed, lp + lpf * armed, v, torch.tensor(r),
                                  torch.tensor(done, dtype=torch.float32), torch.tensor(info["shaping"], dtype=torch.float32))):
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
        # one-step aim shaping added after the GAE, in return units
        adv = adv + AIM_SHAPING * B["shaping"] / ret_sd
        flat = {k: v.reshape(-1) for k, v in B.items() if k != "o"}
        flat["o"] = B["o"].reshape(-1, B["o"].shape[-1])
        a_flat, t_flat = adv.reshape(-1), target.reshape(-1)
        a_flat = (a_flat - a_flat.mean()) / (a_flat.std() + 1e-8)
        for _ in range(4):
            perm = torch.randperm(a_flat.numel())
            for i in range(0, a_flat.numel(), 1024):
                j = perm[i:i + 1024]
                mu, sg, fl, v = agent.dist(flat["o"][j])
                lp, lpf = logp_parts(mu, sg, flat["u"][j], fl, flat["f"][j])
                arm = flat["armed"][j]
                ratio = (lp + lpf * arm - flat["lp"][j]).exp()
                pl = -torch.min(ratio * a_flat[j], ratio.clamp(0.8, 1.2) * a_flat[j]).mean()
                vl = ((v - t_flat[j]) ** 2).mean()
                h_gun = -lp.mean()
                p = torch.sigmoid(fl)
                h_fire = (-(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8)) * arm).sum() / arm.sum().clamp_min(1)
                alpha = log_alpha.exp().detach()
                loss = pl + 0.5 * vl - alpha[0] * h_gun - alpha[1] * h_fire
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
                # dual step: an alpha grows while its entropy is under target
                a_loss = (log_alpha * torch.stack([h_gun.detach() - GUN_TARGET_H, h_fire.detach() - FIRE_TARGET_H])).sum()
                opt_alpha.zero_grad()
                a_loss.backward()
                opt_alpha.step()
    return {**evaluate(agent, command, seed), **{"s_" + k: v for k, v in evaluate(agent, command, seed, sampled=True).items()}}


def evaluate(agent, command, seed, oracle=False, sampled=False):
    rng = np.random.default_rng(10_000 + seed)
    env = Env(64, command, "today", rng, out_of_view_start=True)
    reached, within1, armed_n, hits, landed, fired, off = 0, 0, 0, 0, 0, 0, 0
    emptied10 = np.zeros(64, bool)
    for t in range(EP_LEN):
        o = torch.tensor(env.obs())
        j, ay, _ = env.line()
        if oracle:
            # servo on the tank closest to the gun line; heading: one jump of the error not yet in the lead
            yaw = env.yaw[np.arange(64), j]
            rest = yaw if command == "rate" else yaw - env.lead
            a = np.cbrt(np.clip(rest / (TURRET_STEP if command == "rate" else 180), -1, 1))
            fire = ay < 1
        else:
            with torch.no_grad():
                mu, sg, fl, _ = agent.dist(o)
            if sampled:
                a = torch.tanh(mu + sg * torch.randn_like(mu)).numpy()
                fire = (torch.rand_like(fl) < torch.sigmoid(fl)).numpy()
            else:
                a, fire = torch.tanh(mu).numpy(), (fl > 0).numpy()
        armed = (env.shells > 0) & ~env.dead
        within1 += (armed & (ay < 1)).sum()
        armed_n += armed.sum()
        _, _, info = env.step(a, fire)
        hits += info["hits"].sum()
        landed += info["landed"].sum()
        fired += info["fired"].sum()
        off += info["off"].sum()
        if t == 29:
            reached += (env.line()[1] < 5).sum()
        if t == 99:
            emptied10 = (env.shells == 0)[~env.dead]
    return {"turned_3s": reached / 64, "within_1deg": within1 / max(armed_n, 1),
            "hit_per_shell": hits / max(landed, 1), "hits_per_episode": hits / 64,
            "off_share": off / max(fired, 1), "emptied_10s": float(emptied10.mean()), "fired_per_episode": fired / 64}


def job(args):
    command, reward, seed, updates = args
    return command, reward, seed, train(command, reward, seed, updates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commands", default="rate,heading")
    ap.add_argument("--rewards", default="today,bell,bellpot")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--updates", type=int, default=400)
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
    keys = ["turned_3s", "within_1deg", "hits_per_episode", "off_share", "emptied_10s", "s_hits_per_episode",
            "s_off_share", "s_emptied_10s"]
    print(f"{'command reward':<24} " + " ".join(f"{k:>18}" for k in keys))
    for name, ms in res.items():
        cells = [f"{np.mean([m[k] for m in ms]):.3f} ± {np.std([m[k] for m in ms]) / np.sqrt(len(ms)):.3f}" for k in keys]
        print(f"{name:<24} " + " ".join(f"{c:>18}" for c in cells))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
