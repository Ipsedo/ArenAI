# 582 save_0 — born-laid spawn against the north-facing spawn, fresh network, 32 tanks

2026-12-21 10:45–10:56, binary `869578f9` (`build/`, `--spawn`; inference diff with run code
`952d78a9`: `reset_laid` and its helpers in `train_environment.cpp`, the `reset` path and the aim
potential unchanged), GPU shared with run 587 training, 144–178 s per probe.

Protocol: 582's `save_0`, 32 tanks, sides 550 and 1000, 32 episodes each, stochastic, shell
economy 10 / 2 / 30, episodes to their natural end (every reserve empty). `--spawn built`
(`reset`, gun north) against `--spawn laid_drawn` (`reset_laid`, yaw offsets drawn by
`sample_lay_offset`, 0.1° to 180° log-uniform, side drawn; probe seed 0). Launched on the binary,
not through `probe_checkpoint.py`.

Rule set before reading: the premise of the born-laid spawn holds if hits per tank-episode under
`laid_drawn` exceed those under `built` by 2 se at both sides; refuted otherwise.

| 1024 tank-episodes per cell | side 550 north | side 550 laid | side 1000 north | side 1000 laid |
|---|---|---|---|---|
| hits | 112 | 574 | 17 | 271 |
| hits per tank-episode (se over episodes) | 0.109 ± 0.015 | 0.561 ± 0.034 | 0.017 ± 0.004 | 0.265 ± 0.019 |
| tank-episodes with a hit | 0.077 | 0.375 | 0.016 | 0.226 |
| tank-episodes with a hit within 1.5 s | 0.041 | 0.332 | 0.008 | 0.196 |
| hit per shell fired | 0.011 | 0.050 | 0.0017 | 0.025 |
| median episode, decisions | 52 | 57 | 60 | 66 |

Verdict by the rule: the premise holds, laid − north = 0.45 (12 se) at side 550 and 0.25 (13 se)
at side 1000. The north-facing cells agree with the 4-episode reference of `hit_signal.md`
(0.070 and 0.031, 9 and 4 hits).

Hits per tank-episode by the gun's yaw off the *nearest* enemy at decision 0 (the lay target is
the nearest reachable enemy, the nearest itself for 0.88 / 0.56 of tanks at sides 500 / 1000):

| laid, yaw off the nearest enemy | < 1° | 1–3° | 3–10° | 10–30° | 30–90° | ≥ 90° |
|---|---|---|---|---|---|---|
| side 550: n | 260 | 109 | 132 | 141 | 184 | 198 |
| side 550: hits per tank-episode | 0.97 | 1.08 | 0.60 | 0.26 | 0.20 | 0.25 |
| side 1000: n | 172 | 86 | 115 | 121 | 259 | 271 |
| side 1000: hits per tank-episode | 0.66 | 0.48 | 0.19 | 0.05 | 0.20 | 0.14 |

North-facing, the same reading: ≥ 10° off 0.06–0.16 (side 550) and 0.01–0.02 (side 1000).

To know for a training under this spawn: an untrained policy scores 0.56 / 0.27 hits per
tank-episode, 5× / 16× the north-facing floor; the training CSV's `hit` starts from that level.

Limits: one fresh network, one seed stream, the lay offset of each tank is not exported (the
bucket is the yaw off the nearest enemy); nothing here says what a training from laid spawns
learns.

Exports: `outputs/train_582_ppo_liquid/probes/save_0_side{550,1000}_{built,laid_drawn}_32ep{,_shots,_rewards}.csv`.
