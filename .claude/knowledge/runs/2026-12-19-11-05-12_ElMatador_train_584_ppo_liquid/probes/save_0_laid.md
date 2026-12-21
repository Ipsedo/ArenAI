# 584 save_0 — built lay at 0°, side 1000, 16 tanks: known answer of the born-laid spawn

2026-12-21 10:43, binary `869578f9` (`build/`, `--spawn`; inference diff with run code `4254bcf3`:
`reset_laid` and its helpers in `train_environment.cpp`, the `reset` path and the aim potential
unchanged), GPU shared with run 587 training, 96 s.

Protocol: run view of 584 with `nb_tanks` 16, `--spawn laid` (`reset_laid`, every offset 0°),
side 1000, 32 episodes, stochastic, shell economy 10 / 2 / 30, `--max_steps 150`; the policy acts
from decision 0. Launched on the binary, not through `probe_checkpoint.py`.

Rule set before reading (plan `born-laid-spawn`): hits per tank-episode at least the servo
pre-lay's 0.23 (`save_0_save_5_prelaid.md`, 0° arm), stop if not met.

| fresh network, side 1000, 16 tanks | built lay, 16 guns at 0° | servo pre-lay, 4 guns at 0° |
|---|---|---|
| tank-episodes | 512 | 123 |
| hits | 248 | 28 |
| hits per tank-episode | 0.484 ± 0.031 | 0.228 ± 0.043 |
| tank-episodes with a hit within 1.5 s | 0.373 ± 0.021 | 0.211 ± 0.037 |
| hit per shell fired | 0.044 | 0.022 |
| median episode, decisions of play | 64 | 54 |

± = Poisson se on the hits, binomial on the shares; se over episodes of the built lay 0.018.

Verdict by the rule: met. Not a single-variable comparison: the built lay targets the nearest
enemy whose low arc clears (the servo: the nearest, masked or not, flat-fire drop), lays the 16
guns (the servo: 4 of 16 at 0°) and lasts 3 s (the servo: 4 s).

Exports: `outputs/train_584_ppo_liquid/probes/save_0_side1000_laid{,_shots,_rewards}.csv`.
