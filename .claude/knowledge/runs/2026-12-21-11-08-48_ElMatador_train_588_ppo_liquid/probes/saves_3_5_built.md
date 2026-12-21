# 588 saves 3–5 against 582 saves 3–5 — the born-laid rule, read under the game's spawn

2026-12-21 17:41–18:14, binary `869578f9` (`build/`, built 10:36; no inference diff with 588's
`d7bac787`; with 582's `952d78a9`: `reset_laid` and its helpers only, the `reset` path unchanged),
launched on the binary, not through `probe_checkpoint.py`. GPU shared with run 588's training
(still running, index 140–151 k), 141–188 s per cell.

Protocol: `--spawn built` (`reset`, gun north), 32 tanks, 32 episodes per cell, stochastic, shell
economy 10 / 2 / 30, sides 1000 and 550, saves 3 (81 k), 4 (108 k), 5 (135 k) of both runs.

Rule set before the training (`docs/decisions.md`, 2026-12-21): carried iff at side 1000 hits per
tank-episode exceed 582's by 2 se at two consecutive saves; refuted iff at save_5 the gap is under
2 se. se over episodes; gap in se of the difference.

| side 1000, 1024 tank-episodes per cell | 588 s3 | 582 s3 | 588 s4 | 582 s4 | 588 s5 | 582 s5 |
|---|---|---|---|---|---|---|
| hits | 323 | 23 | 340 | 32 | 268 | 21 |
| hits per tank-episode ↑ | **0.315 ± 0.047** | 0.022 ± 0.006 | **0.332 ± 0.057** | 0.031 ± 0.006 | **0.262 ± 0.048** | 0.020 ± 0.007 |
| gap 588 − 582 | +0.293, 6.1 se | | +0.301, 5.3 se | | +0.241, 5.0 se | |
| tank-episodes with a hit ↑ | **0.063 ± 0.007** | 0.021 ± 0.006 | **0.068 ± 0.008** | 0.027 ± 0.004 | **0.062 ± 0.006** | 0.018 ± 0.005 |
| hit per shell fired ↑ | **0.030** | 0.002 | **0.031** | 0.003 | **0.025** | 0.002 |
| most hits by one tank in an episode | 19 | 2 | 20 | 2 | 21 | 3 |
| median episode, decisions | 70 | 66 | 58 | 68 | 58 | 61 |

| side 550, 1024 tank-episodes per cell | 588 s3 | 582 s3 | 588 s4 | 582 s4 | 588 s5 | 582 s5 |
|---|---|---|---|---|---|---|
| hits | 2246 | 134 | 2624 | 154 | 2413 | 135 |
| hits per tank-episode ↑ | **2.19 ± 0.09** | 0.131 ± 0.017 | **2.56 ± 0.13** | 0.150 ± 0.022 | **2.36 ± 0.12** | 0.132 ± 0.019 |
| gap 588 − 582 | +2.06, 21.5 se | | +2.41, 18.7 se | | +2.22, 18.3 se | |
| tank-episodes with a hit ↑ | **0.304 ± 0.014** | 0.090 ± 0.010 | **0.331 ± 0.013** | 0.090 ± 0.010 | **0.322 ± 0.012** | 0.087 ± 0.009 |
| hit per shell fired ↑ | **0.154** | 0.013 | **0.171** | 0.015 | **0.162** | 0.013 |
| median episode, decisions | 88 | 51 | 88 | 53 | 83 | 52 |

Fresh network under the same spawn and binary (582 `save_0`, `save_0_laid_drawn.md`): 0.017 ± 0.004
(side 1000) and 0.109 ± 0.015 (side 550) hits per tank-episode, 0.016 / 0.077 tank-episodes with a
hit.

Verdict by the rule: carried. At side 1000 the gap is 6.1, 5.3 and 5.0 se at saves 3, 4 and 5.
What 588 learned under the born-laid spawn holds with the gun north.

Reading:
- Side 1000: 588 hits 8–14× 582 per tank-episode, 3–4× in tank-episodes with a hit. The hits are
  concentrated: 0.94 of tank-episodes score none, the ones that hit score ≈ 5 each (up to 19–21,
  the 2-shell refund per hit keeping them armed).
- Side 550: 17× per tank-episode, 3.4–3.7× in tank-episodes with a hit; 0.67–0.70 score none.
- No growth from save_3 to save_5 at either side (side 1000: 0.315, 0.332, 0.262, se ≈ 0.05; side
  550: 2.19, 2.56, 2.36, se ≈ 0.1).
- 582 at 32 episodes stays at its fresh network's level: side 1000 0.020–0.031 against 0.017,
  side 550 0.131–0.150 against 0.109 (0.9, 1.5, 0.9 se).

Limits: train rules, stochastic policy, one training seed per run; the trigger, the opening salvo
and the reserve are not read here.

Next by the rule: game match 588 save_5 against 582 save_5, sides 1000 / 500 — tanks without a
hit, dry at 10 s.

Exports: `outputs/train_{588,582}_ppo_liquid/probes/save_{3,4,5}_side{1000,550}_built_32ep{,_shots,_rewards}.csv`.
