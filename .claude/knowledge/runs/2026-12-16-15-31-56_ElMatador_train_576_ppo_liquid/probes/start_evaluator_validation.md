# The removal test read on an untrained policy, validated on 570 vs 576 (2026-12-16)

**Valid on both arenas: at the start, the event reward credits the aligned shot (+3.2 / +4.6 se) and 576's reward
does not (replayed +1.7 / +0.7 se, coded +0.2 se). The decor leaves the aligned-shot credit in place; the potential
at c = 7 removes it, and is 1.01 of the reward variance.**

Asked by the developer: « valide-le sur 570 et 576 au départ », the two changes of 576 told apart. Labels: 570's
reward learned to hit (hit 0.08 → 0.23 by 43 k), 576's did not (hit 0.035 flat to 42 k, provisional).

## Setup

- Exports: 576 save_0 (untrained actor and critic), side 500, train rules (10 / +2 / 30 shells), 32 tanks, 200
  episodes each, stochastic, GPU shared with 576's training.
  - `nodecor`: probe built at `e6564a71^` (`95f4a33e`; base reward = 570's less its aim potential, decor as in 570),
    `outputs/train_576_ppo_liquid/probes/save_0_side500_ep200_nodecor*`.
  - `decor`: probe built at `fd9f338e` (576's code), `…_ep200_decor*`; its exported reward carries the coded shaping.
- Rewards: `event` = 3 hit + kill + received + death (signed components, fit exact on `nodecor`, residual 1e-15);
  `576` = event + 7 F with the replayed nearest-enemy real-trajectory potential (terrain only); `576 code` = event +
  the export's own shaping (decor and wreck clearance). Replayed vs coded shaping: corr 0.67.
- Advantage: GAE(0.998, 0.95) on r / σ_R with the untrained critic's exported values. Cells of
  `dense_candidates_replay.cells`, corrected lay one step. Rule: all episodes > +2 se, both halves > 0.
- Script: `.claude/skills/rl-hypothesis/scripts/start_evaluator_validation.py` (2 min).

## Credit (se: all episodes / even / odd)

| cell | event nodecor | 576 nodecor | event decor | 576 decor | 576 code decor |
|---|---|---|---|---|---|
| aligned shot < 2°, < 100 m (n 1113 / 1149) | **+3.2 / +2.0 / +2.5** | +1.7 / +0.4 / +2.1 | **+4.6 / +4.1 / +2.6** | +0.7 / +1.0 / +0.1 | +0.2 / −0.3 / +0.6 |
| shot ≥ 20° off | +2.4 / +2.4 / +1.1 | −0.7 | +1.7 | −1.0 | +0.3 |
| flank turn 0–60 m | −0.8 | **+26.0** | −0.3 | **+25.7** | **+25.3** |
| flank turn 60–100 m | −1.9 | **+30.6** | +0.8 | **+27.9** | **+24.6** |
| fine lay one step 0–60 m | +0.1 | +2.8 / +3.8 / +0.5 | +0.4 | +3.7 / +4.6 / +1.1 | +2.1 / +2.6 / +0.1 |
| fine lay one step 60–100 m | +0.6 | +2.4 / +2.4 / +1.0 | +0.3 | +3.2 / +2.5 / +1.9 | +1.1 / +2.6 / −0.5 |
| potential share of the reward variance | 0 | 1.01 | 0 | 1.01 | 1.01 |

## Reading

- Established: the evaluator on an untrained policy separates the two labelled rewards on the aligned shot, in
  either arena (570's save_9 also failed c = 7, +0.8 se, at 0.79 of the variance; untrained, the share is 1.01).
- Established, at the start only: the decor does not remove the aligned shot's credit (+4.6 vs +3.2 se); the
  potential does. The decor's effect on learning beyond the start is not measured.
- At the start the event reward also credits the shot 20° off (+2.4 se nodecor): firing pays before aiming does.
- Limits: one export per arena, one untrained network; the label of 576 is provisional at 42 k; the replayed
  potential tracks the coded one at corr 0.67 only.
