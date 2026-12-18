# Plan — re-test the ideas of 2026-12-15 / 16 on the removal test read at the start of a training

## Goal

Every reward idea judged since 2026-12-15 by the removal test on 570's saves 9–56 has a verdict read on an untrained
policy, recorded in the archive, and `2026-12-16_game-symptoms.md` judges with this evaluator.

## Why

The removal test read on 570's saves judged a new reward under a policy and a critic shaped by 570's reward, on an
agent that already hits. Read on an untrained policy (576 save_0, 200 episodes per arena), it is validated on the one
known pair: the event reward credits the aligned shot (+3.2 / +4.6 se, nodecor / decor), 576's reward does not
(+0.2 se coded; 576's hit flat at 0.035 to 42 k) — `K576/probes/start_evaluator_validation.md`,
`K576` = `.claude/knowledge/runs/2026-12-16-15-31-56_ElMatador_train_576_ppo_liquid/`.

## Instrument

- Exports: `outputs/train_576_ppo_liquid/probes/save_0_side500_ep200_{nodecor,decor}*` (probes built at `95f4a33e`
  and `fd9f338e`). No `_centre.csv`: the fire-at-a-shape / fire-at-nothing cells are not readable on them.
- Advantage and rule of `start_evaluator_validation.py`: GAE on r / σ_R with the untrained critic, credit = slope of
  the gesture's noise, se robust within a tank life, all episodes > +2 se and both halves > 0.
- Cells: aligned shot < 2°, < 100 m (validated); flank turn 0–60 and 60–100 m (oracle income passes them on both
  exports, `K576/probes/start_positive_control.md`). Fine-lay cells: dropped, the oracle fails them.

## Ideas to re-test (reward as stated in the script)

| # | idea | script |
|---|---|---|
| 1 | $f(2q-1)$ in place of the hit pay; armed rent $aD$ | rebuilt (570 `save_36_reward_ideas.md`) |
| 2 | muzzle-judged shot added to the event reward, weight $w$ | `muzzle_shot_removal.py` |
| 3 | dense simulated-shot note + shell cost paid at landing $(A, c)$ | `dense_shot_shell_cost_replay.py` |
| 4 | three whole dense rewards, idea-scout round 1 | `dense_candidates_replay.py` |
| 5 | five whole dense rewards, idea-scout round 2 | `dense_round2_replay.py` |
| 6 | hit pay handed back to the angle-closing decisions (A) | `hit_pay_redistribution_replay.py` |
| 7 | A half / half + real-trajectory potential, distance-weighted means | `flank_turn_potential_replay.py` |
| 8 | income B vs potential vs both | `flank_turn_income_vs_potential_replay.py` |
| 9 | potential in the reward vs in the advantage, weight $c$ | `potential_placement_critic_replay.py` |
| 10 | fire-cell label check, 561 / 574 / 575 rewards rebuilt | `judge_validation.py` |

## Decided

- Re-test all the ideas of 2026-12-15 / 16 on the start evaluator once it is validated (developer, 2026-12-16).
- The two changes of 576 told apart at the start (developer, 2026-12-16, « on désambiguise les deux changements de
  576 »): done, the decor keeps the aligned shot's credit, the potential removes it.
- E1, arena (behaviour gate, 2026-12-16, « Les deux »): an idea passes only if it passes on both exports.
- E2, the readings on 570's saves 9–56 (behaviour gate, 2026-12-16, « Supprimés »): no longer read or shown; the
  start evaluator alone judges.
- E3, turn and fine-lay cells (behaviour gate, 2026-12-16, « Contrôle d'abord »): read only once the oracle income
  $-\lvert y_{t+1}\rvert/180$ passes them on both exports.

- E4, wiring (behaviour gate, 2026-12-16, « Un juge, 10 recettes »): each idea's script exposes its reward only; one
  script `start_retest.py` applies the start evaluator's advantage and rule and gives the verdict per idea.
- E5, idea 1 (2026-12-16, « Reconstruire »): rebuilt as described in 570's `save_36_reward_ideas.md` — $q$ the
  export's hit / shell table by angle and distance fitted on the other parity, $D$ = 0.17 × landed hits.

## Open

None.

## Steps left

1. **→ `2026-12-16_game-symptoms.md` rewritten**: T1 = this evaluator; its S3 / S4 conclusions re-read against
   `K576/probes/start_retest.md`.

## Tests

- Known answer before any reading: on both exports the event reward passes the aligned shot (+3.2 / +4.6 se) and
  576's coded reward does not (+0.2 se).
- Per idea, on both exports, on the cells the positive control keeps: target cell above +2 se, aligned shot kept above +2 se.
- An idea that passes is reported to the developer before any training is proposed (training gate).
