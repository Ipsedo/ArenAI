# A cause common to the four game symptoms, and the dense signal: where it stands (2026-12-16)

Review asked by the developer, who holds that the four symptoms share one cause, refuses any
supervised signal (« ça serait tricher ») and sees the remedy in a dense reward that guides the
policy and the critic. Sources read through agent `archivist`; `K` = `.claude/knowledge`. The
base is run 570's code less its aim potential (`b32c5a84`), reference 570 save_36 (985 k). Figures
of runs 571–575 are under the cubic gun command, removed on the base: weakened.

**No cause reaches the four symptoms with every link measured. Roots complete: 0 of 4; remedies
validated: 0; discarded on a removal test: the muzzle-judged shot.**

## Two candidates against the four symptoms

| symptom in game | A — the training does not show what the game plays | B — the vision, trained by the reward alone, does not extract what the image holds |
|---|---|---|
| hits only close | reached: at save_36 the open levels span sides 250–794, the game plays 1000, its level opens at 1 371 k | not read |
| the gun swings near a target (1.8–2.1°) | not reached: same error at every distance read | reached: yaw error read at 1.44–1.58° from the head inputs, 0.88° by the same architecture supervised, flat from save_4 to save_36 (`K/runs/…570…/probes/save_36_far_cause.md` §8, §11) |
| no turn toward a flank enemy beyond close range | in part: nearest enemy at 150 m or more on 0.81 of the armed time at side 1000 | in part, and contradicted below |
| empties its reserve on the decor shapes | contradicted: runs 557 and 560, spawned over every side, put 0.56 and 0.67 of their shells into the void at side 1000 | reached: shape against tank AUC 0.989 from the image, 0.963 from the head inputs (`K/runs/…570…/matches/save_36_void_fire.md`) |

Candidate B was measured piece by piece and never tested as a common cause. Against it:

- Given the quantity, the gesture did not follow. Run 548: the bearing as an input, turret not
  servoed at 297 k (0.96 against 0.97° per decision; coarse 5–30°, refill era). Run 433: position
  at the policy's input, share of the time within 5° unchanged. Run 552: presence map learned, no
  gain in game. Run 556: supervised panorama, in game under 554 / 555.
- Runs 573 save_16 and 575 save_41: the side of a flank enemy is readable under 60 m (AUC 0.68 /
  0.784) and the turn is absent; 575 turns less than 570 save_36 at equal AUC.
- Run 571 save_32: time within 1° 0.32 against 0.13 / 0.09 with the reading unchanged
  (1.6–2.1°), and the game not better.

Runs 557 and 558 are not twins: 558 changes the main-view CNN (7 blocks flattened → 4 blocks,
1×1 logits, spatial softmax) and adds the supervision. Run 560, the same CNN without supervision,
puts 0.67 of its shells into the void: the fall to 0.12–0.18 on 558 / 559 goes with the
supervision, on one seed, under the refill rule, with no game label on either run. Their matches:
558 save_21 kills at side 500 0.19 against 0.38–0.39 (trigger closed, cause open); 559 save_21
dry at 30 s 0.24 / 0.50 against 0.07 / 0.27.

## The dense signal: what was trained and what it gave

| form | runs | result |
|---|---|---|
| aim / quality shaping inside the reward | 344, 373, 385 | 76 % of the positive reward, sprays; the aim signal ≈ 0.1 σ of the advantage |
| miss-distance and centred-shot reward; fire / miss cost | 477, 481–485; 465, 471, 486–490 | mean shot paid under 0: trigger extinct; above 0: reserve dumped |
| potential shaping $\gamma\Phi' - \Phi$ in the reward | 472, 473, 507 | extinct / flat / inconclusive |
| potential credited apart from the reward | 509, 510, 544–549 | 8 of 8 reach side 1000; 546 save_20 not above 550 / 552 in game |
| hit-probability potential, single variable | 561 | game save_21: hit / shell 0.27 / 0.38 against 0.17 / 0.29, kills within the sds |
| knee, maximum over the enemies | 562 | label « balaie sans cesse » |
| nearest enemy, λ 0.8 | 563 | dry at 10 s 0.91–0.94 |
| one-step potential term outside GAE, scale 100 | 568, 569 | 0.86–0.90 of the advantage variance; dry 0.84 / 0.94 |
| the same, scale 1 | 570 | 0.07 % of the advantage variance |
| landed-shell bell + bell potential × 3 | 574 | save_20: dry at 30 s 0.04, kills 0.32 flat, no impact on the idle player |
| virtual shell 0.01 · R(m) at every decision (three changes at once) | 575 | label « désastreux » at side 1000 |

Offline, at the limit of a dense reward (potential on the aim and a shot paid by its hit
probability, `K/runs/2026-12-13-21-52-42_ElMatador_train_574_ppo_liquid/probes/limit_dense_credit.md`;
571 save_48, 1 297 k, side 500, 32 episodes, 566 k decisions; credit = slope of the gesture's
noise on the λ-return, in standard errors; the event reward in brackets):

| gesture, armed | credit under the limit reward |
|---|---|
| turn toward an off-field enemy, 0–60 / 60–100 / 100–150 m | +1.5 / +1.9 / +0.1 (+1.6 / −0.0 / +0.4) |
| fine lay under 5°, 0–60 / 60–100 / 100–150 / 150–250 m | +0.1 / +0.9 / +1.3 / −0.6 |
| shot with a low hit probability | −12.7 (+1.6) |
| shot with a hit probability of 0.5 or more | +7.6 (+2.7) |

- The dense reward at its limit prices the trigger and credits neither the turn nor the fine lay
  of one decision. Six replacement rewards replayed on 571 save_4 and 573 save_4 / save_16
  (halves of 16 episodes): the turn and the fine lay stay within ±2.4 se under each.
- With bell shares of 0.05 / 0.38 / 0.84 of the advantage: fine lay +2.8 / +3.6 / +3.8 se, aligned
  shot +3.9 / +2.5 / +0.9 (`K/runs/…571…/probes/save_48_unfinished_lay.md`): the lay's credit
  rises as the aligned shot's falls.
- On the base, 570 save_36: the dense note alone credits the turn at +1.4–1.8 se; no pair of dense
  note and shell cost, and no weight of the muzzle-judged shot, passes its removal test
  (`K/runs/…570…/probes/save_36_dense_shot_shell_cost.md`, `save_36_muzzle_weight.md`). Intact.
- Turret bench (`K/comparisons/2026-12-14_turret_bench_rewards.md`: PPO, MLP 64-64, no image,
  noisy yaw error of the nearest in-view tank as input, 5 seeds): time within 1° 0.065–0.095
  under the event reward, 0.395–0.420 under the bell with its potential. The bench does not
  reproduce the dump (its calibration failed): its fire and reserve verdicts do not transfer.
- A dense term changed neither reading: panorama side AUC under 60 m 0.74 (568, scale 100), 0.84
  (570, scale 1), 0.784 (575); on 562 the critic did not absorb the potential (correlation
  0.00–0.01).

## Not measured

- The fine yaw reading on a run trained with a dense term (568, 574, 575); the critic's reading
  under 574 / 575.
- A run that separates the supervision from the 4-block CNN.
- Candidate B on « hits only close »; any candidate as a cause of the four at once.
- The gradient share of the virtual shell on 575.
