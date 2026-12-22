# train_588 save_5 — does the actor know the side of an enemy outside its camera

Run 588 (`d7bac787`), save_5 (135 k) against save_0, read 2026-12-22 20:20. Probe binary of 2026-12-22 18:37
(`8676122c`, same compatibility as `save_5_reach_start_offset.md`), `--spawn built`, side 550, 32 tanks, 10 shells,
sampled, 64 episodes each, `--features` and `--panorama_features`. Exports
`save_{5,0}_side550_built_64ep_feat`. Reader `rl-hypothesis/scripts/offview_side_decoding.py`: side (left / right)
of the nearest living enemy, logistic regression (Adam, 300 steps), 8 folds by episode, AUC ± sd over a bootstrap
of episodes. Off view = 30–150° off the gun, decisions ≥ 10. Last column: AUC of the turret's mean command
counted toward the enemy.

| cell | save | n (tank-episodes) | heads' input h (128) | panorama enc. (256) | camera enc. (256) | shuffled labels | mean command toward |
|---|---|---|---|---|---|---|---|
| in view 5–30°, first second (control) | 5 | 2 238 (407) | 0.721 ± 0.024 | 0.674 ± 0.027 | 0.788 ± 0.019 | 0.511 | 0.765 ± 0.015 |
| | 0 | 2 912 (444) | 0.465 ± 0.030 | 0.533 ± 0.023 | 0.559 ± 0.020 | 0.497 | 0.547 ± 0.030 |
| off view, < 60 m | 5 | 14 498 (390) | 0.682 ± 0.021 | 0.632 ± 0.021 | 0.564 ± 0.020 | 0.495 | 0.493 ± 0.012 |
| | 0 | 9 526 (410) | 0.483 ± 0.021 | 0.572 ± 0.022 | 0.513 ± 0.018 | 0.504 | 0.551 ± 0.026 |
| off view, 60–100 m | 5 | 66 479 (1 525) | 0.615 ± 0.012 | 0.639 ± 0.012 | 0.511 ± 0.008 | 0.503 | 0.508 ± 0.004 |
| | 0 | 42 079 (1 513) | 0.516 ± 0.010 | 0.533 ± 0.014 | 0.520 ± 0.010 | 0.502 | 0.491 ± 0.014 |
| off view, 100–200 m | 5 | 12 240 (329) | 0.590 ± 0.025 | 0.592 ± 0.021 | 0.531 ± 0.017 | 0.511 | 0.541 ± 0.013 |
| | 0 | 4 365 (177) | 0.637 ± 0.036 | 0.534 ± 0.030 | 0.533 ± 0.030 | 0.482 | 0.476 ± 0.036 |

## Reading

- Control met: in view the trained h reads the side at 0.721 and the command follows at 0.765; the untrained
  network reads 0.465.
- Off view under 100 m the trained h reads the side at 0.682 ± 0.021 and 0.615 ± 0.012, against 0.483 and 0.516
  untrained (7 and 6 sd of the difference), close to its in-view level; the mean command is at chance
  (0.493 ± 0.012, 0.508 ± 0.004).
- 100–200 m: undecided (save_0 at 0.637 ± 0.036 on 177 tank-episodes).
- A first pass on 16 episodes per cell was within its own noise (untrained cells from 0.04 to 0.78) and is not used.

## Limits

- The label is the nearest living enemy, line of sight unchecked.
- A linear reading above the untrained network does not separate « sees the enemy » from « infers its side from
  the arena » (a tank near the border has its nearest enemy toward the centre, and the panorama gives the gun's
  world heading); not measured.
- One checkpoint, one training, side 550 only.

## Conclusion

On this save, under 100 m, « the network does not know where an off-view enemy is » is refuted and « it knows the
side and the turret command does not use it » is established, with the limit above.
