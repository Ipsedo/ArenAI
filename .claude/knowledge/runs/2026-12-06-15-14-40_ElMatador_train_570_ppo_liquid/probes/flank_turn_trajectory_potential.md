# A half / half + an aim potential on the real trajectory, replayed on 570 (2026-12-16)

Removal test T1 of plan `2026-12-16_dense-reward`, stated by the developer: A « moitié / moitié », a potential « à
chaque frame sans biaiser son objectif premier », enemies « une sorte de moyenne selon leur distance » (nearest,
p = 1, p = 2 read side by side), weight « c ajusté au retour ». Instrument
`.claude/skills/rl-hypothesis/scripts/flank_turn_potential_replay.py` (26 s, no launch), exports side 500 saves
9 / 19 / 36, cells and rule of `flank_turn_hit_pay_redistribution.md`; credit on the critic-free λ-return.

**Nothing stated passes. At c\* the potential moves no cell; the nearest-enemy potential credits the turn from c ≈ 10
and keeps the aligned shot up to c ≈ 3, no weight read does both. A adds nothing to the turn at any weight and takes
the aligned shot's credit (save_9 +2.8 → +0.8 se, save_19 +0.7 → −0.2).**

$\Phi = -\frac{1}{\pi}\sum_j w_j\,\varepsilon_j$ over the other living tanks, $\varepsilon_j$ the 3D angle between the
gun axis and the launch direction of the ballistic arc to $j$'s chassis continued at its velocity (low arc if it clears
the height map, else high arc, else $\pi$; decor shapes not modelled), $w_j$ = 1 on the nearest, or
$d_j^{-p} / \sum_i d_i^{-p}$. Shaping $c\,(\gamma\Phi'(1 - \text{end}) - \Phi)$, $c^\ast$ the slope of the run's
discounted return on $\Phi$: nearest 0.63 / 0.59 / 1.03, p = 1 0.71 / 0.18 / 1.69, p = 2 0.75 / 0.23 / 1.72 at saves
9 / 19 / 36.

## Nearest-enemy potential added to the run's reward, all episodes, se

| cell | save | run | c\* | c 3 | c 10 | c 30 | alone |
|---|---|---|---|---|---|---|---|
| turn 0–60 | 9 | +0.6 | +0.9 | +2.4 | +3.7 | +3.8 | +3.7 |
| turn 60–100 | 9 | −0.8 | +0.4 | +3.6 | +6.4 | +7.0 | +7.1 |
| aligned shot < 100 m | 9 | **+2.8** | +0.7 | +2.3 | +0.8 | −0.1 | −0.6 |
| turn 0–60 | 19 | −1.3 | −0.2 | +1.6 | +4.4 | +5.0 | +5.1 |
| turn 60–100 | 19 | +0.2 | +1.5 | +5.4 | +8.8 | +9.3 | +9.3 |
| aligned shot < 100 m | 19 | +0.7 | −0.2 | +0.9 | +0.8 | +0.5 | +0.3 |
| turn 0–60 held | 36 | −0.4 | −0.3 | +1.1 | +2.8 | +3.1 | +3.2 |
| turn 60–100 held | 36 | +2.5 | +3.1 | +3.4 | +3.6 | +3.2 | +2.8 |
| aligned shot < 100 m | 36 | +3.8 | +3.0 | +3.9 | +2.2 | +0.6 | −0.2 |

c\* column: with A half / half. A + nearest at c 10 equals the run's reward + nearest at c 10 on the turn (±0.5 se) and
is below it on the aligned shot (save_36 +1.4 vs +2.2). The distance-weighted means (p = 1, p = 2) credit the turn less
than the nearest at every weight, pass nothing even alone. The corrected fine lay one step passes under no reward.

- The earlier reading « a potential does not credit the turn » holds at $c \le c^\ast$ (here and 570 save_36 at scale
  1); with the real trajectory on the nearest enemy it fails from c ≈ 3.
- Confound of every T1 reading: critic-free return; in training a critic that learns the shaped return absorbs the
  potential (570, GAE + F = GAE alone at scale 1).
- Not read: a weight between 3 and 10.
