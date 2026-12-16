# Where the reserve goes on the base: fire at the decor shapes (2026-12-16)

Run 570, save_36 (985 k, bins 0–3 open), game rules unless said: 16 tanks + idle player, 8 matches
per side, seeds 0–7, deterministic, game shell economy. Step 1 of the plan « roots of the game
symptoms » asked for the start cue of the opening burst.

Instruments: `.claude/skills/game-match/scripts/void_fire.py` and `opening_fire.py` on the match
exports `outputs/train_570_ppo_liquid/matches/save_36_side{1000,500}` (binary `37d5f521`);
`.claude/skills/rl-hypothesis/scripts/centre_shape_fire.py` on the sampled probe export
`probes/save_36_side500_ep16_allframes` (train rules, 32 tanks, side 500, 16 episodes, frames).
The gun's line is judged on the enemy closest to its axis: miss = distance × sin(angle); void =
32 m or more.

## No opening burst on the base

| | side 1000 | side 500 |
|---|---|---|
| tanks firing 0–2 / 8 or more shells in the first 10 s | 0.59 / 0.19 | 0.34 / 0.52 |
| shells on the enemy (< 6 m) / beside (6–32 m) / void | 0.20 / 0.22 / 0.59 | 0.56 / 0.25 / 0.18 |
| of which with no enemy within 22.5° of the gun | 0.22 (2.25 per tank) | 0.10 (2.17) |
| armed time with the nearest enemy at 150 m or more | 0.81 | 0.41 |

- Shells per armed second with no enemy within 22.5°, by time since the start (0–10 / 10–30 /
  30–120 / 120–300 s): 0.180 / 0.099 / 0.048 / 0.011 at side 1000. The 32 tanks still armed with
  an empty field after 120 s: 0.044 / 0.030 / 0.019 / 0.011 — the fall is mostly the leaking tanks
  going dry. Side 500: 0.174 / 0.172 / 0.065 / 0.022, those 15 tanks 0.045 / 0.005 / 0.011 / 0.022.
- By time since the gun was last within 6 m of an enemy (side 1000): 0.345 / 0.161 / 0.057 / 0.024
  shell/s at < 1 / 1–3 / 3–10 / > 10 s (34 + 54 shells), 0.063 for tanks never yet in contact (200
  of the 288 shells).
- At equal distance of the nearest enemy the rate is the side's: 0.061 shell/s at 150–250 m at
  both sides; 0.074 / 0.098 with the turret turning against 0.026 / 0.035 still.
- Sampled probe, side 500: of the 15.8 shells a tank fires in its first 11 s, 0.90 shell leaves
  with nothing within 22.5°; `p_fire` ≥ 0.5 on 0.006 / 0.014 / 0.016 / 0.003 / 0.002 of those ready decisions
  at 0–1 / 1–10 / 10–30 / 30–60 / > 60 s.

## A shape in the centre of the view

The arena holds 120 decor shapes (30 spheres, cubes, tetrahedra, cylinders of half-size 2.5–10 m,
`BaseTanksEnvironment::reset_physics`); a shell on one pays nothing. Image proxy on the frames of
the sampled export: share of the central 60 × 60 px (about ±9°) covered by a saturated colour that
is not the ground's. Known answer: median 0.096 with an enemy on target under 100 m, 0.000 with
nothing in the field. Population: 15 055 ready decisions with no enemy and no wreck within 22.5°,
the gun not within 5° of an enemy over the last 3 decisions.

| centre covered | < 0.02 | 0.02–0.10 | 0.10–0.25 | 0.25–0.50 | ≥ 0.50 |
|---|---|---|---|---|---|
| decisions | 10 793 | 2 415 | 1 002 | 384 | 461 |
| mean `p_fire` | 0.029 | 0.070 | 0.108 | 0.125 | 0.083 |
| `p_fire` ≥ 0.5 | 0.001 | 0.020 | 0.074 | 0.052 | 0.035 |

- 0.65 of the decisions with `p_fire` ≥ 0.5 have the centre covered at 0.10 or more, against 0.12
  of all.
- With an empty centre the share is 0.001 in every time band from the first second to beyond
  60 s; with the centre covered 0.045 / 0.063 / 0.074 at 0–1 / 1–10 / 10–30 s (n 67 / 1 035 / 528),
  0.000 / 0.016 later (n 32 / 185). The time dependence of the fire at nothing is carried by the
  decisions with a shape in the centre.

## Diagnostic: the same matches without the shapes

« Diagnostic jetable, pas un remède. » Launch authorised by the developer, 07:47–08:03, GPU free.
Throw-away build of `6a2606ec` with `nb_shapes = 0` (scratch worktree, removed), exports
`matches/save_36_noshapes_side{1000,500}`. Rule stated before: the shapes are the cause iff the
void share falls well under 0.59 at side 1000 and the living tanks dry at 30 s under 0.40 ± 0.10.

| mean ± sd over 8 matches | 1000, game | 1000, no shapes | 500, game | 500, no shapes |
|---|---|---|---|---|
| shells into the void, share | 0.58 ± 0.11 | **0.23 ± 0.11** | 0.19 ± 0.08 | **0.15 ± 0.03** |
| shell/s with no enemy within 22.5° | 0.057 ± 0.023 | **0.006 ± 0.005** | 0.110 ± 0.127 | **0.043 ± 0.037** |
| living tanks dry at 30 s | 0.40 ± 0.10 | **0.15 ± 0.10** | 0.51 ± 0.11 | **0.33 ± 0.11** |
| living tanks dry at 120 s | 0.63 ± 0.13 | **0.25 ± 0.12** | 0.71 ± 0.12 | **0.65 ± 0.13** |
| armed at the end / tanks | 0.23 ± 0.12 | **0.54 ± 0.09** | 0.08 ± 0.07 | **0.16 ± 0.06** |
| hit / shell | 0.14 ± 0.05 | **0.29 ± 0.05** | 0.33 ± 0.03 | **0.40 ± 0.03** |
| hits / tank | 1.52 ± 0.81 | **2.98 ± 1.27** | 7.27 ± 1.52 | **9.09 ± 1.77** |
| kills / tank | 0.07 ± 0.07 | **0.16 ± 0.09** | 0.42 ± 0.08 | **0.58 ± 0.14** |
| tanks without a hit | 0.82 ± 0.08 | **0.66 ± 0.13** | 0.34 ± 0.10 | **0.23 ± 0.09** |
| shells fired / tank | 10.4 ± 1.7 | 10.1 ± 3.3 | 21.6 ± 3.0 | 22.7 ± 3.2 |
| armed time within 5° of a target | 0.29 ± 0.07 | 0.26 ± 0.07 | 0.25 ± 0.12 | 0.28 ± 0.09 |

- Rule met at side 1000: void share, dry at 30 / 60 / 120 s, armed at the end, hit / shell,
  hits / tank and tanks without a hit move beyond both sds; kills / tank within them.
- Side 500: dry at 30 s, armed at the end, hit / shell, hits / tank and kills / tank beyond both
  sds; dry at 60 s (0.56 vs 0.60) and at 120 s, void share, tanks without a hit within.
- Left without the shapes at side 1000: 2.1 shells per tank into the void, 0.16 of the shells
  toward an enemy within 22.5° at 360–535 m, dry at 30 s 0.15.

Reading: on the base, the reserve of the developer's setting is spent on the decor shapes. The
start cue the plan looked for is not established: the fire at nothing follows a shape in the gun's
view and its fall with time is selection. Not measured: why a shape triggers the fire (what in the
image, at which stage of the network), and the same without shapes at training time — the policy
never saw an arena without them. Removing the shapes also removes their cover and their obstacle.

## Why the shapes are fired at: the image tells them from a tank, the policy's features less (2026-12-16)

The developer: « pourquoi n'apprend-il pas à omettre les formes pour se concentrer sur les tanks ?
Il y est déjà arrivé je suis quasi sûr ».

Cost. A shell on a shape, on the ground or in the air pays 0 and takes one shell, the same
(`JoltEnemyTank::get_reward`, `on_shell_contact`: reward and refund on a tank part only). At equal
cost the policy is sure of firing (`p_fire` ≥ 0.5) on 0.001 of the decisions with an empty centre
and 0.060 with a shape in it: the cost does not set them apart.

Across the saves of 570, game rules, side 1000 (`void_fire.py`, existing matches): void share
0.61 / 0.61 / 0.59 / 0.56 at saves 9 / 19 / 36 / 56 (250 k → 1.5 M), shell/s with no enemy within
22.5° at 30–120 s 0.040 / 0.032 / 0.048 / 0.047. Training does not reduce it.

Readout, instrument `.claude/skills/rl-hypothesis/scripts/shape_vs_tank_readout.py` (97 s, GPU) on
`probes/save_36_side500_ep16_allframes` (train rules, side 500): 1 847 ready decisions with a
shape in the centre and no enemy within 22.5°, against 3 474 with the gun within 2° of an enemy
under 100 m; AUC out of fold by episode (4 folds), 30 epochs for the image readers. Known answer:
a reader trained on shuffled labels reads 0.507.

| reader of « tank » against « shape » | AUC |
|---|---|
| the policy's `p_fire` (0.697 against 0.060 at 0.5 or more) | 0.925 |
| linear readout of the main-view encoding (256) | 0.950 |
| linear readout of the input of the action heads (128) | 0.963 |
| the main-view architecture trained on the labels, whole frame, 4 k frames | 0.938 |
| a small network trained on the labels, central 96 × 96 px | **0.989** |

- Image reader against the head-input readout: +0.026, sd over a bootstrap of episodes 0.008.
- Shapes ranked above the 5 % least tank-like tanks: 0.068 by the image reader, 0.169 by the
  policy's readout.
- The policy's sure fire at a shape follows its own features: 0.006 / 0.009 / 0.024 / 0.199 by
  quartile of its readout, 0.026 / 0.063 / 0.056 / 0.093 by quartile of the image reader.
- Of the 110 shape decisions with `p_fire` ≥ 0.5, the image reader ranks 0.891 under that
  threshold, the policy's readout 0.255.

Reading: « the image cannot tell a shape from a tank » is refuted for most of the shapes fired
at; the policy's vision does not extract what the image holds. Not separated: a vision trained by
the reward alone, against few shapes met in training (the shapes are spread over a fixed
2000 × 2000 m square: about 7.5 inside a side-500 arena, 30 inside side 1000; every tank part and
shape draws an independent uniform colour). Scope: one checkpoint, labels from the image proxy,
train rules; that the fire stops when the features separate them is not measured.

Other runs, game rules, side 1000, 16 tanks, 8 matches, one seed per run (`void_fire.py`, existing
matches; void includes wrecks, no match without shapes for them):

| checkpoint | void share | shells / tank | hit / shell |
|---|---|---|---|
| 570 s36 (base) | 0.59 | 10.4 | 0.145 |
| 557 s14 (twin of 558 without the mask) | 0.56 | 11.0 | 0.187 |
| 560 s14 (same CNN as 558, mask unsupervised) | 0.67 | 11.6 | 0.092 |
| 558 s14 (main-view mask supervised on enemy footprints) | **0.18** | 7.9 | 0.244 |
| 558 s21 | **0.12** | 5.4 | 0.297 |
| 559 s21 (same mask) | **0.15** | 10.4 | 0.269 |

The two runs with a supervised view are the only ones read that fire little into the void with
an open trigger. They also differ from the base by the refill at empty reserve, the uniform spawn
and the encoder: that the supervision is the reason is not established.

## The fire at a shape, per encounter, across the saves (2026-12-16)

Two leads left by the readout above: a vision trained by the reward alone, against too few shapes
met in training. Rule stated before the launch: if encounters are what is missing, the share of
sure fire at a shape falls from save_9 to save_56 (6 times the training) by 2 sd or more; if the
reward alone does not teach it, it stays flat.

Sampled probes with frames (train rules, 32 tanks, `--frames_every 2`; binary `build/` of
2026-12-16 00:22, built from the tree of `b32c5a84` three minutes before its commit — the gun
command's source and object are dated 00:20 and 00:21 — so the linear command; the launcher dates
it `10f63102` and its inference diff with the run's `37d5f521` is then a reformat),
launch authorised by the developer, 08:39–09:21, GPU free; exports
`probes/save_{9,19,56}_side500_shapes24` (24 episodes), `save_36_side500_shapes12` (12),
`save_36_side1000_shapes4` (4, `--frames_every 4`); frames deleted after reading, covers kept in
`<prefix>_centre.csv`. Reading `centre_shape_fire.py`: share of ready decisions with `p_fire` ≥
0.5, ± sd over a bootstrap of episodes. Known answer: save_36 side 500 reads 0.088 ± 0.021 on the
new export against 0.060 ± 0.007 on `save_36_side500_ep16_allframes` (1.3 sd; the rule announced
0.06–0.07 without its noise, the developer chose to continue).

| side 500 | save_9 (243 k) | save_19 (513 k) | save_36 (985 k) | save_56 (1 513 k) |
|---|---|---|---|---|
| shape in the centre, no enemy in the field (↓) | 0.211 ± 0.037 (n 279) | 0.110 ± 0.015 (n 1 055) | 0.066 (n 2 360, both exports) | **0.058 ± 0.016** (n 2 826) |
| mean `p_fire` there (↓) | 0.351 | 0.142 | 0.105 / 0.155 | **0.071** |
| empty centre (↓) | 0.032 ± 0.005 | 0.007 ± 0.001 | **0.001 / 0.004** | 0.009 ± 0.002 |
| tank on target under 100 m (↑) | **0.843 ± 0.017** | 0.754 ± 0.017 | 0.694 / 0.713 | 0.761 ± 0.021 |

- save_9 → save_56: −0.153, sd of the difference 0.040 (3.8 sd), monotonic; save_36 → save_56:
  −0.008 ± 0.017, within noise.
- save_36 at side 1000: 0.072 ± 0.030 (n 209), the same as at side 500; tank on target 0.659 ±
  0.135 (n 44).
- Game matches at side 1000 do not show the fall: shells into the void per tank 7.0 / 6.2 / 6.1 /
  7.7 at saves 9 / 19 / 36 / 56. A reserve of 10 shells is spent on the shapes at either rate over
  a 300 s match; early dryness moves (tank-matches dry within 10 s 0.20 / 0.24 / 0.12 / 0.14).

Reading: the rule is met — the policy does learn, by the reward alone, to hold its fire at a
shape, 3.6 times less per encounter at 1.5 M than at 243 k. « The reward alone teaches nothing
about the shapes » is refuted up to save_36; from save_36 to save_56 the fall is within noise.
The level reached, 0.06 per encounter, still empties the reserve of side 1000, where the tank
spends minutes with shapes and no enemy near. Scope: train rules, sampled, one seed; the count of
encounters per save is not measured.

## What the shapes weigh under train rules: shells, empty reserve, levels (2026-12-16)

Left open above: the count of encounters. Read on the same exports, over every decision of their
CSV (`centre_shape_fire.py`, last three lines per export; frame sampling scaled back; ± sd over a
bootstrap of episodes; train rules, 32 tanks, sampled actions, one seed). Known answer: the shells
counted on `save_36_side1000_shapes4` are the 1 843 of the probe's log, and the shares of sure fire
above are reproduced.

| | s9 side 500 | s19 side 500 | s36 side 500 (two exports) | s56 side 500 | s36 side 1000 (4 episodes) |
|---|---|---|---|---|---|
| shells per tank-episode | 18.0 | 24.2 | 25.5 / 24.3 | 24.2 | 14.4 |
| of them, with a shape in the centre and no enemy in the field (↓) | 0.015 ± 0.003 | 0.017 ± 0.003 | 0.018 ± 0.002 / 0.017 ± 0.002 | 0.022 ± 0.003 | 0.050 ± 0.018 |
| the same, shells per tank-episode (↓) | 0.27 | 0.41 | 0.45 / 0.42 | 0.52 | 0.72 |
| of them, with no enemy and no wreck within 22.5° (↓) | 0.112 ± 0.006 | 0.070 ± 0.005 | 0.058 ± 0.003 / 0.057 ± 0.004 | 0.081 ± 0.005 | 0.186 ± 0.025 |
| tank-episodes that run dry | 0.921 | 0.677 | 0.641 / 0.592 | 0.622 | 0.914 |
| decisions with the gun within 2° of an enemy under 100 m spent with an empty reserve | 0.780 | 0.756 | 0.630 / 0.716 | 0.863 | 0.897 |

- The shapes take 0.015–0.022 of the shells at side 500 at every save, 0.27–0.52 shell per
  tank-episode, not falling from save_9 to save_56 while the share of sure fire per encounter falls
  3.6 times: the tank meets more shapes as the episodes lengthen (ready decisions with nothing in
  the field 0.17 → 0.28 of the ready ones, a shape in the centre 0.016 → 0.036).
- The reserve is empty under train rules too: 0.59–0.92 of the tank-episodes run dry and 0.63–0.90
  of the decisions with a tank on target under 100 m are spent dry. « A shell lost on a shape
  costs nothing in training because the reserve never empties » is refuted; the shells that empty
  it there leave toward tanks (0.61–0.82 of the shells with an enemy within 5°).
- The fire at a shape is not tied to the episode's start at save_36: sure fire with a shape in the
  centre 0.045 / 0.063 / 0.074 at decisions 0–10 / 10–100 / 100–300 (n 67 / 1 035 / 528, side 500,
  all frames), empty centre 0.001 throughout. At save_56 the first 10 decisions read 0.312 with a
  shape (n 77) and 0.106 with an empty centre (n 838).
- Levels (`curriculum.cpp`, geometric bounds of the side: 250 / 334 / 445 / 595 / 794 / 1 060 /
  1 414; run's `metrics.csv`): at save_36 (985 k) four levels are open, sides 250–794, mean side of
  the last 30 k 468; the level that holds the game's side 1000 (794–1 060) opens at 1 371 k. The
  120 shapes are spread over a fixed 2 000 × 2 000 m square whatever the side
  (`arenai_core/src/environment.cpp`): 0.23 shape per tank inside a side-500 arena of 32 tanks,
  1.9 inside the game's side 1000 with 16 tanks, 8 times more.

Reading: in what the training sees, the shapes are one shell in fifty; the same share of sure
fire per encounter meets 8 times more shapes per tank in the game. Not established: that this
weight is why the fall stops at 0.06 (a lead: no variable was changed), and what credit the
decision to fire at a shape receives. Scope: probe at fixed sides 500 and 1000, not the training's
own rollouts; the shape is the image proxy.

## The credit of firing at a shape (2026-12-16)

Left open above: what credit the decision to fire at a shape receives. Never read on any run
(agent `archivist`: fire credit exists by gun line to the enemy only —
`probes/save_36_reward_batch.md`, `probes/save_36_muzzle_weight.md`; the critic's price of a shell
on 571 save_48 only, cubic gun command).

Instrument `.claude/skills/rl-hypothesis/scripts/shape_fire_credit.py` on the exports of the two
sections above (train rules, 32 tanks, sampled actions, one seed; no launch). Credit = slope of the
trainer's advantage on `fire − p_fire` over ready decisions — the gap between firing and holding,
in sd of the advantage over the export; advantage = GAE (γ 0.998, λ 0.95) of the reward ÷ σ_R on
the exported `value`, as `LiquidPpoTrainer::compute_gae`; ± sd over a bootstrap of episodes. Cells:
a shape in the centre (covered ≥ 0.10) and an empty centre (< 0.02), both with nothing in the
field; a tank on target under 100 m. The empty centre is the reference at equal cost: a shell that
pays nothing, where the policy holds its fire.

Rule stated before the reading, at save_36 side 500:

| reading | slope with a shape | slope with an empty centre |
|---|---|---|
| A — the credit says hold, as for an empty centre | < 0 beyond 2 sd, within 2 sd of the empty centre's | < 0 beyond 2 sd |
| B — the credit charges the void and not the shape | within 2 sd of 0, or above | < 0 beyond 2 sd |
| C — no shell into nothing is charged | any | within 2 sd of 0 |

Per rollout of 9 600 decisions, the slope's t on the cell's count there: under 1, a rollout cannot
read it; 2 or more, it can. Known answers, stop if not met: the shells counted are the `fired` of
the rewards file; firing with a tank on target is paid (slope > 0 beyond 3 sd; earlier readings
+3.1 se critic-free, +5.7 se at hit probability > 0.5); `fire − p_fire` shuffled inside a cell
reads within 2 sd of 0.

Known answers: the shells counted equal the `fired` of the rewards file on the four exports that
carry it; shuffled, every cell reads within 2 sd of 0; the tank on target reads +4.6 / +3.4 /
+2.9 / +0.2 sd at saves 9 / 19 / 36 / 56 — met at saves 9 and 19, short of the 3 sd announced at
save_36, not met at save_56. The reading went on past the stop: the saves were read whole.

| side 500, fire − hold, sd of the advantage | s9 (24 ep) | s19 (24) | s36 (28, two exports) | s56 (24) |
|---|---|---|---|---|
| shape in the centre: decisions / shells | 279 / 96 | 1 055 / 140 | 2 360 / 269 | 2 825 / 183 |
| shape in the centre | −0.219 ± 0.149 | −0.087 ± 0.233 | +0.024 ± 0.100 | +0.071 ± 0.179 |
| empty centre | −0.068 ± 0.063 | −0.028 ± 0.129 | −0.211 ± 0.085 | +0.215 ± 0.179 |
| tank on target under 100 m | +0.422 ± 0.091 | +0.317 ± 0.093 | +0.230 ± 0.080 | +0.030 ± 0.122 |
| shape − empty | −0.151 ± 0.172 | −0.059 ± 0.247 | +0.235 ± 0.116 | −0.145 ± 0.209 |
| in 9 600 decisions: shape decisions / shells at a shape | 30 / 10.4 | 60 / 7.9 | 69 / 8.7 | 95 / 6.2 |
| t of the slope on that count: shape / empty / tank | −0.48 / −0.35 / +1.04 | −0.09 / −0.05 / +0.54 | +0.04 / −0.43 / +0.43 | +0.07 / +0.22 / +0.03 |

- Rule at save_36: reading B by the letter — shape within 2 sd of 0, empty centre −2.5 sd, gap
  +0.235 ± 0.116 (2.0 sd), the two exports agreeing (+0.014 / +0.026, −0.208 / −0.212) — at the
  limit of the instrument (known answer 2.9 sd). It does not hold at the three other saves, where
  the empty centre is within 2 sd of 0 (reading C) and the gap changes sign.
- The four saves weighted by their variance: shape −0.035 ± 0.072 (6 519 decisions, 688 shells),
  empty centre −0.086 ± 0.046, gap +0.051 ± 0.085. The shape's credit is bounded within −0.18 /
  +0.11 at 2 sd, against +0.23 to +0.42 for the tank on target at saves 9–36: the reading cannot
  tell « charged as the empty centre » from « not charged ».
- A rollout of 9 600 decisions holds 30–95 decisions with a shape in the centre and 6–10 shells
  fired at one; no cell of fire at nothing is readable there (|t| ≤ 0.5), the tank on target
  reaches t 1.04 at save_9 and 0.03 at save_56.
- Over 10 decisions only (the rewards of 1 s and the critic 1 s later), save_36: shape +0.076 ±
  0.111, empty centre −0.248 ± 0.068 (−3.6 sd), tank +0.276 ± 0.079. Critic-free return to the end
  of the life: within 2 sd of 0 in the two cells at every save, except the shape at save_56,
  +1.66 ± 0.55 (one cell of ten, not explained).
- Side 1000, save_36, 4 episodes: shape −0.147 ± 0.202 (209 decisions, 21 shells), empty centre
  +0.174 ± 0.131, tank on target not readable (166 decisions).

The trigger's own layer (a linear map of the 128 inputs of the action heads; `p_fire` rebuilt from
the features and `actor.pt` to 0.00000), `save_36_side500_ep16_allframes`, 80 380 ready decisions,
16 episodes: change of the trigger's logit on the mean decision with a shape in the centre under
the layer's policy gradient, in units of the whole change with a tank on target (1.000 ± 0.334).

| the gradient comes from | shape decisions | empty centre | tank on target | every other ready decision | whole |
|---|---|---|---|---|---|
| change on a shape decision | +0.006 ± 0.032 | −0.172 ± 0.072 | +0.234 ± 0.154 | +0.673 ± 0.445 | +0.741 ± 0.413 |
| change on an empty-centre decision | +0.004 ± 0.036 | −0.191 ± 0.086 | +0.204 ± 0.134 | +0.567 ± 0.425 | +0.583 ± 0.401 |

Reading: the decision to fire at a shape receives no credit this reading can tell from zero, at
any save, and its own decisions weigh 0.006 ± 0.032 of what moves the trigger on a shape in the
last layer: that step comes from the other decisions, through the shared weights, and is the same
on a shape as on an empty centre within noise. Not established: that the credit is null (a charge
of the size read on the empty centre fits inside the bound); what holds the fire with an empty
centre and not with a shape — the layers under the trigger's are not read. Scope: train rules,
fixed sides, sampled probes not the training's rollouts, one seed, the shape is the image proxy;
the last-layer step is the plain gradient, one save, one export.
