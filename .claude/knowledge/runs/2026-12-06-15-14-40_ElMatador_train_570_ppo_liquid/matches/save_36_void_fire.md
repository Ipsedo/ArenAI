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
