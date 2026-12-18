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

## A dense reward in place of the event reward: what was trained, five candidates (2026-12-16)

Asked by the developer (« Des idées d'abord »; the event pay « un legacy de l'ancien reward »
that « essaie de représenter des buts du jeu »). Sources: agent `archivist` (read-only, nothing
launched), agent `idea-scout` (blind to the reward and to the archive; designs, nothing measured).
`R570` = `K/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid`, `R574` =
`K/runs/2026-12-13-21-52-42_ElMatador_train_574_ppo_liquid`.

**A game training whose whole reward is dense, with no event term, was never done: every reward
read (7 commits of 608 on the reward files) holds a hit and a death term.**

| what replaced the event pay | runs | result |
|---|---|---|
| hit pay → landed-shell bell; kill, received, death kept | 574 | game save_20 side 500: dry at 30 s 0.04 ± 0.06, hit / shell 0.55 ± 0.06, kills / tank 0.32, 0 impacts on the idle player (cubic command; bell potential × 3 beside it) |
| hit → predicted hit paid at the fire decision | 485 | no result recorded |
| hit and per-shell aim centred on a running mean | 477, 481–484 | 481: fire 0.56 → 0.004 / s in 50 k |
| canon heads credited by a potential alone, events for the other heads | 509, 510, 513–522, 544–549 | 8 of 8 reach side 1000; game 546 save_20 hits / tank 2.4 / 5.4 against 552 save_41 4.8 / 9.3 |

Every other dense form of the table above sat beside the events; the miss-distance term removed
2026-11-06 too (`e78fd82d`). Never trained as a reward: the enemy kept in the field of view, the
time on target, a search bonus, a health differential or a survival per decision; no approach or
distance term since run 293. The one dense form inside the GAE and the critic on the base's
environment is 567 (potential × 0.3): save_32, off-field turn credit −0.009 / +0.002 at λ 0.95,
absorption by the critic not read, label « vise et touche de loin », « vide sa réserve très
vite ».

Candidates. $e$ = angle of the gun axis off the ballistic firing solution on a visible enemy (lead
included), $\theta = \arctan(R / d)$ the angle inside which the shell hits ($R$ tank half-size, $d$
range), aim level $\ell = \ln(\pi / \max(e, \theta)) / \ln(\pi / \theta)$, maximum over the
enemies in line of sight, 0 with none; $n$ shells left; $h$, $k$, $b$, $x$ = hits landed, kills,
hits received, death at the decision; $H$, $K$, $B$, $X$, $c$ constants.

| # | reward per decision | closest trained | read against it | never measured |
|---|---|---|---|---|
| 1 « ennemi tenu sous le canon » | $[n > 0]\,c\,\ell + H h + K k$ | 575 (income at every decision, no armed gate, 2 m bell, events kept): game save_11 side 500 dry at 30 s 0.65 ± 0.09 against 0.33, label « désastreux » at save_41, three changes confounded; 562: the maximum over enemies in sight saturates (mean 0.20 at every save), « balaie sans cesse » | 570 save_36, the armed simulated-shot note alone (bell): turn +1.4 / +0.3 / +1.6 se, fine lay +1.1 / +0.4 / +1.1 (`R570/probes/save_36_dense_shot_shell_cost.md`); a pay « while the tank holds a shell » charges the trigger at save_0 (−2.0 to −2.6 se) | the log profile on one combined angle with a range-dependent floor; an armed-gated income in a game training |
| 2 « chaque degré gagné vers le tir » | $H h + K k - B b - X x + c\,[\gamma \ell' - \ell]$ | 472, 473, 486–507, 523 / 524, 561–563, 567 | 567 save_32: turn credit above, ≤ 0.013 at infinite scale; 570 save_36: GAE + F equals GAE alone at scale 1 (`R570/probes/save_36_nearest_potential.md`) | a trained log profile; a potential with the lead |
| 3 « chaque obus noté à sa distance de passage » | $c \sum_s \ell^\ast_s$ over the shells ending their flight, $\ell^\ast$ judged at the firing decision in hindsight | 574 (row above) | mean shot paid above 0 ⟹ dump (478, 483), under 0 ⟹ extinction (465, 471, 487); 570 save_36: the bell alone charges no bad shot and no pair credits the turn or the lay; 571 save_48: no shell-attached variant credits the turret | — |
| 4 « secondes jusqu'au coup au but » | events $+ \gamma\Phi' - \Phi$, $\Phi = c\,[n > 0]\,\gamma^{T / 0.1\,s}$, $T$ the shortest drive + turn + shell flight to a hit | none | turret part: time-to-lay potential replayed on 571 save_48, turn +1.5 / +1.9 / +0.1 se, fine lay ≤ 1.3 se (`R574/probes/limit_dense_credit.md`, cubic). Approach oracle, 550 save_28, game side 1000: hits / tank 5.22 ± 1.66 → 7.73 ± 1.19, kills / tank 0.23 → 0.50 (`K/comparisons/2026-11-25_game-funnel-no-approach.md`) | any potential with the drive since run 293; the sampled drive command is not in the probe export |
| 5 « qui tient qui » | $c \sum_j ([n > 0]\,\ell_j - [n_j > 0]\,\ell'_j) + H (h - b) - X x$, $\ell'_j$ the level of enemy $j$ on the tank | none | hit + received as the whole reward, 571 save_4 / 573: turn and lay under 2.5 se | the $-\ell'_j$ term; whether an enemy's lay on the tank is readable from the inputs |

- The log profile was coded (`68293724`) and replayed on 561 save_33, never trained: constant
  credit per halving; its drowning of the yaw credit came from an elevation term with its own
  0.5° floor (elevation jitter 0.87° per step). A flat top inside the hit radius was trained and
  removed 2026-11-14 (« no aim gradient under ~1.7° at 100 m », 509–513). 570 save_36 fires at a
  true combined error of 2.2–2.9° (median, `R570/probes/save_36_far_cause.md` §14).
- Against the scout's « no reward reaches the swing if it is sampled noise »: on 570 save_36 the
  mean action swings as much (sign flips 0.56 against 0.59) and the mean command corrects 1.8 ×
  the yaw error per decision (§16).
- Against « the flank turn is out of the panorama's reach »: the turn is absent under 60 m, where
  the tank spans 22 px (yaw command toward / away from a flank enemy 0.42 ± 0.03 / 0.39 ± 0.06,
  570 save_36 in game, `K/runs/2026-12-14-18-45-18_ElMatador_train_575_ppo_liquid/matches/save_41.md`).

## One idea per problem: idea-scout round 3, read against the archive (2026-12-16)

After round 2 failed (`R570/probes/dense_round2_replay.md`), the developer: « il y a plusieurs problèmes et donc
plusieurs corrections / solutions à envisager ». Three scouts, one per problem, every lever open under the standing
refusals; agent `archivist` read each. Nothing measured or trained here.

| problem | idea | archive |
|---|---|---|
| gun laying | range duels: 1v1 training episodes at distance bands with a clear line, reward unchanged | never done; no refusal |
| gun laying | one-step counterfactual credit of the canon axes (mean-command lay error) | close to 509/510 (gun within 5° 32 % vs 21 %, removed 11-22); separate credit refused 11-24 / 12-06 |
| gun laying | per-shot credit of the canon axes (hit − rate at range) | close to 477 / 481 / 541: trigger mute or extinct; same refusals |
| flank turn | income on alignment with the nearest enemy | replayed: turn +2.0 to +6.9 se, aligned shot charged at s19 (−2.7 se); non-potential aim reward refused 11-11 |
| flank turn | hit pay redistributed to the decisions that closed the angle (3 s) | never tried; brushes 11-11 by effect |
| flank turn | GAE λ 0.98–0.995 | refuted by replay: at γ = λ = 1 turn +0.9 / −0.9 / +1.1 se (571 M6) |
| flank turn | AR(1) yaw noise (≈ 1 s) | tried 533–538: white noise as good, removed 11-19 |
| reserve | decor at game density per tank | never trained; shapes are 120 uniform on a fixed 2000 m square: 0.23 per tank at training side 500 / 32 tanks vs 1.9 in the game at side 1000 / 16; without shapes in game void 0.58 → 0.23, dry at 30 s 0.40 → 0.15; no refusal |
| reserve | potential « a shell fired now would hit a tank » | close to 561 (hit / shell 0.27 vs 0.17, dry at 30 s 0.28 vs 0.57); aim potential not restored on the base (12-16) |
| reserve | whole-match horizon (γ → 1, no truncation) | 572 γ 0.9995: no reserve effect at save_24; held reserve worth +0.60 at γ 1 vs +0.24 |
| reserve | placement reward, hit pay removed | win reward removed 11-06 without measurement; never trained without a hit term |

Rates read for the scouts (`arenai_model/include/arenai_model/constants.h`): turret 180°/s (18° per decision), gun
72°/s, ± 36°. Training episode: 32 tanks, ends all dead, all dry with no shell in flight, or 180 s (570 CSV 30–33 s);
match: 16 tanks + idle player, 300 s. Probe exports carry no shape positions.

## Round 4: five idea-scout designs for the four symptoms, read against the archive (2026-12-18)

The developer: « j'aimerai qu'on essaie plusieurs corrections mais je sèche ». One scout, blind to the reward, network
and curriculum, briefed with the game criteria, the four symptoms, the measured facts (580's off-target trigger at
s7 excluded: a training-stage artefact, `R580/probes/trigger_level_cause.md`) and the world's rules; agent `archivist`
read each idea. The developer kept A for a plan.

| idea | design | archive and measurements |
|---|---|---|
| **A, train in the game's world** | spawn at the game's tank count and spacing from the start (16–17 tanks, sides 500 / 1000), no spacing curriculum, decor at game density (≈ 1.9 shapes per tank near the fight) | open; pieces tried alone (below); no refusal |
| B, trigger as a supervised hit predictor | head trained by cross-entropy on each shell's outcome, fire iff predicted hit ≥ 0.5 | supervision refused 2026-12-16, network change refused 2026-12-13; close to the shot-value head of 539–542 (AUC 0.78–0.83, hit underestimated 2.5–4×, removed 11-22) |
| C, gun commanded in angle | world-frame yaw / elevation setpoint, signed-square scaling | absolute angle command refused 2026-09-24 (411 / 413 / 421 / 505–506); world-frame hold already in `gun_laying.h` (1e171bbf) |
| D, fine target position to the heads | spatial soft-argmax keypoints from a mid-network map, concatenated to the heads' input | network change refused 2026-12-13 with this evidence; close to 553 / 558 / 560 (soft-argmax at the CNN end, removed 11-25 / 11-30) |
| E, sampled trigger in game | fire ~ Bernoulli(p) in game instead of p > 0.5 | refuted by existing readings: on trained saves deterministic fire ≤ sampled (570 s36 off axis 0.017 vs 0.046, code audit 12-17); sampled empties more (571 s48 emptied by 30 s at side 1000 0.75 vs 0.50) |

Most opposed (scout): A (the shape fire is untrained because the situation is rare) against B (untrained however
frequent, the per-shot return credit is noise); separated by the per-shot credit of firing at a shape in rollouts of
the reference policy at game decor density: beyond −2 se supports A, ≈ 0 ± 0.07 supports B.

### Idea A, as stated by the scout

- Mechanism: the game is mostly made of three situations — nearest enemy far, the only near enemy on the flank with
  nothing ahead, a decor shape in the gun's view. Training at 32 tanks on sides 250–794 m with 8× fewer shapes rarely
  shows them, so their share of the gradient is small; the agent can read them (shape vs tank AUC 0.963 at the heads'
  input, flank side AUC 0.76 under 60 m) but does not act on them. Frequent, their credit adds up.
- Design: per episode $N$ = the game's tank count (16 + 1), $L \sim \mathcal{U}\{500, 1000\}$ the spawn square side
  (m), $\rho_{\text{decor}} = \rho_{\text{game}} \approx 1.9$ shapes per tank near the fight; no curriculum on spacing.
- Reaches S4 (shape fire charged more often), S1 (far-nearest states the bulk of training), S3 (flank-only states
  frequent), through one link: how often each situation is met.
- At its limit it leaves the aimed far misses (vision output blurs the target to 2.2° / 5.3° at 100–200 / 200–400 m).
- Needs: a spawn rule at the game's count and sides, a decor density in training, more rendering per enemy met.

### Measured for A

- [measured] Flank-only situation (nearest enemy 45–135° off the gun, none within 22.5°), probe decisions from step
  10: under 60 m 0.006 / 0.025 / 0.009, under 100 m 0.046 / 0.060 / 0.063 (570 s36 side 500, 571 s24 side 300, 580 s11
  side 550; 351 / 2013 / 154 decisions under 60 m). The scout's rarity test (≥ 10 % refutes) does not refute A on S3.
- [measured] Premise check, 570 save_36, training rules (probe 32 tanks side 500, from step 10) against game rules
  (match exports, living tanks; 16 tanks sides 500 / 1000, and 32 tanks side 320), `game_situation_shares.py`
  (2026-12-18):

  | share of decisions | probe 32 t, 500 | match 32 t, 320 | match 16 t, 500 | match 16 t, 1000 |
  |---|---|---|---|---|
  | flank-only, nearest under 60 m | 0.006 | 0.021 | 0.002 | 0.002 |
  | flank-only, nearest under 100 m | 0.046 | 0.058 | 0.017 | 0.018 |
  | nearest beyond 100 m | 0.411 | 0.495 | 0.694 | 0.898 |
  | nearest beyond 150 m | 0.071 | 0.225 | 0.353 | 0.709 |

  n = 56 k / 143 k / 226 k / 354 k decisions. The flank-only situation is 2.6–3× rarer in the game than in training:
  A's mechanism is refuted for S3. The far nearest enemy is 1.7–2.2× (beyond 100 m) and 5–10× (beyond 150 m) more
  frequent in the game: A's mechanism stands for S1. Shape in the gun's view: not read (match exports carry no shape
  positions). Not separated: the matches are played by the agent itself (deterministic, no refill), so its movement
  shapes the geometry.
- Not measured: the per-shot credit of firing at a shape at game decor density — the probe has no decor-density
  option any more (`shape_fire_credit.py` reads 570 exports at training density only: −0.035 ± 0.072).

### Pieces of A already trained alone

| piece | run | result |
|---|---|---|
| decor at game density per tank, curriculum kept (crowded at side 250) | 576 / 577 | training flat (row 24 hit 0.034); 578, decor back on the 2000 m square, learns (0.134); removed 2026-12-16 |
| no spacing curriculum: sides 250–1414 uniform from the start | 566 | hit 0.011–0.018 over 54 k, ≈ 80 k behind 565; the opening-frontier rule replaced it (validated 2026-12-03) |
| all sides from the start, void fire read | 557 / 560 | 0.56 / 0.67 of shells into the void at side 1000: unseen range alone does not remove S4 |
| 16 tanks in training | 452 and before | 32 tanks since 453 (2026-10-29); code void today |

Never trained: the three pieces together (the game's count, spacing and decor density, no spacing curriculum).
Standing decisions it touches: the spawn curriculum (validated 2026-09-06, frontier rule 2026-12-03), 32 tanks
(2026-10-29), decor in the tanks' square (removed 2026-12-16) — a formulation gate per piece.
