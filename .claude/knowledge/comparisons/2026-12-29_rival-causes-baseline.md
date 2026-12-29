# Rival causes of every recorded symptom, six classes of explanation

2026-12-29, HEAD `8c59bda3` (training code = run 588's). Six `cause-scout` agents, one per class, none told of the
others, on the exports of 588, 590, 591 and `idle_duel_001`–`013`; five offline readings afterwards, rules written
before each. No launch. Scripts disposable, not in the repo. One seed per run everywhere.

## Verdict

**No cause established. 6 classes → 26 chains → 16 distinct → 14 standing as leads, 1 ruled out, 1 reaching no
symptom. None reaches every symptom; nothing reaches the low gun. Of the 5 offline readings: 4 undecided by their
rule, 1 « not a driver ».**

Symptoms: S1 reserve emptied at once; S2 no turn to a flank enemy; S3 hits only close; S4 one-direction sweep; S5 gun
low; S6 training never arrives at the game's arena; S7 idle duel with images at 0.54 hit per shell; S8 idle duel given
the angle, trigger waits by a clock; S9 training metrics and game disagree, no run validated.

| # | lead | reaches | measured on | separated by |
|---|---|---|---|---|
| 1 | a life in training is the birth scene: the episode ends when all are dry | S1 S2 S4 S6 S9 | 588 `ep` 9.4–11.7 s from 90 k to 550 k; armed decisions beyond second 10 of a life 0.002 / 0.003 (save_5 / save_20); own hit + kill pay within 5 s of birth 0.95 / 0.96 | a training |
| 2 | guns born laid on a neighbour | S1 S6 S7 S8 S9 | offset median 4.2°, 0.31 over 18°; untrained 0.61 hits per tank-episode laid, 0.11 north (side 550); birth with no enemy within 5° of the gun 0.31 in training, 0.68 in game | a training pair differing by births |
| 3 | arena twice as crowded as the game | S1 S3 S6 S9 | nearest enemy at birth beyond 150 m: 0.003 / 0.255 (588 sides 550 / 1000), game 0.05 / 0.93; refund 11.3 shells for 10 at side 550, 4.6 at twice the side; game side 1000 = 1.7e-5 tanks/m², trained range 3.2e-5 to 1.28e-4 | probe of a trained save at 16 tanks, sides 500 and 1000 |
| 4 | one held shot is not a kept shell | S1 S7 S8 | 588: a shot held 20°+ off leaves after 1 decision (median), still 20°+ off 0.95 / 0.91; fire-logit gradient 10°+ off +0.0001 ± 0.0015 (GAE), −0.0013 ± 0.0028 (Monte-Carlo) | probe `--fire_hold_seconds 20 40 80` |
| 5 | the price of a shell lies beyond the advantage's reach | S1 S8 | 591: Monte-Carlo below GAE at 5 saves of 5 (gap 1.3–2.9 se) | reading B below: undecided |
| 6 | the reserve enters too small | S1 S6 S9 | one shell moves the state encoder's output by 0.25 %, 1 rad/s of wheel by 19 %; critic's weights on it × 13 by 540 k, its price of a shell −0.0001 ± 0.0015 / −0.002 ± 0.010 | a training with the entry scaled |
| 7 | the precise decisions own the gun's mean command | S2 S3 S7 S8 S9 | turret σ < 0.05 on 0.29 of decisions = 0.96 of the turret-mean gradient energy (unit advantage); mean turret command median 1.1–2.1° per decision of 18°; actor gradient over the 0.5 norm cap at every step | `sigma_gradients` probe with the real advantages |
| 8 | what the heads read shrank to the fire button | S1 S2 S9 | effective dimension of the cell's output 28.3 / 9.2 / 4.2 / 3.3 at 0 / 27 / 54 / 135 k (588); first component 0.53 of the variance, follows the fire probability at 0.94–0.96 | feature export of 588 save_20 and 591 save_19 |
| 9 | the memory cell is slow and born from noise | S7 S8 | time constants 0.13 / 0.45 / 1.48 s (p10 / 50 / 90), unchanged from save_0 to 540 k | probe with the birth state settled |
| 10 | the aim potential is blind when terrain cuts the line | S3 S6 | sky-arc form on 0.45 of decisions at side 1000, 0.50–0.63 at 150–300 m; there Φ = −(90 − elevation)/180 | reading A below: undecided |
| 11 | the pay for turning the gun is 1 % of the advantage | S2 S3 | 588 off view: +0.0046 / +0.0082 per σ of turret noise against an advantage sd of 0.50 / 0.53 | `panorama_gradients` probe, one-step credit against the advantage |
| 12 | the image code gives the side, not the angle | S3 S6 | linear readout, 588 save_5: side right 0.85–0.89 under 150 m, residual 2.8–4.2° against a hit tolerance of 1.5° at 100–150 m | the vision encoder fitted alone, as a diagnostic |
| 13 | the instruments | S9 S6, floors of S1 S4, field of S2 | below | below |
| 14 | half the clock rebuilds the arena | S9 | 591: 0.074 s per index + 8.5 s per episode (R² 0.96); 16 actor and 152 critic steps per 300 decisions | timers in a smoke run |

Ruled out: a shell that hits a shell is paid as a kill (+4, 0.75 % of hits at 588 save_20). No measured link to S1 or
S2 from any implementation bug; the learner's bookkeeping read sound (alignment, GAE cuts, bootstrap, composite
log-probability, masks, return scaler). Reaching no symptom: the opening 30 rows of each rollout re-evaluated from a
re-derived state (`ratio_gap_open`, in no CSV read).

## The instruments (lead 13)

- The game and the match play the mean and fire when p > 0.5; training draws. 588 save_5: armed fire 0.83 sampled,
  1.000 thresholded. Side 1000, 150–300 m: hit per shell 0.184 mean play, 0.107 sampled.
- Living tanks dry at 10 s is 0.98–1.00 for an untrained policy under train rules (first empty 2.8 s): the figure
  cannot move for any trigger above about 0.4 per armed decision. No untrained game match exists.
- CSV `hit` across spawn recipes misranks: 297 k, 590 0.364 above 591 0.312; guns-north probe 0.289 under 0.314;
  game side 500 0.128 under 0.222.
- 32 tanks in training, 16 in game: untrained hit per shell 0.0104 → 0.0035 (side 550). 588 save_5 train points
  interpolated at the game's side-500 density give 0.092, the match 0.087.
- One-direction share of the turret: untrained 0.556 on the drawn command, 0.854 on the mean; the archived floor 0.56
  is the drawn one, 591 save_19's 0.78 / 0.72 the mean. 591's sweep is real: net 52–70°/s.
- Zoom held: p_zoom > 0.5 on 1.000 of decisions (588, 591), camera 45° wide; the probes split in view / off view at
  39.5°, `offview_side_decoding.py` at 30°.

## Offline readings, rules written before

| reading | figures | outcome |
|---|---|---|
| field at 22.5° (588 save_5, side 550, 161 082 decisions) | under 60 m: in view 0.668 → 0.732, band 22.5–39.5° 0.546 ± 0.028, off view 0.489 ± 0.010; 60–100 m: 0.616 → 0.679, band 0.511, off view 0.503 | undecided under 60 m, field wrong at 60–100 m; off view from 22.5° 0.494 ± 0.012: the turn is absent under either boundary |
| A, sky arc: turn credit beyond 100 m by form of the potential (588, 4 exports) | cut lines −0.005 to +0.015 (± 0.008–0.022); open lines +0.039 / +0.193 / +0.152 / +0.296 | undecided: the known answer (0.13–0.35 under 100 m) is met on 1 export of 4 |
| B, Monte-Carlo against GAE gradient off target (591 saves 5 / 8 / 11 / 15 / 19) | gap −0.0109 / −0.0101 / −0.0041 / −0.0070 / −0.0061, at 2.9 / 2.4 / 1.3 / 1.6 / 2.0 se | undecided |
| late pay against dry at 10 s (10 pairs; 591 saves 5 / 8 / 11 / 19) | late pay 0.006 / 0.012 / 0.026 / 0.178, dry 0.83 / 0.59 / 0.78 / 0.33; 590 save_11 0.046 with dry 0.99 | undecided (one run of 3 saves); 591 save 8 → 11 and 590 against 591 lean against lead 1 |
| shell-on-shell pay removed (588 save_5, 512 episodes) | fire minus hold under 5°: +0.041 ± 0.018 → +0.037 | not a driver; save_20 falls by 0.029 on +0.040 ± 0.061, no known answer there |

Known answers: enemy's side shuffled 0.483–0.510; angle shuffled 0 within spread in 20 cells; action and its
probability shuffled together 0 within spread at 5 saves; late pay at 5 s 0.047 ± 0.005 against 0.05.

## What the archive adds on the leads

- Lead 7: σ is also about 0.03 off view at side 550 under the training spawn (588 save_5); « collapsed σ = brake »
  was withdrawn 2026-11-22; a σ floor and a ratio of its own for a head are refused of principle (2026-11-22,
  2026-12-23).
- Lead 8: never measured before.
- Lead 1: the all-dry end was never varied alone in today's world; 585 (death at empty reserve) refuted.
- Lead 13: no untrained match, no trained save probed at 16 tanks with today's options, no standard match beyond 8.

`ev=8c59bda3 on=reward,episode,curriculum,network,loss,probe,match`
