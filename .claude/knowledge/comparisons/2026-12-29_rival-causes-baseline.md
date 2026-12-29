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

## Batch of four probes, rules written before the launch

2026-12-29, 12:57–13:53, binaries of `787a5fe1`, GPU alone. 588 probed through run views (16 tanks; reserves 10 / 10
added to `config.json` for the gradient probe). Standard error unless said; hit per shell = hits / shells fired.

**One lead dropped (8), one present by its rule with its known answer failed (7, the shared budget), two undecided by
the letter (3, 13). Three floors of the game instrument are new.**

| probe | rule | figures | outcome |
|---|---|---|---|
| what the heads read (lead 8): participation ratio of the cell's output, 588 save_20 against 591 save_19, both worlds | not what blocks: 591 ≤ 1.5 × 588 in both; supports: ≥ 2 × | side 550 laid: 588 4.9 ± 0.1, 591 3.0 ± 0.1; side 350 built: 5.8 ± 0.1, 3.3 ± 0.1; first component follows the armed fire logit at 0.96–0.99 in all four | **not what blocks**: the run that keeps shells reads fewer dimensions (× 0.57–0.61) |
| the gun's share of the policy change (lead 7): real update replayed, 16 steps, side 550, 7–8 rollouts per save | present: turret + canon ≥ 0.75 of the summed per-action KL at the last record, both saves; absent: < 0.50 | save_5 0.888 ± 0.008 (turret 0.45, canon 0.44), save_20 0.869 ± 0.009 (0.34, 0.53); drive 0.11 / 0.13, fire 0.001, zoom 0.001; 0.85–0.91 at every record | **present**, as a lead: known answer failed, summed KL 0.066 / 0.070 against the CSV's 0.027 / 0.020 (× 2.4 / × 3.5); the replay's sampled KL 0.051 / 0.022 |
| untrained game match (lead 13): 588 save_0, 8 matches a side | dry at 10 s ≥ 0.90: 588 and 590 sit on the floor; ≤ 0.50: their 1.00 is learned | 0.58 ± 0.05 (side 500), 0.57 ± 0.04 (side 1000) | **undecided** by the letter; the floor is not 1.00 (6–9 se under 0.90): 588's 1.00 is 0.42 above the untrained level |
| game density, mean play (lead 3): 588 save_5, 16 tanks, guns north | whole gap: ≤ 0.114 at side 500 and ≤ 0.015 at side 1000; elsewhere: ≥ 0.14 and ≥ 0.025 | side 500 0.120 ± 0.007 (match 0.087, 32 tanks 0.152); side 1000 0.0091 ± 0.0017 (match 0.008, 32 tanks 0.031) | **undecided**: side 1000 equals the match, side 500 misses the bound by 0.006 |
| game density, births (lead 3): 588 save_20, 16 tanks, laid, side 1000 | present: refund < 1 shell and dry by 5 s ≥ 0.9; absent: refund ≥ 5 | refund 1.86 ± 0.09, emptied by 5 s 0.98; guns north 0.23 and 1.00 | **undecided**: refund between the bounds |

Beside the rules:

- Untrained in the game, sides 500 / 1000: armed gun under −5° on 0.65 ± 0.06 / 0.59 ± 0.09 of the armed time, median
  elevation −13°; one-direction share of the turret 0.76 / 0.79 with a net turn of 0.5°/s; first target under 5° of the
  gun 0.10 / 0.07 of the armed time; 9.5 / 9.3 shells fired per tank, matches run to the 300 s limit (14 of 16).
- Hence: the low gun of early saves (580 save_11 0.74 / 0.64, 591 save_8 0.58 / 0.50, 575 save_11 0.65) is the
  untrained level; the one-direction share cannot see a sweep (591 save_19's 0.78 / 0.72 is the untrained level), the
  net turn does: 0.5°/s untrained, 5 (588 save_11, side 500), 61–71 (591 save_19).
- 588 save_20 at 16 tanks: side 500 laid, refund 11.1 ± 0.3 and emptied by 5 s 0.59; side 500 north, 4.4 and 0.86; side
  1000 north, first empty reserve 2.0 s (p90 2.4 s), hit per shell 0.011 ± 0.002. Sampled play, save_5 north: 0.097 ±
  0.007 / 0.0025 ± 0.0005.
- Known answers: untrained at 16 tanks, side 550, new seed, 0.038 hits per tank-episode (0.035 ± 0.006 archived); the
  dimension reading 28.4 / 3.2 / 3.6 on the exports behind 28.3 / 3.3 / 3.5; net turn of 591 save_19 61–71°/s (52–70).
- Timed slice, not a result: an arena reset costs 1.5 s per episode in the probe (32 tanks, laid), against the 8.5 s
  per episode of lead 14, read on 591's training.
- Left out before the launch: a hold of 20–80 s (every outcome gave the same next action); the turn's pay by credit
  rule (measured at noise level on 588 save_5, `save_5_turret_signal_apart.md`); 32 matches on saves 5 and 11
  (predicted effect 0.75 se).

`ev=787a5fe1 on=reward,episode,curriculum,network,loss,probe,match`
