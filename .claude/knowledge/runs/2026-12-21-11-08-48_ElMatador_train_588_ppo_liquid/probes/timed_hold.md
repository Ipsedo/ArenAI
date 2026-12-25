# train_588 saves 5 and 20 — from what duration holding fire off target pays

Follow-up of `lone_selective_tank.md`: a tank that holds its off-axis shots for a set time, once per episode. Run 588
(`d7bac787`), save_5 (135 k) and save_20 (540 k), measured 2026-12-25 23:36 – 2026-12-26 00:32, probe built at
`ef6fe0ab`, `--fire_under 5 --fire_under_tanks 10 --fire_hold_seconds 0.5 1 2 5 10 --spawn laid_drawn --spawn_side 550`,
32 tanks (two per length, 22 free), 10 shells, sampled, 512 episodes per save. Exports
`save_{5,20}_side550_laid_drawn_hold5_512ep`. Side 1000 not run.

A hold opens on the tank's first shot at 5° or more, blocks its shots at 5° or more until its time is up (a shot under
5° still leaves), then the tank is free to the end; it never opens again in the episode.

## Verdict

Rule written before the launch, per save: lengths tested from 10 s down, stop at the first one not above +2 se; a
failed length is too short if its gain + 2 se is under 0.22 (half the whole-episode gate's gain), else undecided.

**A hold of 5 s or less shows no gain at either save. 10 s passes at save_5 by a hair (+0.170 ± 0.080, 2.1 se), then
5 s is too short; at save_20 10 s is undecided (+0.167 ± 0.086, 1.9 se), where the rule stops.** About 0.43 of the 10 s
holds last to the tank's end: that length is close to the whole episode.

## Readings

Held − free from the first shot at 5° or more on, mean over episodes ± se
(`rl-hypothesis/scripts/hold_duration_pay.py`), about 830 holds per length. Adjusted: less the linear fit on the tank's
state at that shot. The last row is the lone gate of `lone_selective_tank.md` read from its first armed decision at 5°
or more, with the same kind of adjustment (inline script, not kept).

| hold | save_5, adjusted return | raw | hits | save_20, adjusted return | raw | hits |
|---|---|---|---|---|---|---|
| 0.5 s | +0.049 ± 0.084 | +0.043 ± 0.092 | +0.05 ± 0.17 | −0.014 ± 0.078 | +0.028 ± 0.089 | +0.15 ± 0.18 |
| 1 s | −0.053 ± 0.087 | +0.073 ± 0.095 | +0.23 ± 0.18 | −0.093 ± 0.076 | −0.078 ± 0.083 | −0.06 ± 0.16 |
| 2 s | +0.010 ± 0.082 | −0.014 ± 0.093 | −0.01 ± 0.18 | +0.062 ± 0.076 | +0.157 ± 0.090 | +0.39 ± 0.18 |
| 5 s | −0.079 ± 0.080 | −0.036 ± 0.088 | +0.15 ± 0.16 | +0.069 ± 0.077 | +0.024 ± 0.084 | +0.07 ± 0.17 |
| 10 s | +0.170 ± 0.080 | +0.090 ± 0.090 | +0.11 ± 0.17 | +0.167 ± 0.086 | +0.218 ± 0.094 | +0.75 ± 0.19 |
| whole episode | +0.44 ± 0.16 | +0.47 ± 0.19 | | +0.56 ± 0.21 | +0.51 ± 0.22 | |

What a hold does to the shells (descriptive, not in the rule), save_5 / save_20:

| hold | shots at 5° or more left, per tank | shots under 5°, per tank | holds never released | released tanks firing at 5° or more within 1 s |
|---|---|---|---|---|
| free | 8.3 / 8.3 | 6.3 / 6.6 | | |
| 0.5 s | 7.6 / 7.3 | 6.8 / 7.4 | 0.01 / 0.01 | 0.67 / 0.67 |
| 1 s | 7.2 / 7.1 | 7.2 / 7.4 | 0.02 / 0.03 | 0.62 / 0.65 |
| 2 s | 6.4 / 6.4 | 7.5 / 8.6 | 0.07 / 0.10 | 0.65 / 0.63 |
| 5 s | 4.7 / 4.7 | 8.3 / 9.1 | 0.34 / 0.31 | 0.66 / 0.68 |
| 10 s | 4.8 / 3.6 | 8.9 / 11.4 | 0.42 / 0.44 | 0.73 / 0.67 |

- Two tanks in three fire off target again within a second of their release: the hold postpones the dump more than it
  cancels it.
- Known answers: shots at 5° or more inside a hold 0 of 122 098 blocked; last blocked shot 0.4 / 0.9 / 1.9 / 4.9 / 9.9 s
  after the first; a hold of 0 s blocks none and one of 1000 s lets none leave (6 episodes); hits of the shots file
  equal the rewards file's (93 916, 112 470); lengths shuffled within the episode read within 0.012 of zero.
- The free tanks earn what a tank of an ungated world earns: 1.830 ± 0.019 against 1.812 ± 0.035, 2.161 ± 0.020 against
  2.169 ± 0.036.

## Scope

One hold per episode, on a policy never trained under it, whose trigger stays near its ceiling after the release; the
gate reads the true angle. A trigger that chose to hold again and again is the whole-episode row, not these. One seed.
