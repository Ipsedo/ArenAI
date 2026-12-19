# 584 save_5 (135k) — probe, side 290, 4 episodes, stochastic

2026-12-19 17:34, binary `856926bf` (no inference diff with run code `4254bcf3`), GPU shared with
run 584 training. Decision rule set before (2026-12-19, after s4): restraint starts if the 10th
shell (deaths censored, KM) is fired after 3 s or armed off-axis p_fire < 0.5; else the dump is
settled.

| side 290 | s1 | s4 | s5 | (s5 − s1)/se |
|---|---|---|---|---|
| 10th shell fired p50, deaths censored (s) | 2.4 | 2.2 | 2.3 | −0.7 |
| armed p_fire off axis (≥ 20°) | 0.62 | 0.63 | 0.69 | +1.4 |
| armed p_fire aligned (< 5°, < 40 m) | 0.71 | 0.90 | 0.90 | +11.3 |
| deterministic fires off axis | — | 0.60 | 0.63 | |
| first empty p50, deaths censored (s) | 3.0 | 4.9 | 4.5 | +3.6 |
| refill shells per tank | 7.5 | 11.1 | 11.1 | +2.5 |
| hit/shell | 0.22 | 0.30 | 0.30 | +2.6 |
| shells per second alive | 1.47 | 2.63 | 2.33 | +5.4 |

Verdict by the rule: the dump is settled. 10th shell at 2.3 s (< 3 s), off-axis p_fire 0.69
(> 0.5). The aligned trigger plateaus at 0.90 from s4 to s5. Aligned-close count 142, under the
300 floor for the ratio.

## Why it dumps yet advances (2026-12-19 18:00)

Same s5 exports plus a side-425 probe (4 episodes, stochastic, GPU shared). Random reference:
580 save_0, side 290. Hit per shell by angle at fire (share of shells):

| | < 5° | 5–20° | ≥ 20° | first 3 s | after 3 s |
|---|---|---|---|---|---|
| random (580 s0), 290 | 0.15 (0.26) | 0.05 (0.47) | 0.007 (0.27) | 0.06 | 0.10 |
| 584 s1, 290 | 0.40 (0.43) | 0.13 (0.44) | 0.004 (0.14) | 0.20 | 0.28 |
| 584 s5, 290 | 0.47 (0.50) | 0.20 (0.31) | 0.009 (0.19) | 0.37 | 0.19 |
| 584 s5, 425 | 0.38 (0.53) | 0.09 (0.31) | 0.011 (0.16) | 0.22 | 0.25 |

At 425 (deaths censored): 10th shell 2.45 s, first empty 3.3 s, refill 8.3 shells per tank,
emptied 0.91. Same pace as at 290, less refill, dry sooner.

- The curriculum opens a bin on a positive hit/shell slope in the peeked bin
  (`curriculum.cpp`, OPENING_T 2): accuracy per shell, blind to the reserve. Advancing and
  dumping do not conflict under this rule.
- At 290 the first 3 s pay best (0.37 vs 0.19): contact at spawn in a crowd. At 425 they no
  longer do (0.22 vs 0.25), and the pace is unchanged.
- Shells ≥ 20° off axis are waste (0.009, as random) and are 16–19 % of shells.

## Price of a kept shell under train rules (2026-12-19 18:20)

s5 exports, sides 290 / 425. Critic price = slope of `value` on reserve (shells) within cells of
angle (< 5, 5–20, ≥ 20°) × best distance (< 40, 40–100, 100–200, > 200 m) × 2 s of episode time,
step ≥ 10. Dry period = steps after a tank's first empty, until death or episode end.

| | side 290 | side 425 |
|---|---|---|
| critic price of one shell | −0.002 (n 8505) | 0.017 (n 9936) |
| aligned-close steps (< 5°, < 40 m) while dry, per tank-episode | 0.44 | 0.05 |
| hits lost while dry, upper bound (× aligned hit/shell) | 0.21 | 0.03 |
| share of living steps spent dry | 0.43 | 0.54 |
| dry steps with an enemy < 150 m | 0.76 | 0.58 |
| tanks reaching contact < 40 m; armed at it | 0.38; 0.98 | 0.03; 0.75 |

- Under train rules a kept shell is worth about nothing to the critic (−0.002 at 290, 0.017 at
  425, against ~0.48 per hit on 571 s48) and a dry tank loses at most 0.2 hit: the training world
  does not charge for dumping. The dump is the answer to that world.
- Off axis at 425 the critic price (0.017) exceeds a shot's worth (0.011 × ~0.48 ≈ 0.005) while
  armed off-axis p_fire is 0.57: a small cost the policy does not follow. At 290 there is none.

## Shell-cost candidates, removal tests on s5 exports (2026-12-19 18:50)

Frame imposed by the developer: the dump comes from the cost of a shell. Candidates from
`idea-scout`, archive check by `archivist`. One policy, not retrained: a replay drops shots, it
does not say what the retrained policy does with the held decision (571: a kept shell is refired
94–97 % of the time 1–2 s later). r_hit 0.49 (rewards CSV, s5, both sides).

A — fixed price c per shell fired. Reserve replay (start 10, −1 at fire, +2 × hits at land, cap
30) without the shots whose angle-bin value r_hit·h < c; first empty KM, censored at death or end.

| side | c | shots kept | first empty p50 (s) | emptied | shells by 3 s |
|---|---|---|---|---|---|
| 290 | 0 | 1.00 | 5.1 | 0.62 | 10.8 |
| 290 | 0.02–0.032 | 0.81 | 10.5 | 0.35 | 9.2 |
| 290 | 0.098 | 0.50 | — | 0.04 | 6.1 |
| 425 | 0 | 1.00 | 3.5 | 0.77 | 10.3 |
| 425 | 0.02–0.032 | 0.84 | 12.5 | 0.45 | 8.7 |
| 425 | 0.098 | 0.53 | — | 0.06 | 5.4 |

c ≤ 0.032 keeps the mean shot ≥ 0 at the random floor (0.065 × 0.49) and drops only shots
≥ 20°; at c 0.098 random aligned shots (0.15 × 0.49 = 0.074) lose. Archive: ≥ 10 trained
attempts (no-refill era, hit/shell 5–6 %) lost the trigger; D:46 refusal is the owner's.

B — dry = death. Share of first-3-s shells whose tank later runs dry: 0.77 (290), 0.90 (425):
B reaches the opening salvo. Random floor break-even h ≈ 0.145 (aligned random 0.15). Archive:
ca4583a5 (10-25), cadence unmoved in 430–441 (hit/shell 5–6 %), set aside D:60, D:88.

C — no stock, reload τ only. P(an aligned decision of the same tank within τ after a shot
≥ 5°): τ 0.5 s 0.37 / 0.34, τ 1 s 0.46 / 0.44, τ 2 s 0.52 / 0.55 (290 / 425). Implied price
r_hit·h(<5°)·P at τ 1 s: 0.104 (290), 0.082 (425), above a 5–20° shot (0.097, 0.043) and a ≥ 20°
shot (0.005). Archive: D:35 refused a 1.5 s cooldown with the stock kept, owner's reason.

D — shells paid in health (δ per shot, k = 1 for damage received): at the random floor δ <
0.032, the same window as A, plus a death coupling. Never tried.
