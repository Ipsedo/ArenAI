# train_589_ppo_liquid — analysis at 119 k

## Header

`ppo_liquid`, launched 2026-12-22 12:07, last row 17:50, running, index 119 k, 20.7 k index/h (664 k tank-steps/h),
32 tanks. Effective commit `e22cc523` (clean tree at launch, binary of 12:07, no later commit: certain).
Saves: save_3 (81 k) 15:56, save_4 (108 k) 17:18, save_5 (135 k) expected ≈ 18:38.

## What this run tests

Against run 588 (`d7bac787`), two changes at once, **confounded** by the developer's decision
(`docs/decisions.md`, joint-training row of 2026-12-22):

- `initial_fire_proba` 0.5 → 0.1 (fire button born at rest);
- starting reserve 10 for all → $R_i \sim U\{1, \dots, 19\}$ per tank and episode.

Rule: gain iff the game match at save_5 against 588 save_5 reads living tanks dry at 10 s under 1.00 beyond the match
sd, tanks without a hit not above 0.98 / 0.88. Early stop iff the sampled probe of save_3 at 10 shells for all, game's
spawn, reads armed p_fire above 0.5 at 20° or more off. Mute stop iff near 100 k `fire` < 0.05 with `hit` flat. The
CSV `dry`, `fire`, `hit`, `ep` are not read against 588's.

## CSV reading

No curriculum (sides 500–1000 drawn per episode): windows of 15 k index, mean ± sd of the rows.

| window (k) | fire (shots/s per living tank) | dry | fire / (1 − dry) | ep (s) | hit | kill/ep | Hc | Hd | ev | phi_share |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15 | 0.49 ± 0.07 | 0.56 | 1.11 ± 0.09 | 22.3 ± 2.0 | 0.015 | 0 | 0.06 | 0.603 | 0.65 | 0.90 |
| 15–30 | 0.57 ± 0.09 | 0.58 | 1.34 ± 0.11 | 18.9 ± 1.4 | 0.014 | 0 | −0.10 | 0.621 | 0.70 | 0.89 |
| 30–45 | 0.72 ± 0.11 | 0.61 | 1.84 ± 0.21 | 14.3 ± 1.4 | 0.021 | 0 | −0.23 | 0.647 | 0.70 | 0.86 |
| 45–60 | 0.99 ± 0.18 | 0.61 | 2.56 ± 0.32 | 10.6 ± 1.2 | 0.032 | 0.012 | −0.38 | 0.672 | 0.71 | 0.80 |
| 60–75 | 1.46 ± 0.20 | 0.59 | 3.56 ± 0.28 | 7.7 ± 0.8 | 0.043 | 0.022 | −0.46 | 0.664 | 0.74 | 0.72 |
| 75–90 | 1.61 ± 0.14 | 0.61 | 4.16 ± 0.16 | 7.0 ± 0.4 | 0.054 | 0.099 | −0.52 | 0.629 | 0.76 | 0.65 |
| 90–105 | 1.74 ± 0.19 | 0.61 | 4.44 ± 0.10 | 6.4 ± 0.5 | 0.056 | 0.113 | −0.57 | 0.614 | 0.78 | 0.63 |
| 105–120 | 1.77 ± 0.17 | 0.62 | 4.61 ± 0.10 | 6.7 ± 0.6 | 0.070 | 0.125 | −0.54 | 0.593 | 0.79 | 0.59 |

- No break: every column drifts monotonically from 0 to ≈ 75 k, then flattens (`fire`, `ep`, `Hc`).
- `kl` 0.005 → 0.014–0.016, `clip` 0.09 → 0.20, `skip` 0 throughout (target_kl 0.05 never reached); α decay
  1e-3 → 1.4–2.4e-4, none off its trend; `ev` 0.65 → 0.79; `miss` 48–59 m, no trend; `s` 4.0–4.3 s.
- Mute stop: not met (90–105 k `fire` 1.74 shots/s, `hit` 0.015 → 0.070).

## Diagnosis

- **Established (CSV, train rules, born-laid spawn, unequal reserves)**: the firing rate of the tanks that still hold
  shells, `fire / (1 − dry)` (ratio of two 256-decision window means, per row), rises from 1.11 ± 0.09 shots/s
  (0–15 k) to 4.61 ± 0.10 (105–120 k), and the episode, which ends when every living tank is dry, shortens from
  22.3 to 6.7 s. The reload (5 frames against a 3-frame decision) allows one shot every two decisions, 5 shots/s.
- **Derived, not measured**: with $p$ the fire probability on an armed decision, the rate is $10 / (1 + 1/p)$
  shots/s; 1.11 ⟹ $p$ ≈ 0.12 (birth 0.1), 4.16 (75–90 k, save_3 inside) ⟹ ≈ 0.71, 4.61 ⟹ ≈ 0.86, crossing 0.5 near
  60–70 k. Check of the formula on run 588: its probe measured 4.6 shells/s per armed tank for p_fire 0.77–0.89
  (save_5), the formula gives 4.4–4.7. A mean over every angle: the CSV does not separate aligned from off target.
- **Undecided**: whether the trigger is above 0.5 at 20° or more off (the early-stop probe of save_3, not run);
  what the game reads (match at save_5). The two levers stay confounded.
- Run 588's same ratio at equal index, for the record only (reserves and episode ends differ): 3.81 (0–15 k),
  4.82 ± 0.04 (105–120 k).

## Options and markers

- Early-stop probe of the rule: save_3 (81 k), sampled, `--spawn built`, `--min_initial_shells 10
  --max_initial_shells 10`, sides 550 / 1000, 32 episodes; reads armed p_fire by angle off the nearest target.
- Same probe on save_4 (108 k), where the CSV ratio is at 4.6.
- Game match save_5 against 588 save_5 (the rule's verdict), save_5 expected ≈ 18:38.
