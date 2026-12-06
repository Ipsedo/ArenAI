# train_567_ppo_liquid — game-match trajectory s15 / s20 / s25 vs 565 s15

Same setup as `save_25.md` (binary `579eab76`, sides 1000 / 500, 8 matches, seeds 0–7,
deterministic, game economy, GPU shared with training 567). s15 / s20 played 2026-12-04
18:40–19:23 (43 min, announced ≈ 46), requested by the developer (« Oui, matchs s15/s20 »).
s15 = 405 k (frontier bin 2 just opened, uniform phase), s20 = 540 k, s25 = 675 k.

## Table (mean ± sd over 8 matches; bold = best of the four beyond its neighbours' sds)

| metric | side | 567 s15 | 567 s20 | 567 s25 | 565 s15 |
|---|---|---|---|---|---|
| armed within < 5° of a target | 1000 | **0.16 ± 0.04** | 0.21 ± 0.11 | 0.09 ± 0.02 | 0.11 ± 0.04 |
| | 500 | 0.18 ± 0.03 | 0.23 ± 0.13 | 0.20 ± 0.16 | 0.17 ± 0.06 |
| alive dry at 10 s | 1000 | 0.18 ± 0.07 | 0.43 ± 0.13 | 0.27 ± 0.12 | 0.14 ± 0.10 |
| | 500 | 0.19 ± 0.15 | 0.37 ± 0.08 | 0.30 ± 0.09 | 0.29 ± 0.11 |
| time alive dry | 1000 | 0.47 ± 0.15 | 0.75 ± 0.09 | 0.62 ± 0.11 | 0.58 ± 0.14 |
| | 500 | 0.60 ± 0.16 | 0.74 ± 0.10 | 0.70 ± 0.08 | 0.67 ± 0.12 |
| armed at end / tanks | 1000 | **0.34 ± 0.12** | 0.14 ± 0.08 | 0.26 ± 0.11 | 0.19 ± 0.07 |
| | 500 | 0.16 ± 0.09 | 0.07 ± 0.06 | 0.12 ± 0.05 | 0.07 ± 0.08 |
| kills / tank | 1000 | 0.09 ± 0.07 | 0.12 ± 0.06 | 0.06 ± 0.09 | 0.11 ± 0.12 |
| | 500 | 0.39 ± 0.13 | 0.40 ± 0.11 | 0.42 ± 0.14 | 0.39 ± 0.14 |
| hit / shell | 1000 | 0.12 ± 0.09 | 0.14 ± 0.04 | 0.11 ± 0.07 | 0.14 ± 0.11 |
| | 500 | 0.34 ± 0.06 | 0.31 ± 0.03 | 0.34 ± 0.02 | 0.32 ± 0.04 |
| player impacts received | 1000 | 6.9 ± 11.3 | 9.9 ± 10.5 | 8.6 ± 11.7 | 5.8 ± 9.2 |
| | 500 | 12.4 ± 10.3 | 18.5 ± 7.4 | 17.5 ± 8.0 | 9.9 ± 6.7 |
| gun elevation armed (°) | 1000 | −3.0 ± 1.6 | −3.9 ± 8.3 | −8.3 ± 2.1 | **+3.3 ± 1.2** |
| | 500 | −2.4 ± 2.8 | −4.3 ± 11.8 | −5.7 ± 2.7 | **+2.8 ± 2.0** |
| armed gun < −5° | 1000 | 0.38 ± 0.11 | 0.26 ± 0.20 | 0.66 ± 0.06 | **0.20 ± 0.09** |
| | 500 | 0.32 ± 0.15 | 0.21 ± 0.22 | 0.49 ± 0.20 | 0.16 ± 0.14 |

## Worse first

- « Canon bas » present from s15 (armed −3.0° / −2.4° vs +3.3° / +2.8° for 565 s15, beyond sds)
  and deepest at s25 (−8.3° / −5.7°); s20's medians are unstable (sd 8–12°).
- s20 dries early: alive dry at 10 s 0.43 / 0.37, time alive dry 0.75 / 0.74 — worst of the four,
  beyond 565 s15 at side 1000.
- Combat is flat across the whole trajectory: kills / tank 0.06–0.12 at 1000, 0.39–0.42 at 500,
  hit/shell 0.11–0.14 / 0.31–0.34 — all = 565 s15 within sds. 270 k of training (405 → 675 k) and
  two new bins bought no game kill.

## Best save of 567 by game: s15

- Keeps the reserve best at side 1000: armed at end 0.34 vs 0.19 (565 s15) beyond sds; dry at
  10 s 0.18 (= 565); time alive dry 0.47 vs 0.58 within sds. Gun within 5° of a target 0.16 vs
  0.11 (just beyond sds).
- Gun milder than s25 but still lower than 565 s15.

Prediction of the developer's verdict: 567 s15 ≈ 565 s15 on combat, slightly more dangerous
over time at long range, gun visibly low; s20 worse (dries); s25 worse (gun lowest). Not
monotone: the run does not improve in game after s15. One seed per run.
