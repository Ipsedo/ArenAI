# train_567_ppo_liquid — game match save_25 vs 565 save_15

| | |
|---|---|
| save / index | 567 s25, 675 k, frontier at bin 2 (445–595); reference 565 s15, ≈ 405 k, D 400–450 (never matched before; both played now) |
| binary | `build/arenai_agent/arenai_agent_match` at `579eab76`; vs 567 code `1d6d7c31` and 565 code `7530019f`: only training-curriculum files differ (not on the match path) |
| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, 300 s cap; GPU shared with running training 567; 46 min for 32 matches (announced ≈ 36) |
| request | the developer, 2026-12-04, after probe s25 (« Oui, match s25 ») |

## Table (mean ± sd over 8 matches; bold = better beyond both sds)

| criterion | metric | side 1000 s25 | side 1000 565 s15 | side 500 s25 | side 500 565 s15 |
|---|---|---|---|---|---|
| found | armed within < 5° of a target | 0.09 ± 0.02 | 0.11 ± 0.04 | 0.20 ± 0.16 | 0.17 ± 0.06 |
| dangerous | alive dry at 10 s | 0.27 ± 0.12 | **0.14 ± 0.10** | 0.30 ± 0.09 | 0.29 ± 0.11 |
| dangerous | alive dry at 30 s | 0.47 ± 0.16 | 0.34 ± 0.19 | 0.58 ± 0.10 | 0.56 ± 0.18 |
| dangerous | time alive dry | 0.62 ± 0.11 | 0.58 ± 0.14 | 0.70 ± 0.08 | 0.67 ± 0.12 |
| dangerous | armed at end / tanks | 0.26 ± 0.11 | 0.19 ± 0.07 | 0.12 ± 0.05 | 0.07 ± 0.08 |
| player | impacts received | 8.6 ± 11.7 | 5.8 ± 9.2 | 17.5 ± 8.0 | 9.9 ± 6.7 |
| player | killed | 0.38 | 0.25 | 0.88 | 0.75 |
| combat | hits / tank | 1.25 ± 1.15 | 2.02 ± 1.84 | 7.62 ± 1.16 | 6.98 ± 1.70 |
| combat | kills / tank | 0.06 ± 0.09 | 0.11 ± 0.12 | 0.42 ± 0.14 | 0.39 ± 0.14 |
| combat | hit / shell | 0.11 ± 0.07 | 0.14 ± 0.11 | 0.34 ± 0.02 | 0.32 ± 0.04 |
| combat | tanks without a hit | 0.87 ± 0.06 | 0.82 ± 0.15 | 0.41 ± 0.11 | 0.34 ± 0.07 |
| hold | gun elevation armed (°) | −8.3 ± 2.1 | **+3.3 ± 1.2** | −5.7 ± 2.7 | **+2.8 ± 2.0** |
| hold | armed gun < −5° | 0.66 ± 0.06 | **0.20 ± 0.09** | 0.49 ± 0.20 | **0.16 ± 0.14** |

## Worse first

- **« Canon bas » is back** (beyond sds, both sides): armed gun −8.3° / −5.7° vs +3.3° / +2.8°,
  armed share below −5° 0.66 / 0.49 vs 0.20 / 0.16. Same signature as the labelled 557 s14
  (« le canon bas », gun armed −8 / −11°).
- **Dries sooner at side 1000**: alive dry at 10 s 0.27 vs 0.14 (gap 0.13, just beyond both sds
  0.12 / 0.10); at 30 s 0.47 vs 0.34 within sds. Side 500 equal. The probe's shell saving
  (train rule, stochastic, run economy) does **not** carry into the game rule.
- Combat: side 1000 lower on every combat row, within sds; side 500 equal within sds.
- Player: more impacts at side 500 (17.5 vs 9.9, within s25's sd) and first impact 2.9 s vs
  11.8 s — the only row leaning to s25.

## Prediction of the developer's verdict

567 s25 is **not better** than 565 s15 in game; likely judged worse for the low gun (visible)
and the early dryness at long range. One seed per run; 565 s15 at 405 k vs 567 s25 at 675 k.

Labels check: not replayed in this session (instrument and binary unchanged since the labelled
matches); the « canon bas » reading matches the 557 s14 label's numbers.

## Next

- Trajectory rule (≥ 3 saves): match s15 and s20 of 567 to see when the low gun appeared
  (probe s7 / s25 do not export gun elevation in the summary).
