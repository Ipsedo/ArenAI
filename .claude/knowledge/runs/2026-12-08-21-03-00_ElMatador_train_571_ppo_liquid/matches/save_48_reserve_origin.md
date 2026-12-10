# 571 save_48 — where the reserve goes in the first 10 s (free readings, 2026-12-10)

Trigger: developer, 2026-12-10, « pourquoi il vide sa reserve aussi vite ? Je pensais qu'on avait
resolu ce pb... […] c'est une regression ». Existing exports only (game matches of 568 / 570 /
571, sides 500 / 1000, 8 matches, 128 tank-matches each; save_48 probes of
`probes/save_48_sto_det.md`; 570 s36 probe `save_36_side500_ep8_feat`). `tanks.csv` columns
`fired` / `hits` are per-row counts (a first reading that took them as cumulative was wrong and
is not recorded).

## History of the early emptying (tank-matches dry within 10 s, ± sd over matches)

| checkpoint | side 500 | side 1000 | shells / tank in 0–10 s (500 / 1000) | hit / shell in 0–10 s (500 / 1000) |
|---|---|---|---|---|
| 568 s13 (shaping scale 100) | 0.73 ± 0.09 | 0.80 ± 0.10 | 17.8 / 10.1 | 0.30 / 0.07 |
| 570 s9 | 0.39 ± 0.14 | 0.20 ± 0.09 | 9.6 / 4.6 | 0.26 / 0.08 |
| 570 s19 | 0.31 ± 0.07 | 0.24 ± 0.08 | 11.8 / 5.4 | 0.35 / 0.09 |
| 570 s36 | **0.19 ± 0.12** | **0.12 ± 0.09** | 10.4 / 3.6 | 0.42 / 0.12 |
| 570 s56 | 0.28 ± 0.07 | 0.14 ± 0.06 | 11.1 / 4.8 | 0.34 / 0.12 |
| 571 s32 | 0.36 ± 0.09 | 0.38 ± 0.09 | 11.5 / 5.8 | 0.35 / 0.11 |
| 571 s48 | 0.27 ± 0.09 | 0.23 ± 0.12 | 9.7 / 4.1 | 0.42 / 0.08 |

- The 568 dump (0.73 / 0.80) is not back: 571 s48 sits inside the range of 570's own saves
  (0.19–0.39 / 0.12–0.24), above 570 s36 — the lowest save of 570 — by 0.08 / 0.11, i.e. about
  one match-to-match sd. 571 s32 was above that range at side 1000.
- A residual never removed, in every save of 570 and 571: at side 500 a tank fires ≈ 10 shells —
  its whole starting reserve — in the first 10 s; at side 1000 ≈ 4–6.

## Who runs dry (shots until the first empty reserve, tanks dry within 10 s)

Shell balance per shot under the game economy: $\Delta = -1 + 2h$ ($h$ = hit / shell, +2 shells
per hit) ⟹ the reserve holds iff $h \ge 0.5$.

| tanks dry ≤ 10 s | share of tanks | hit / shell | gun ≥ 5° off every target | ≥ 20° off | target > 100 m |
|---|---|---|---|---|---|
| 570 s36, side 500 | 0.19 | 0.25 | 0.26 | 0.03 | 0.56 |
| 571 s48, side 500 | 0.27 | 0.12 | 0.48 | 0.23 | 0.75 |
| 570 s36, side 1000 | 0.12 | 0.06 | 0.61 | 0.21 | 0.99 |
| 571 s48, side 1000 | 0.23 | 0.05 | 0.73 | 0.32 | 0.98 |

Other tanks, shots of 0–10 s: hit / shell 0.51 (570 s36) / 0.58 (571 s48) at side 500 — they
hold; 0.15 / 0.12 at side 1000 with 2.0–2.5 shells fired.

- Established: the tanks dry within 10 s are those whose opening shots do not hit — far targets
  (> 100 m: 0.56–0.99 of their shots) and a gun off axis; 571 s48 fires more of them ≥ 20° off
  any target than 570 s36 (0.23 vs 0.03 at side 500).
- Trigger (probes, armed decisions, share with $p_{fire} > 0.5$): aligned < 5° at 2–10 s of the
  episode 0.36–0.39 (571 s48 deterministic) vs 0.35–0.40 (570 s36), and 0.07 / 0.06 after 30 s;
  aligned with a full starting reserve (8–10 shells) at < 60 / 60–100 / > 100 m: 0.60 / 0.49 /
  0.12 vs 0.65 / 0.46 / 0.13 ⟹ the aligned trigger is the same in both runs. Off axis ≥ 20° at
  2–5 s: 0.05 vs 0.01 (mean $p_{fire}$ 0.10 vs 0.05) — the off-axis trigger is what differs
  (already ×2 at s19 and s32). 571 s32: aligned trigger wider open at 2–10 s (0.48–0.61), back
  to 570's level at s48.
- Lead, not a cause (571 s48 probes, 256 tank-episodes per probe): the number of fire decisions
  on a far (> 100 m) or off-axis (≥ 5°) target in the first 10 s does not go with a lower
  episode return — correlation +0.03 to +0.12 (discounted +0.12 to +0.18), by tercile of the
  nearest enemy at spawn the gap « many − few » is +3.5 ± 1.4 / +2.1 ± 1.0 / −1.0 ± 1.3 (side
  500 sampled) and +2.6 ± 0.6 / −0.9 ± 0.8 / −0.4 ± 0.4 (side 1000 sampled) — while those tanks
  are dry within 10 s 0.32–0.85 of the time against 0.00–0.16. Confounded by the situation
  (tanks with targets fire more and earn more).
- Open: why the off-axis trigger is higher under the cubic aim response; whether the reward
  prices the opening salvo at all (candidate: it does not) or prices it and the policy has not
  followed. No remedy proposed (M6).
