# train_567_ppo_liquid — probe save_25 (sides 250 / 444 / 595) vs save_7

| | |
|---|---|
| save / index | save_25, 675 k; frontier at bin 2 (445–595) since 376 k, bin 3 closed |
| binary | `build/arenai_agent/arenai_agent_probe` at `579eab76`; no inference diff vs run code `1d6d7c31` |
| mode | 4 episodes per side, stochastic, 32 tanks, shells 10 / +2 per hit / max 30, GPU shared with running training 567; 11 min (announced ≈ 12) |
| purpose | the developer's question 2026-12-04: are the long episodes (105–150 s) shell saving? Prediction if true: %emptied below s7 (0.91 at 444), later first empty reserve (s7 4.6 s), hit/shell ≥ s7 |

## Summary (bold = better of s7 / s25 at that side)

| side | save | hit/shell | p_fire aligned < 5° | p_off (≥ 20°) | det. aligned / off (p > 0.5) | turret < 5° | %emptied | 1st empty p50 (s) | %disarmed | shots/tank/s | sweep one-dir |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 250 | s7 | 0.382 | **0.70** | 0.27 | **0.74** / 0.13 | **0.443** | 0.63 | 6.5 | 0.34 | 1.48 | **0.65** |
| 250 | s25 | **0.481** | 0.41 | **0.05** | 0.42 / **0.04** | 0.336 | **0.31** | **15.5** | **0.23** | 0.52 | 0.70 |
| 444 | s7 | 0.239 | **0.62** | 0.26 | **0.63** / 0.11 | **0.533** | 0.91 | 4.6 | 0.64 | 0.76 | **0.62** |
| 444 | s25 | **0.408** | 0.34 | **0.02** | 0.34 / **0.01** | 0.349 | **0.53** | **15.4** | **0.34** | 0.37 | 0.76 |
| 595 | s25 | 0.342 | 0.23 | 0.02 | 0.22 / 0.01 | 0.391 | 0.72 | 13.2 | 0.52 | 0.20 | 0.75 |

Shells per cell 2 900–3 450 (se ≈ 0.009). shots/tank/s has no better direction (unbolded).

## Reading (train rules, indicators — no game verdict)

- Shell saving: **established**. At 444 reserve emptied 0.53 vs 0.91, first empty reserve 15.4 s
  vs 4.6 s, disarmed 0.34 vs 0.64; at 250 0.31 vs 0.63. Off-axis p_fire 0.27 → 0.05 / 0.26 → 0.02;
  share of shots < 5° 0.59 → 0.67 / 0.60 → 0.82; hit/shell 0.382 → 0.481 / 0.239 → 0.408. Side 595
  (in distribution since 376 k) hit/shell 0.342 > s7 at 444.
- Bad news 1 — the trigger is stingy even aligned: p_fire at < 5° 0.70 → 0.41 (250), 0.62 → 0.34
  (444), 0.23 at 595. Deterministic (the game's mode): an aligned decision fires 42 / 34 / 22 % of
  the time. Risk « mute in game » grows with side; only `game-match` settles it.
- Bad news 2 — aim regressed: turret < 5° 0.44 → 0.34 (250), 0.53 → 0.35 (444); median angle to
  the best target 5.8° → 10.4° at 250.
- Bad news 3 — sweep grew: one-direction 0.65 / 0.62 → 0.70 / 0.76 / 0.75, |μ| 0.27 → 0.34
  (562: 0.89–0.92).
- Long episodes: consistent with fewer shots (0.2–0.5 /tank/s) and long lives (median life 180 s
  at 595); not decomposed further.

## Next

- `game-match` on s25 against 565 s15 (game rule, deterministic): decides whether the selective
  but stingy trigger kills in game or stays mute. Plan E4 placed the match at the bin-3 opening;
  this probe gives a reason to look earlier — the developer's call.
