# 572 save_10 (270 k) vs 571 save_10 — early read of the reserve, side 300

Question (developer, 2026-12-11): « vide-t-il sa réserve dès le début ? ». Early read written
with the G4 rule (571 `matches/save_48_reserve_origin.md`). Launch authorised (G7, « Oui, les
deux sondes »), 2026-12-11 07:58–08:02, 1 min 45 s per probe (side-300 episodes last 23–42 s; the
≈ 8 min announced came from side 500–1000 probes), GPU shared with training 572.

Binary `build/arenai_agent/arenai_agent_probe` (built 2026-12-10 16:23, code of `46d69342` =
`b38d906d` on `arenai_*`; no inference diff with `d05df503`, which only changes the gamma
defaults). 571's `config.json` is missing: probed through a scratchpad run view = 572's
`config.json` with `gamma` 0.998 + a link to `save_10` (the first launch on the bare folder
aborted on the empty JSON and measured nothing). Train rules, sampled actions, 32 tanks,
8 episodes (256 tank-episodes) each, shell economy 10 / +2 per hit / max 30. Exports:
`outputs/train_{572,571}_ppo_liquid/probes/save_10_side300*`.

First empty reserve = first decision with `shells <= 0` (step × 0.1 s) per tank-episode; a tank
killed before emptying counts as not emptied. ± = sd over the 8 episodes; se of a difference =
$\sqrt{(s_a^2+s_b^2)/8}$.

| probe, side 300, save_10 | 572 ($\gamma$ 0.9995) | 571 ($\gamma$ 0.998) | Δ / se |
|---|---|---|---|
| shells fired per tank by 2 s | 6.00 ± 0.29 | 6.45 ± 0.33 | −2.9 |
| shells fired per tank by 5 s | 13.3 ± 0.3 | 13.4 ± 0.4 | −0.6 |
| shells fired per tank by 10 s | 18.7 ± 0.7 | 17.9 ± 0.9 | +2.0 |
| tank-episodes that empty | 0.58 ± 0.07 | 0.63 ± 0.07 | −1.3 |
| first empty, median (p10 – p90), s | 6.8 (3.2 – 18.8) | 5.9 (2.7 – 16.9) | |
| per-episode median, s | 6.9 ± 1.1 | 5.7 ± 0.9 | +2.5 |
| emptied by 3 s | 0.04 ± 0.03 | 0.13 ± 0.06 | −3.8 |
| emptied by 5 s | 0.23 ± 0.06 | 0.29 ± 0.05 | −2.2 |
| emptied by 10 s | 0.38 ± 0.05 | 0.46 ± 0.06 | −3.0 |
| dry among tanks alive at 10 s | 0.53 ± 0.08 | 0.61 ± 0.09 | −1.9 |
| hit / shell | 0.377 ± 0.017 | 0.364 ± 0.018 | +1.5 |
| median life, s | 11.6 ± 4.7 | 8.9 ± 2.9 | +1.4 |
| episode length, s | 30.7 ± 6.1 | 30.6 ± 5.0 | 0.0 |

Cumulative shells per tank at the end of seconds 1…10: 572 3.0 / 6.0 / 9.0 / 11.5 / 13.3 / 14.8 /
16.0 / 17.1 / 17.9 / 18.7; 571 3.2 / 6.4 / 9.6 / 11.8 / 13.4 / 14.8 / 15.8 / 16.6 / 17.3 / 17.9.

Script summary (armed decisions, step ≥ 10), 572 / 571: trigger aligned < 5° and < 40 m 0.70 /
0.84 (n 612 / 426), off-axis ≥ 20° 0.28 / 0.31, ratio 2.5 / 2.7; shots fired ≥ 20° off axis 0.140
/ 0.127 (hit / shell 0.017 both); turret < 5° 0.54 / 0.50; σ canon_x 0.28 / 0.40, canon_y 0.28 /
0.27; corr($p_{fire}$, $p_{zoom}$) 0.53 / 0.26.

## Reading

- Established: 572 save_10 fires its starting reserve from the first decision — 3.0 shells per
  tank-second during the first 3 s (9 of the 10 starting shells), 13.3 shells by 5 s (hits
  refund 2 each) — the same opening salvo as 571 save_10 (9.6 by 3 s, 13.4 by 5 s).
- Beyond the episode se, one seed and one save each: 572 empties ≈ 1 s later (per-episode median
  6.9 vs 5.7 s, +2.5 se; emptied by 3 s 0.04 vs 0.13, by 10 s 0.38 vs 0.46, −3.0 se) at equal
  hit / shell (+1.5 se). Seed-to-seed spread of these measures unknown; ten rows read, no
  correction for multiplicity. Scale of the shift: 0.08 of tank-episodes at 10 s, against the
  0.47 removed by the fire-gate diagnostic at 571 s48 (emptied 0.60 → 0.13).
- Early-read rule (« no change at equal hit / shell ⟹ the developer may stop the run »): not
  met as written — a small change in the predicted direction exists; the opening salvo itself is
  unchanged. Train rules only; the decision rule stays the game matches at save_32 / save_48.
- Not read as an effect of $\gamma$: trigger level aligned-and-close 0.70 vs 0.84 on n 612 / 426
  (under the skill's reliability of a few hundred, no sd); σ canon_x 0.28 vs 0.40.

## Next

- Same probe pair at the next common saves (571 has every save; ≈ 2 min each) tells whether the
  1 s delay grows with training or stays at the seed level.
- Game matches at save_32 / save_48 (G4 decision rule).
