# 572 save_24 vs 571 save_24 (648 k) — reserve reading, side 300, sampled

Question (developer, 2026-12-11, G7 answer): « lance la sonde sur la dernière sauvegarde pour
savoir si il dump sa réserve ou si il commence à l'economiser ». Then the equal-save reference
(G7, « Oui, sonder 571 save_24 »). 572: 16:54:45–16:58:08 (3 min 23 s, episodes 33–132 s);
571: 17:00:32–17:05:01 (4 min 29 s, episodes 57–112 s); GPU shared with training 572.

Binary `build/arenai_agent/arenai_agent_probe` (built 2026-12-10 16:23, code of `46d69342` =
`b38d906d` on `arenai_*`; no inference diff with 572's `d05df503`, which only changes the gamma
defaults). 571's `config.json` is missing: probed through a scratchpad run view = 572's
`config.json` with `gamma` 0.998 + a link to `save_24` (`actor_repr.txt` identical in both
saves), binary called directly with the command the skill script prints. Train rules, sampled
actions, 32 tanks, 8 episodes (256 tank-episodes) each, side 300 (bin 0; at 648 k 572's teacher
plays it with $p$ 0.17, frontier bin 3; 571 at 648 k: frontier bin 2), shell economy 10 / +2 per
hit / max 30. Exports: `outputs/train_{572,571}_ppo_liquid/probes/save_24_side300*`.

Definitions as in `save_10.md`: first empty reserve = first decision with `shells <= 0` per
tank-episode, a tank killed before emptying counts as not emptied; ± = sd over the 8 episodes;
se of a difference = $\sqrt{(s_a^2+s_b^2)/8}$. The reading script reproduces the recorded save_10
table on the save_10 exports (6.00 / 6.45 shells by 2 s, emptied by 10 s 0.38 / 0.46).

Other references, side 300, sampled, 8 episodes, existing exports: both runs at save_10 (270 k),
571 save_48 (1296 k, frontier bin 3).

| probe, side 300 | 572 s24 ($\gamma$ 0.9995) | 571 s24 ($\gamma$ 0.998) | Δ / se | 572 s10 | 571 s10 | 571 s48 |
|---|---|---|---|---|---|---|
| shells fired per tank by 1 s | 1.72 ± 0.27 | 2.09 ± 0.21 | −3.0 | 2.99 | 3.22 | 1.24 |
| shells fired per tank by 2 s | 3.49 ± 0.45 | 5.07 ± 0.38 | −7.6 | 6.00 | 6.45 | 3.11 |
| shells fired per tank by 3 s | 6.06 ± 0.55 | 8.07 ± 0.46 | −7.9 | 8.97 | 9.62 | 5.48 |
| shells fired per tank by 5 s | 10.4 ± 0.7 | 11.5 ± 0.8 | −3.0 | 13.3 | 13.4 | 8.9 |
| shells fired per tank by 10 s | 15.9 ± 1.2 | 16.0 ± 0.9 | −0.1 | 18.7 | 17.9 | 13.8 |
| shells fired per tank by 20 s | 19.6 ± 1.6 | 19.6 ± 1.6 | 0.0 | 22.5 | 20.8 | 17.8 |
| shells fired per tank, whole episode | 21.3 ± 2.4 | 22.4 ± 2.2 | −1.0 | 22.9 | 21.3 | 21.4 |
| tank-episodes that empty | 0.49 ± 0.06 | 0.48 ± 0.08 | +0.3 | 0.58 | 0.63 | 0.40 |
| first empty, pooled median (p10 – p90), s | 8.8 (3.4 – 29.6) | 10.4 (3.0 – 52.5) | | 6.8 | 5.9 | 11.1 |
| per-episode median, s | 8.4 ± 1.2 | 11.3 ± 4.5 | −1.8 | 6.9 | 5.7 | 11.2 |
| emptied by 3 s | 0.03 ± 0.03 | 0.05 ± 0.05 | −1.1 | 0.04 | 0.11 | 0.01 |
| emptied by 5 s | 0.13 ± 0.05 | 0.13 ± 0.08 | −0.1 | 0.23 | 0.28 | 0.09 |
| emptied by 10 s | 0.28 ± 0.05 | 0.23 ± 0.07 | +1.8 | 0.38 | 0.46 | 0.19 |
| emptied by 30 s | 0.44 ± 0.07 | 0.39 ± 0.06 | +1.6 | 0.58 | 0.63 | 0.32 |
| dry among tanks alive at 10 s | 0.41 ± 0.06 | 0.32 ± 0.09 | +2.4 | 0.51 | 0.60 | 0.30 |
| dry among tanks alive at 30 s | 0.82 ± 0.11 | 0.66 ± 0.17 | +2.3 | 1.00 | 0.97 | 0.67 |
| hit / shell | 0.403 ± 0.020 | 0.416 ± 0.019 | −1.3 | 0.377 | 0.364 | 0.443 |
| shots fired ≥ 20° off axis | 0.130 ± 0.026 | 0.097 ± 0.027 | +2.5 | 0.141 | 0.127 | 0.102 |
| armed $p_{fire}$, < 5° and < 40 m | 0.81 ± 0.08 | 0.83 ± 0.07 | −0.4 | 0.70 | 0.84 | 0.61 |
| armed $p_{fire}$, ≥ 20° off axis | 0.12 ± 0.04 | 0.060 ± 0.013 | +3.8 | 0.28 | 0.32 | 0.057 |
| median life, s | 8.9 ± 1.8 | 8.3 ± 3.3 | +0.4 | 11.5 | 8.8 | 10.8 |
| episode length, s | 67 ± 35 | 93 ± 18 | −1.8 | 31 | 31 | 115 |

Skill script summary of 572 save_24 (armed decisions, step ≥ 10): armed $p_{fire}$ by angle
0.65 / 0.49 / 0.21 / 0.11 / 0.13 / 0.09 at 0–2 / 2–5 / 5–10 / 10–20 / 20–45 / ≥ 45° (n
2362–4263), ratio 7.4 (aligned-and-close n 579), deterministic aligned 0.56 / off-axis 0.065;
shots < 5° 0.67 at hit / shell 0.52, 5–20° 0.21 at 0.24, ≥ 20° 0.13 at 0.064; turret < 5° 0.455
(s10 0.54), median target distance 110 m; σ canon_x / canon_y median 0.148 / 0.137 (s10 0.28 /
0.28), none at the cap; `mu_canon_x` mean −0.36, |μ| median 0.51, saturated 0.065;
corr($p_{fire}$, $p_{zoom}$) −0.09 (s10 0.53), $p_{zoom}$ 0.78.

Same summary on 571 save_24 (`--analyze-only` through the run view, 19:22): ratio 14.4
(aligned-and-close 0.825, n 527; off-axis 0.057), deterministic aligned 0.43 / off-axis 0.023;
turret < 5° 0.414, median target distance 128 m; σ canon_x / canon_y median 0.352 / 0.148 (572:
0.148 / 0.137 — turret-yaw σ 2.4 × narrower in 572 at equal save, in line with its
`alpha_canon_x` off the floor since ≈ 460 k); `mu_canon_x` mean +0.42, |μ| median 0.45, saturated
0.056; corr($p_{fire}$, $p_{zoom}$) −0.16, $p_{zoom}$ 0.92.

## Reading

Prediction written before the 571 probe: if the horizon acts, 572 below 571 beyond 3 se on
shells by 5 s **and** on emptied by 10 s at equal hit / shell; if not, equal within se.

- Verdict: **not met**. Shells by 5 s 10.4 vs 11.5 (−3.0 se, at the threshold); emptied by 10 s
  0.28 vs 0.23 (+1.8 se, not lower); hit / shell equal (−1.3 se). At save_24 and side 300 the
  200 s horizon does not make the tanks keep their reserve better than the 50 s one.
- Established, the one difference in the predicted direction: 572 fires its first shells more
  slowly — 3.5 vs 5.1 shells per tank by 2 s (−7.6 se), 6.1 vs 8.1 by 3 s (−7.9 se). It is
  caught up by 10 s (15.9 vs 16.0) and does not delay the emptying: tank-episodes that empty
  0.49 vs 0.48, emptied by 5 s 0.13 vs 0.13.
- Against the prediction, within 2.5 se: 572 is drier later (dry among tanks alive at 10 s 0.41
  vs 0.32, +2.4 se; at 30 s 0.82 vs 0.66, +2.3 se) and its trigger is less selective off axis
  (armed $p_{fire}$ ≥ 20° 0.12 vs 0.060, +3.8 se; shots ≥ 20° 0.13 vs 0.10, +2.5 se).
- Established: the save_10 → save_24 saving is training time, present under both horizons —
  emptied by 10 s 0.38 → 0.28 (572) and 0.46 → 0.23 (571), shells by 3 s 9.0 → 6.1 and 9.6 →
  8.1, off-axis trigger 0.28 → 0.12 and 0.32 → 0.060. 571 then reaches 0.19 / 5.5 / 0.057 at
  save_48.
- The save_10 gap in favour of 572 (emptied by 10 s −3.0 se, first empty ≈ 1 s later) is not
  reproduced at save_24 (+1.8 se, first empty −1.8 se): seed-level, as flagged then.
- Answer to the developer's question: neither a dump nor a held reserve. The starting reserve
  still goes in ≈ 5 s (10.4 shells per tank by 5 s for 10 at the start, refunds included), less
  fast than at save_10 (13.3), and half of the tank-episodes still empty it.
- Limits: train rules, side 300 only (bin 0, 17 % of 572's episodes at 648 k), one seed per run,
  22 rows read without multiplicity correction. No game reading: the G4 decision rule (game
  matches at save_32 / save_48, dry within 10 s) is untouched.
- Leads, no cause attached: 572 turret < 5° 0.455 vs 0.54 at s10 with σ canon halved;
  `mu_canon_x` mean −0.36 (one-sign share not computed); trigger no longer coupled with zoom.

## Next

- Game matches at save_32 (≈ 22:10 on 12-11) and save_48: the decision rule. Launch ⟹ G7.
- Side 500 (bins 2–3, where 572 trains now; game side 500 ≡ training side 687): not probed in
  either run at save_24.
