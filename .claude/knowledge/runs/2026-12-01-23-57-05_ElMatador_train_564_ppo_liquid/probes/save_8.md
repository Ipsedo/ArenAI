# 564 save_8 — probe (2026-12-02)

Run 564, save_8 ≈ 216 k, **D 300** (run running, GPU shared with it). Binary
`build/arenai_agent/arenai_agent_probe`, mtime 23:50 (script dates it at `55078d56`), but
`make` finds it up to date with the tree at `fe4dd322` and `libarenai_core.so` carries
`spaced_positions`: built from the uncommitted spaced-spawn code before its commit ⟹ = run code;
launched with `--force`. Train rules, game shell rule (10 shells, +2 per hit, max 30, no refill),
32 tanks, 4 episodes × sides 550 / 1000, stochastic. Launch asked by the developer, 07:17 → 07:19.

**Caveat**: both standard sides are beyond the training curriculum (D 300); side 550 is the
nearest out-of-distribution reading, side 1000 far out. The run is declared not comparable to
previous runs; 563 s15 (D 900) numbers below are context, not a comparison.

| measure (550 / 1000) | 564 s8 | 563 s15 (context) |
|---|---|---|
| p_fire armed 0–2° / ≥ 45° | 0.63 / 0.31, 0.36 / 0.29 | — |
| p_al / p_off | 0.865 (n 9, noise) / 0.310, – / 0.294 | 0.925 / 0.118, 0.882 / 0.092 |
| deterministic aligned / off | 0.585 / 0.116, 0.143 / 0.096 | — |
| hit / shell | 0.178 / 0.007 | 0.215 / 0.131 |
| shots at 0–5°: share, hit/shell | 0.565, 0.287 / 0.256, 0.019 | — |
| % emptied, empty_s median (p10–p90) | 0.969, 3.9 s (2.5–7.2) / 0.992, 4.0 s (2.7–6.0) | 0.641, 5.7 s / 0.750, 6.9 s |
| disarmed share | 0.729 / 0.805 | — |
| turret < 5° (best target) | 0.530 / 0.289 | 0.186 / 0.154 |
| share μ canon_x > 0 | 0.65 / 0.79 | 0.86 / 0.91 |
| median \|μ canon_x\| | 0.34 / 0.48 | 0.70 / 0.77 |
| \|μ\| on nearest < 5°, < 60 / 60–100 m (550) | 0.20 / 0.22 | 0.06 / 0.06 (side 1000) |
| \|μ\| nearest > 5° off, < 100 m (550) | 0.27–0.43 | 0.35–0.80 |
| mu_toward 5–30°, < 60 / 60–100 m (550) | 0.72 / 0.66 | 0.55–0.73 |
| σ canon x / y median | 0.21 / 0.24, 0.29 / 0.31 | — |
| median miss | 18.4 m / 106 m | — |

## Reading

- **Dump**: established at both sides. 97–99 % of tank-episodes empty the 10-shell reserve,
  median 3.9–4.0 s after spawn; tanks then live disarmed (73–80 % of decisions) until the
  all-dry end. Consistent with the CSV (`dry` ≈ 0.7, `ep` ≈ 30 s, `fire` blind to it).
- **Trigger**: selective at side 550 (0.63 at 0–2° vs 0.31 at ≥ 45°), but with an off-axis
  floor ≈ 0.30 — that floor at a 1/6 s cooldown is what empties the reserve in ≈ 4 s. At side
  1000 (out of distribution) nearly flat (0.36 vs 0.29); deterministic aligned 0.14 ⟹ mostly
  mute in game at long range.
- **Shooting**: at 550 aligned shots (56 %) carry the hits (0.29/shell), 15 % fired ≥ 20° off
  hit nothing. At 1000 hit/shell 0.007, median miss 106 m: long range not learnt (never trained).
- **Turret**: one-sign share 0.65 / 0.79 and median |μ| 0.34 / 0.48 — sweep weaker than
  562/563 at their probes (0.86–0.91, 0.70–0.80), with a partial brake on target (|μ| 0.20–0.22
  vs 0.27–0.43 off) and toward-turning 0.66–0.72 at 5–30° under 100 m. Confounded by D (300 vs
  900) and the three changes of the run.
- σ canon medians 0.21–0.31, none at cap, μ not saturated.

## Established vs undecided

Established (train rules, one seed, D 300): reserve dumped in ≈ 4 s on ≈ 98 % of tank-episodes;
trigger selective at 550 with a 0.30 off-axis floor; no long-range competence at 1000.
Undecided: whether the dump also happens at the training side (300); whether the weaker sweep
holds as D grows.

## Next

- Probe save_8 at side 300 (in-distribution): does the dump/off-axis floor persist where the
  policy is trained? (~2 min).
- Later saves at D ≥ 550 to read 550 in distribution.
