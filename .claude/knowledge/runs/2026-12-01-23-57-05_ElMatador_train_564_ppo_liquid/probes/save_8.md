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
Undecided: whether the weaker sweep holds as D grows (the dump question is settled by the
side 300 section below).

## Next

- Later saves at D ≥ 550 to read 550 in distribution.

## Side 300 (in distribution, D 300) — 07:21 → 07:22, asked by the developer

| measure | side 300 | side 550 | side 1000 |
|---|---|---|---|
| p_fire 0–2° / ≥ 45° | **0.73** / 0.35 | 0.63 / 0.31 | 0.36 / 0.29 |
| p_al / p_off (n al) | **0.875** / 0.356 (286) | 0.865 / 0.310 (9) | – / 0.294 |
| deterministic aligned / off | **0.729** / 0.162 | 0.585 / 0.116 | 0.143 / 0.096 |
| hit / shell; at 0–5° | **0.367; 0.505** | 0.178; 0.287 | 0.007; 0.019 |
| % emptied, empty_s median (p90) | **0.688, 5.3 s (16.9)** | 0.969, 3.9 s (7.2) | 0.992, 4.0 s (6.0) |
| disarmed share | **0.362** | 0.729 | 0.805 |
| median life | 11.4 s | 23.7 s | 23.9 s |
| turret < 5° | 0.482 | **0.530** | 0.289 |
| share μ canon_x > 0, median \|μ\| | 0.60, 0.28 | 0.65, 0.34 | 0.79, 0.48 |
| \|μ\| nearest < 60 m: < 5° / > 5° off | 0.21 / 0.30–0.31 | 0.20 / 0.27–0.39 | — |

Reading:
- The off-axis floor is **learnt**, not an out-of-distribution artefact: p_off 0.356 at the
  training side (≥ the 0.29–0.31 of 550 / 1000).
- The dump is mostly an **out-of-distribution** effect: at side 300 hits refund shells
  (+2 per hit, hit/shell 0.37 ⟹ net cost ≈ $1 - 2 \times 0.37 = 0.26$ shell per shot), 31 % of
  tank-episodes never empty the reserve and disarmed falls to 0.36. At 550 / 1000 the same
  trigger misses (0.18 / 0.007) and empties the reserve in ≈ 4 s.
- Sweep: weakest at the training side (one sign 0.60, |μ| 0.28); one-directionality grows with
  side (0.60 → 0.65 → 0.79), as 562's sweep grew with D.

Established (one seed, D 300): off-axis trigger floor ≈ 0.35 learnt; reserve held at the
training side through hit refunds, dumped in ≈ 4 s beyond it; sweep weak in distribution,
growing with range.
