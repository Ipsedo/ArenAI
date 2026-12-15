# Run 575, save_2 — panorama swap, far aim, reserve (side 500), vs 574 save_2

| | |
|---|---|
| save | save_2, index ≈ 54 k, frontier bin 0 (side ≈ 290 trained; side 500 never seen) |
| binary | `build/arenai_agent/arenai_agent_probe` at `7ce5c712`; `--force`: diff vs run code = reward / probe `aim_p` only, no network / observation / dynamics change (same for 574 s2) |
| setup | side 500, 8 episodes, 32 tanks, sampled actions, economy 10 / 2 / 30, CUDA, GPU shared with training 575; plain + `--swap_panorama` per run, 21:14–21:20 (2026-12-14) |
| reference | 574 save_2 (equal index, same binary) |

## Panorama swap (turret < 5° of best target, step ≥ 10, per-episode mean ± sd)

| | plain | swapped | Δ |
|---|---|---|---|
| 575 s2 | 0.402 ± 0.041 | 0.298 ± 0.031 | **−0.105 (−5.8 se)** |
| 574 s2 | 0.323 ± 0.076 | 0.276 ± 0.044 | −0.047 (−1.5 se) |

575 reads the panorama at 54 k: the drop is in every distance bucket (0–60 m aligned 0.51 → 0.12, hit / shell
0.34 → 0.01; ≥ 250 m 0.59 → 0.46). Lineage: 574 s9 +0.007, 570 s4 −0.084, 570 s36 −0.15.

## Far aim (armed share with turret < 5°; hit / shell by best-target distance)

| distance | 575 aligned | 574 aligned | 575 hit/shell ↑ | 574 hit/shell ↑ | median angle at fire 575 / 574 ↓ |
|---|---|---|---|---|---|
| 0–60 m | 0.51 | **0.70** | 0.34 | **0.52** | 6.0° / **3.2°** |
| 60–100 m | 0.36 | **0.51** | 0.10 | **0.23** | 10.4° / **6.1°** |
| 100–150 m | 0.29 | **0.50** | 0.04 | **0.17** | 8.1° / **5.2°** |
| 150–250 m | **0.42** | 0.38 | 0.03 | **0.05** | **5.7°** / 7.3° |
| ≥ 250 m | **0.59** | 0.51 | 0.02 | **0.03** | 4.0° / 4.1° |

575 aims worse than 574 under 150 m at equal index (hit / shell overall 0.053 vs 0.127, −4.1 se); beyond 150 m
neither hits (≤ 0.05). Higher aligned share beyond 150 m without hits = turret pointed at far targets, not laid.

## Reserve and trigger

Both dump the reserve as before: emptied by 10 s 0.98 vs 0.96, first empty median 3.1 vs 2.9 s. Trigger not
selective in either (aligned p_fire 0.42 vs off-axis 0.44; 574 0.51 / 0.52); 575 fires less off axis (−12 se) but
equally less aligned.

## Conclusions

- Established (one seed, 8 episodes): panorama read at s2 (−5.8 se), first in lineage this early.
- Established: aim under 150 m below 574 at equal index; no far aim (> 150 m) in either.
- Within noise: reserve dump, share of aligned shots.
- Caveats: side 500 beyond trained sides; 575's three changes confounded (G5 imposed).

## Reward decomposition (plain export `save_2_side500_rewards.csv`, read 2026-12-14 22:10)

The probe binary (built 18:28, before `abdbde2a`) pays the run's reward: every row without a landing has
`reward − hit − kill − received − death` in $[-0.001, 0.01] = w R(m)$ (0 of 52 208 outside), and single-shell
hit rows reach `reward − kill` 1.196 > 1.01 (hit pay inside). The « diff vs run code = reward » of the table
above does not hold for the reward.

Mean per tank-decision, ×1e-3, episode mean ± se (8 episodes, 54 912 tank-decisions; virtual term on the 2 704
landing rows imputed at the episode mean):

| term | value |
|---|---|
| landed shell bell $\sum R(d_k)$ | −2.36 ± 0.43 (bounds −2.90 / −2.31) |
| hit pay $h$ | +0.41 ± 0.08 |
| received | −0.41 ± 0.08 |
| death | −0.12 ± 0.05 |
| kill | +0.03 ± 0.02 |
| virtual shell $w R(m_t)$ | −0.07 ± 0.06 |
| total | −2.52 ± 0.46 |

Virtual shell per decision: 0.38 at the floor (< −0.9e-3: no enemy in sight or miss beyond ≈ 32 m), 0.16
positive, 0.043 above 5e-3 (miss under ≈ 2.3 m); median −0.59e-3.

- Established (side 500, never trained, sampled actions): the virtual shell term nets to zero within its se; the
  mean reward is the landed shells' well (shells landing far from any enemy).
- Scope: a mean level, not a gradient share; the training side (≈ 290) is read from the CSV (`../analysis.md`).

## Off-axis turn against the virtual shell's floor (plain exports)

Question: does the gun turn toward an enemy far off its axis, where the virtual shell is flat? Instrument:
`.claude/skills/probe-checkpoint/scripts/off_axis_turn.py 574=<574 s2 prefix> 575=<575 s2 prefix>` (0.5 s). Rows:
living tanks, step ≥ 10, nearest enemy < 150 m (every row), armed and dry together (dry 0.89 in both). Floor =
$w R(m)$ paid at the end of the previous decision < −0.9e-3 (nobody in sight, or miss beyond ≈ 32 m); slope
otherwise; decisions on which a shell lands (shots export) carry no virtual reading and are left out; both exports
come from the same binary, so 574's rows carry the virtual term too. Target of the command readings = the nearest
enemy by distance (`yaw`), not the reward's best-laid enemy in sight. Per-episode mean ± se, 8 episodes each.

Prediction written before the reading: if the flat zone limits the turn, 575 turns on the slope only (floor ≈ 574,
slope > floor); if it does not, 575 turns on the floor too, above 574.

| | 574 s2 | 575 s2 | (575 − 574) / se |
|---|---|---|---|
| decisions on the floor ↓ | 0.600 ± 0.031 | **0.382** ± 0.014 | −6.3 |
| floor at t ⟹ off the floor at t + 1 s ↑ | 0.049 ± 0.005 | **0.124** ± 0.010 | +6.7 |
| floor at t ⟹ $w R(m)$ > 0 at t + 3 s ↑ | 0.007 ± 0.001 | **0.026** ± 0.003 | +5.3 |
| nearest beyond 22.5°, floor: commanded rotation toward it (°/decision, max 18) ↑ | +0.002 ± 0.005 | **+0.041** ± 0.017 | +2.2 |
| same, slope ↑ | −0.007 ± 0.017 | **+0.034** ± 0.012 | +2.0 |
| nearest beyond 22.5°, floor: corr(tanh μ canon_x, sign yaw), negative = toward ↓ | +0.001 ± 0.019 | **−0.103** ± 0.029 | −3.0 |
| same, slope ↓ | −0.017 ± 0.018 | **−0.086** ± 0.024 | −2.3 |
| nearest within 5°, slope: commanded rotation toward it ↑ | **+0.739** ± 0.071 | +0.039 ± 0.007 | −9.8 |

575 floor − slope, commanded rotation beyond 22.5°, paired per episode: +0.007 ± 0.018.

- Established (one export each, side 500 never trained at 54 k): 575's gun sits on the virtual shell's floor on
  fewer decisions and leaves it within 1 s 2.5 times as often as 574's.
- Within noise: the command toward the nearest beyond 22.5° is above 574's by ≈ 2 se; at 0.04 °/decision it is
  not a turn (571 s10, another reward: 0.17–0.50 beyond 30°).
- Prediction « the flat zone limits the turn » not met at this save: no floor / slope contrast in 575.
- Established: within 5° of the nearest, 575 commands 19 times less rotation toward it than 574 (−9.8 se), in
  line with its worse aim under 150 m above.
- Scope: floor exits include enemy and chassis motion; 575 vs 574 carries three changes (G5 imposed); the
  one-frame lag of the geometry readers biases the < 5° band in both exports alike.
