# Run 570, save_36 — is the far-aim gap due to the potential being on the nearest enemy? (side 500)

| field | value |
|---|---|
| save | save_36 (≈ 985 k); floor save_0; side reading 568 s11 (`aim_shaping_scale` 100) |
| data | existing export `save_36_side500_ep8_feat` (8 ep., stochastic, 32 tanks, 119 872 decisions, 33 330 armed with step ≥ 10); no launch |
| script | `.claude/skills/rl-hypothesis/scripts/nearest_potential_far.py <prefix> <save>` (≈ 1 s) |
| question | the developer, 2026-12-08: « n'est-ce pas dû au fait que le potential reward se base sur l'ennemi le plus proche ? » |
| code | `TrainTankEnvironment::aim_potentials` at `37d5f521`: $P_i = 0.3\,q_{ij^\ast}$, $j^\ast$ = nearest living enemy in line of sight; advantage $= \mathrm{norm}(\mathrm{GAE}_{0.95}(r/\sigma_R) + c\,F/\sigma_R)$, $F = \gamma P' (1-e) - P$, $c = 1$ |

## Potential by distance of the nearest living enemy (armed decisions)

| nearest | share | `aim_p` > 0 | `aim_p`, nearest < 5° | `aim_p`, nearest > 90° | nearest < 5° (s0 floor) | p_fire |
|---|---|---|---|---|---|---|
| 0–60 m | 0.211 | 1.000 | 0.283 | 0.153 | 0.246 (0.039) | 0.283 |
| 60–100 m | 0.440 | 0.997 | 0.284 | 0.156 | 0.157 (0.037) | 0.209 |
| 100–150 m | 0.257 | 0.985 | 0.280 | 0.162 | 0.084 (0.017, n 172) | 0.094 |
| 150–200 m | 0.091 | 0.861 | 0.226 (n 40) | 0.139 | 0.013 (–) | 0.031 |

## Turret credit: corr(turret noise toward the nearest, credit), bearing 30–90° / 90–180°

| nearest | $F$ alone (one step) | GAE events only (run critic) | GAE + 1·$F$ (run 570) | GAE + 100·$F$ (568's scale) |
|---|---|---|---|---|
| 0–60 m | +0.121 / +0.029 | +0.033 / +0.018 | +0.034 / +0.018 | +0.098 / +0.031 |
| 60–100 m | +0.101 / +0.050 | +0.011 / −0.004 | +0.013 / −0.003 | +0.080 / +0.037 |
| 100–150 m | +0.103 / +0.061 | +0.009 / −0.041 | +0.011 / −0.039 | +0.094 / +0.044 |
| 150–200 m | +0.009 / −0.012 | −0.008 / −0.011 | −0.006 / −0.013 | +0.008 / −0.013 |

se ≈ 0.015–0.02 per cell (100–150 m: n 2 149 / 4 694). sd on armed decisions: $F/\sigma_R$ 0.0037, GAE 0.242 ⟹ ratio 0.015 ($\sigma_R$ 3.11; corr(value, event λ-return) +0.52).

## Aligned < 5° on a target beyond 100 m

0.364 of armed decisions (s0 0.171; any target 0.511 vs s0 0.188); a closer enemy exists on 0.941 of them (median 89 m, 79° off). `aim_p` there 0.196 (= mean level) vs 0.259 when the far target is the nearest (n 719).

## Reading

- **Not the cause in 570.** At $c = 1$ the shaping is 1.5 % of the advantage's sd; the turret credit is the same with and without it in every band. Whatever its target, the potential is nearly absent from 570's learning signal.
- **« Nearest » is not « near ».** When the nearest enemy is at 100–150 m (0.257 of armed decisions) the potential is on (0.985), peaks at the same value (0.280 vs 0.283) and its own one-step credit equals the 60–100 m one (+0.103 / +0.061). The turret is still not turned (nearest < 5° 0.084). Beyond 150 m the potential's credit is nil (+0.009 / −0.012, n 2 894, `aim_p` > 0 only 0.861) — cause not measured (target switching or sight loss are leads).
- **Structurally true part of the hypothesis.** Aligned on a far target while a closer enemy is in sight (0.94 of far-aligned decisions) the potential pays nothing (0.196 = mean level): a potential that weighed would pull the gun off the far target. It does not weigh in 570.
- Side reading, index-confounded: 568 s11 ($c = 100$, 2 exports, n 919 / 1 185 at 100–150 m) nearest < 5° 0.36–0.50 / 0.21–0.25 / 0.09–0.13 at 0–60 / 60–100 / 100–150 m — the heavy nearest-enemy potential raised near alignment, not far alignment.
- Lead, not established: with the events alone, turning toward a far nearest enemy behind (100–150 m, 90–180°) has credit −0.041 (≈ 2.8 se, n 4 694).
- Indicators under train rules (stochastic, 32 tanks); no game outcome.
