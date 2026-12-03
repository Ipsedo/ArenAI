# train_566_ppo_liquid — probe save_7 (sides 250 / 444) vs 565 save_7

| | |
|---|---|
| save / index | save_7, 189 k; teacher on bin 0 (250–444) at p 0.53–0.68 since ≈ 120 k |
| reference | 565 save_7, 189 k, trained at side 250 only (D 250 until 232 k), same probe, same sides |
| binary | `build/arenai_agent/arenai_agent_probe`, built 2026-12-03 10:53 at `4296ec5a`; diff vs run code = `episode_nb_kills` → `episode_shooting` accessor only (no inference effect), `--force` |
| mode | 4 episodes per side, stochastic, 32 tanks, shells 10 / +2 per hit / max 30, GPU shared with the running training 566 |
| purpose | separate « CSV hit 0.10 = mix of sides » from « real lag in the near bin »; launch authorised 2026-12-03 (G7); 4 launches took 3 min 08 s (announced ≈ 11) |

## Summary (bold = better of the two runs at that side)

| side | run | hit/shell | h < 5° | p_fire 0–2° | p_al / p_off | turret < 5° | σ canon x / y (p50) | %emptied | %disarmed | shots/tank/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 566 s7 | 0.243 | 0.318 | 0.573 | 0.60 / 0.45 | 0.444 | 0.267 / 0.214 | 0.93 | 0.62 | 0.94 |
| 250 | 565 s7 | **0.333** | **0.434** | **0.769** | **0.82** / 0.47 | **0.466** | 0.220 / 0.192 | **0.82** | **0.51** | 1.23 |
| 444 | 566 s7 | 0.119 | 0.179 | 0.533 | 0.66 (n 26) / 0.44 | 0.476 | 0.284 / 0.234 | 1.00 | 0.76 | 0.70 |
| 444 | 565 s7 | **0.186** | **0.254** | **0.762** | **0.79** (n 17) / 0.45 | **0.493** | 0.187 / 0.165 | 0.98 | 0.78 | 0.62 |

Instrument check: 565 s7 at side 250 hit/shell 0.333 = its CSV hit 0.324 at 180–200 k (side 250).

## Reading (train rules, indicators — no game verdict)

- 566 s7 is behind 565 s7 at both ends of its own near bin: hit/shell 0.243 vs 0.333 at 250,
  0.119 vs 0.186 at 444 (≈ 2 000 shells per cell, binomial se ≈ 0.01). 565 never trained at 444
  and still does better there than 566, which did.
- 566 at side 250 (0.243) = 565's CSV level at ≈ 30–45 k index (0.23–0.25): ≈ 150 k behind at
  equal index, but far above what the mixed-side CSV hit (0.08–0.11) suggested.
- Prediction written before the launch (« bin width »: 566 at 250 in 0.10–0.20; « no lag »:
  ≥ 0.28): observed 0.243, between the two ⟹ a real lag, smaller than the CSV reading; the
  0.11 « bin-0-only » regression estimate of the CSV was too low.
- hit/shell falls with the side for both runs (565: 0.333 → 0.186; 566: 0.243 → 0.119): a CSV
  hit averaged over drawn sides is not comparable with a single-side CSV hit.
- What differs is convergence, not aim: turret < 5° equal (0.44–0.48 vs 0.47–0.49); 566 has the
  less selective trigger (p_fire aligned 0.57 vs 0.77), the wider canon σ and fewer hits per
  aligned shot (0.32 vs 0.43).
- Not measured: sides > 444 (whether the far episodes of 566 bought anything there).
