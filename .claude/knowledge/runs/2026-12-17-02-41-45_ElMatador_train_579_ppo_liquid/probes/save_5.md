# Probe 579 save_5 vs save_3 — before / after the spawn square grows (2026-12-17)

- save_3 = index 81 k (CSV hit 0.253, kill/ep 8.0, Hc −0.21, bin 0 only); save_5 = 135 k (hit 0.183,
  kill/ep 3.7, Hc +0.13, bins 0–1 open since 110 k).
- Binary `build/` 02:36 at `69f6e01d`, run code `ce348400`: the diff touches only `act_sequence`
  (training re-run), not acting ⟹ `--force`. Sides 300 (bin 0) and 500, 8 episodes, stochastic, CUDA,
  GPU shared with training 579.
- Decision rule written before: policy regressed ⟸ at side 300 save_5 hits less per shell and aims
  less well than save_3; equal ⟹ the CSV drop comes from the spawn mixture.

| side | metric | save_3 | save_5 |
|---|---|---|---|
| 300 | hit / shell (± se over episodes) | **0.265 ± 0.016** | 0.234 ± 0.017 |
| 300 | turret < 5° | **0.392** | 0.344 |
| 300 | median canon σ x / y | **0.241 / 0.216** | 0.415 / 0.369 |
| 300 | p_fire armed aligned / off-axis | 0.788 / 0.713 | 0.781 / **0.512** |
| 300 | shots / tank / s | 1.055 | 0.821 |
| 500 | hit / shell | **0.103 ± 0.015** | 0.075 ± 0.009 |
| 500 | turret < 5° | **0.381** | 0.279 |
| 500 | median canon σ x / y | **0.308 / 0.287** | 0.463 / 0.430 |
| 500 | first empty reserve (median s) | 2.4 | 3.2 |

## Reading

- Established: canon σ rose ×1.5–1.7 between the saves, on both sides (medians over ≈ 55 k
  decisions); it is the CSV Hc rise. Every α is at its floor 1e-4 and the estimated entropy (≈ +0.2)
  is above the target −1, so the entropy bonus is not what widens σ.
- Turret within 5° of a target fell 0.39 → 0.34 (side 300) and 0.38 → 0.28 (side 500).
- Within noise one by one, same sign on both sides: hit / shell −1.4 se (300), −1.7 se (500).
- The trigger did not degrade: off-axis fire fell 0.71 → 0.51 at side 300 (selectivity 1.10 → 1.53).
- Verdict under the rule: the policy regressed at side 300 in aim (turret, σ), not only in the CSV
  mixture; the loss in hit / shell is not established alone.
- Undecided: what widens canon σ after 105 k while α is at its floor (policy-gradient pressure on
  σ, bin-1 opening, other).
