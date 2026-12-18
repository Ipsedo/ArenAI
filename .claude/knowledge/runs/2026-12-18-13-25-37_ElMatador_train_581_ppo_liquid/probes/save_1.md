# train_581_ppo_liquid — probe save_1 (index 27 k), against save_0

| | |
|---|---|
| binary | `build/arenai_agent/arenai_agent_probe`, built 13:14 at `c22cd3d0` |
| run code | `965f9d26` (the JSON's `run_commit` `df98454c` is a docs commit picked by the 90-min rule: wrong) |
| compatibility | diff `c22cd3d0..965f9d26` on inference = removal of `episode_shooting()` (curriculum counter), no effect: `--force` |
| conditions | sides 550 and 1000, 4 episodes each, 16 tanks, stochastic, economy of `config.json` (10 / 2 / 30); GPU shared with run 581 training |

## Summary (save_1 / save_0)

| | side 550 | side 1000 |
|---|---|---|
| armed p_fire, ≥ 20° off axis | 0.479 / 0.500 | 0.475 / 0.500 |
| aligned & < 40 m decisions | 0 / 0 | 0 / 0 |
| hit / shell | 0 / 0.0042 | 0 / 0.0022 |
| turret < 5° | 0.005 / 0.114 | 0.007 / 0.087 |
| median best angle | 40.7° / 18.3° | 38.5° / 18.2° |
| μ canon_y mean | −0.253 / ≈ 0 | −0.257 / ≈ 0 |
| σ canon x / y p50 | 0.273 / 0.268 (save_0 0.299) | 0.275 / 0.268 |
| first empty reserve, median | 2.8 s / 2.9 s | 2.9 s / 2.9 s |
| shells landed per tank (side 1000, reserve reading) | — | 2.6 ± 0.4 / 7.0 ± 0.5 (−13 se) |
| episode length | — | 6.8 ± 0.8 s / 5.7 ± 0.9 s |

## Reading

- Trigger: flat over angle at 0.48, 0.02 below its initial 0.5; no aligned-and-close decision exists at these
  sides (the 40 m criterion is never met), so selectivity is unreadable.
- Dump: every tank empties its reserve by ≈ 3 s, as save_0. The episode ends at ≈ 6–7 s (all dry, no reachable
  shell): an episode is a spawn and one salvo.
- Shots: 640 shells fired per side, 168 land at side 1000 against 446 at save_0. Most shells no longer land.
- Heads: μ canon_y has moved to −0.26 on both sides (save_0 ≈ 0), the only μ off zero; σ narrows 0.30 → 0.27.
  Turret within 5° drops 15×, median angle 18° → 39°.

## Established vs undecided

- Established (64 tank-episodes per side, every episode): no hit; reserve emptied by 3 s; episodes of 6–7 s; a gun
  elevation bias μ canon_y ≈ −0.26 at 27 k; shells landing 7.0 → 2.6 per tank.
- Undecided: whether the turret-angle drop is the elevation bias alone (if the angle includes pitch) or a yaw
  regression; it conflicts with the CSV aim potential `phi` rising over 0–40 k. Sign of μ canon_y vs gun up/down
  not read here (on 580 the bias held the gun at ≈ −20°).

## Next

- Deterministic probe of save_1 (gun angle, as on 580 save_11).
- Same probe at save_3–4 (≈ 80–110 k): does μ canon_y keep drifting, does any hit appear.
