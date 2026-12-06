# Run 569, save_6 (162 k) vs 568 save_6 — side 500

| field | value |
|---|---|
| binary | `build/arenai_agent/arenai_agent_probe` at `095064fa`, no inference diff vs `d60512c7` (569) nor `801b4d17` (568) |
| setup | side 500, 4 episodes, 32 tanks, stochastic, economy 10 / 2 / 30, CUDA, GPU shared with training 569; 569 probed 2026-12-06 11:52 (42 s), 568 s6 = existing 2026-12-05 export re-analysed |
| question | developer: CSV `Hd` of 569 drops far earlier than 568 — what is decided? Prediction written before: $H_b(p) = 0.54$ nats ⟹ p_zoom ≈ 0.77 or 0.23 |

| metric (armed, step ≥ 10) | 568 s6 | 569 s6 |
|---|---|---|
| p_zoom | 0.606 | **0.780** |
| p_fire aligned < 5° | 0.698 | 0.867 |
| p_fire off-axis ≥ 20° | 0.576 | 0.687 |
| ratio aligned / off | 1.21 (± 0.07 per-episode, earlier note) | 1.26 |
| deterministic p>0.5 aligned / off | 0.918 / **0.650** | 0.973 / 0.863 |
| corr(p_fire, p_zoom) | 0.70 | 0.81 |
| emptied reserve / disarmed | **0.844 / 0.559** | 0.898 / 0.616 |
| turret<5° | 0.671 | 0.672 |
| hit/shell (aligned) | 0.273 (0.408) | 0.269 (0.380) |
| σ canon x / y (median) | 0.067 / 0.080 | 0.071 / 0.077 |

- **Prediction met**: p_zoom 0.78 ⟹ $H_b = 0.53$ nats = CSV `Hd`. The early `Hd` drop is the zoom going to *on*.
- The zoom moves with the trigger (corr 0.81): the whole p_fire profile shifts up by ≈ 0.11–0.17 at every angle;
  selectivity ratio unchanged within noise; deterministic off-axis firing 0.86 vs 0.65 ⟹ in game (deterministic) 569 s6
  fires off-axis more; reserve emptied slightly more (0.90 vs 0.84, one seed, 4 episodes).
- Aim unchanged: turret<5°, σ canon, hit/shell equal within noise.
- Verdict: the faster `Hd` drop is a zoom/trigger level shift, not better aim nor a more selective trigger.
  The earlier lead « cleaner credit for the zoom head » is not refuted but its observable effect is a higher
  coupled zoom+fire level, not a quality gain.
