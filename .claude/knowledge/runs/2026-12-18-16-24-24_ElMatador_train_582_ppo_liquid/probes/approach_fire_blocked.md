# Approach with fire blocked beyond 100 m: does a policy that keeps its shells drive toward enemies?

Question (idea-scout, 2026-12-19): is the dump the bottleneck of approach (idea « slow trigger ») or must approach be
credited directly (idea « range potential »)? Decision rule written before the launch: the slow-trigger idea holds
iff, fire blocked, save_4's share of 1 s moves with cos > 0.7 toward the nearest enemy is ≥ save_0's + 0.10 and its
median nearest distance falls over the episode; else the range-potential idea is favoured.

Probes, binary `build/arenai_agent/arenai_agent_probe` at `921d0466` (`--fire_within`, nearest enemy exported; no
inference change), stochastic, 4 episodes, 582's `config.json`, 2026-12-19 00:18–01:02, GPU free. Exports
`<run>/probes/save_{4,0}_side{550,1000}_fw100` and `save_4_side{550,1000}_nearest` (fire free). Reading
`.claude/skills/probe-checkpoint/scripts/approach_reading.py` (1 s displacement on the direction to the nearest
living enemy, moving tanks > 1 m/s).

| export | episode s | hits / tank-ep | median speed m/s | cos mean | cos > 0.7 | nearest at 0 / 60 / 120 s, m |
|---|---|---|---|---|---|---|
| save_0 fw100, side 550 | 127 | 0.109 | 0.9 | +0.047 | 0.25 | 72 / 66 / 68 |
| save_4 fw100, side 550 | 108 | 0.164 | 0.9 | +0.061 | 0.27 | 70 / 63 / 59 |
| save_4 free, side 550 | 4.7 | 0.078 | 1.3 | +0.063 | 0.28 | 74 / – / – |
| save_0 fw100, side 1000 | 180 | 0.016 | 0.9 | +0.041 | 0.27 | 129 / 125 / 121 |
| save_4 fw100, side 1000 | 180 | 0 | 1.0 | +0.049 | 0.27 | 126 / 116 / 118 |
| save_4 free, side 1000 | 7.5 | 0.031 | 1.3 | +0.042 | 0.24 | 128 / – / – |

Verdict: rule not met (cos > 0.7: +0.02 at side 550, 0.00 at side 1000; distance falls as for save_0): the
slow-trigger idea is refuted as stated, the range-potential idea favoured. Kept shells do not make this policy
drive toward enemies.

Also measured: every tank, random or trained, is almost still — median speed 0.9–1.3 m/s against ≈ 19.5 m/s at top,
moving share 0.41–0.52. The nearest enemy at spawn is 70–74 m at side 550 and 126–129 m at side 1000 (32 tanks).
Fire held to under 100 m at side 550: 21 hits in 128 tank-episodes against 10 fire free (counts small).
