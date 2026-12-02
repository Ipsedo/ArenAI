# 564 save_0 — probe at the game distances (2026-12-02)

Run 564, save_0 (untrained, random reference). Binary `build/arenai_agent/arenai_agent_probe`
built 08:49 at `c0eb2ebf` + the uncommitted default change of `arenai_agent_train` (`eacbb3e5`),
no inference diff with the run code `fe4dd322`. Train rules, game shell rule, 32 tanks,
4 episodes × sides 707 / 1414, stochastic. Launch authorised by the developer (G7), 09:04:31 →
09:06:02, GPU shared with the running training.

Purpose: random floor of the hit signal at the game distances — side 707 at 32 tanks =
$d_{min}$ 75 m (game, side 500, 16 tanks), side 1414 = 150 m (match side 1000) — as the fast
evaluator of « a fixed share of episodes drawn on the game distribution from the start ».
Decision rule written before the launch: hit/shell ≥ 1 % ⟹ the share carries signal from the
start; ≈ 0 ⟹ the share is wasted early.

| measure | side 707 | side 1414 |
|---|---|---|
| hits / shells fired (log, 4 episodes) | 3 / 1286 = 0.23 % | 2 / 1284 = 0.16 % |
| hits per episode (32 tanks) | 0.75 | 0.5 |
| kills | 0 | 0 |
| p_fire armed, every angle bucket | 0.501 | 0.501 |
| first empty reserve, median | 2.8 s | 2.7 s |
| emptied / disarmed share | 1.00 / 0.86 | 1.00 / 0.84 |
| turret < 5° of a target | 0.091 | 0.086 |
| median miss | — | 155 m |

## Verdict

Refuted by the written rule: the random floor is 0.16–0.23 % of shells (under one hit per
32-tank episode, no kill), 4–6 times under the 1 % bar. A share of episodes on the game
distribution from index 0 would bring almost no hit signal while the policy is untrained.
Reference at side 250: CSV `hit` 0.097 over 0–15 k (includes the first learning). Counts are
small (5 hits in all): the order of magnitude is established, not the 707 vs 1414 difference.

Not tested: the same share introduced once D has grown.
