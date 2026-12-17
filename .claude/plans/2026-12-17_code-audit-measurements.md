# Plan — the leads of the code audit: measured, then put to the developer

## Goal

Every lead of `.claude/knowledge/comparisons/2026-12-17_code-audit-leads.md` has a verdict written in that note (done),
and the remedy of each lead the developer keeps has gone through its gate. No product change is made by this plan.

## Decided

- 2026-12-17, answer « Mesurer d'abord » to « Par quoi on commence ? »: every lead is measured before any fix,
  bugs included.
- 2026-12-17, launch gate: the batch of measurements authorised.
- 2026-12-17, behaviour gate (loss): the chunk re-run of actor and critic restarts the liquid state at every episode
  start inside the chunk, as acting does; chunks unchanged (row in `docs/decisions.md`).
- 2026-12-17, design gate: `LiquidActor::act_sequence(vision, panorama, sensors, opening_x, episode_starts)` and
  `LiquidCritic::value_sequence(vision, panorama, sensors, opening_x, episode_starts)`, `opening_x` [B, T,
  neuron_number] the state each step opened with when acted, `episode_starts` [B, T]; `x_t` removed. Callers: the
  trainer (FlatRows chunks the hidden states and the episode starts) and the probes `panorama_gradients`,
  `trigger_gradients`, `drive_cut_replay`, `chunk_reset_check`.
- 2026-12-17, formulation gate (episode), principle only: the episode ends when no tank is armed and no shell in
  flight can still reach a tank (replaces the 2026-12-01 rule's wait for every shell in flight); the criterion is open.

## Verdicts (detail in the note)

- Established: the liquid state is not reset at an episode start inside a training chunk (578 s2: first decision after
  a mid-chunk start median |log-ratio| 0.44, 78 % beyond the clip; 7 % of live rows, 45 % of armed rows). Fixed in
  `ce348400`; same tool on 578 s2 after the fix: none beyond the clip.
- The fix does not speed learning: run 579 (578 + the fix) fails the decision rule written before it, CSV rows
  43–58 k hit per shell 0.203 (rule ≥ 0.23, 578: 0.21) and dry share 0.82 (rule < 0.74, 578: 0.79) ⟹ the fix stays
  as a consistency fix, no probe or game match on it.
- Refuted or negligible: deterministic trigger threshold as the game-dump cause, lead on a moving target as the yaw
  offset, shell-on-shell hits, under-terrain shells.
- Small, below its rule: clearance-blocked potential at fire (2.6 % of aligned shots against 0.6 %).
- Within noise: zoom wandering (578 s2, zoom on − policy 1.8 points).

## Steps left

1. ▶ Put the Open pieces to the developer, one question per piece, the measured figure in each, each through its
   gate. The plan is deleted when every Open piece has an answer.

## Open (each with its gate)

| lead | measured | gate | options |
|---|---|---|---|
| dry tail: the criterion « no shell can still reach a tank » | lost shells fly up to 20 s touching nothing; hits land within 15–35 decisions (p99 of the probe exports of 570–579), rarely up to 189 | formulation (episode) | where the lost shells go (export their position at expiry), then a geometric criterion · a flight-time bound · a ballistic prediction |
| credit through flight time | critic does not separate hit and miss shots below 8 decisions of flight (570 s36) | formulation (credit) | landing pay credited to the fire step · shells in flight in the critic's input · unchanged |
| random palette per item | never varied | formulation (input production) | one colour per class (terrain, tanks, decor) · random per class · unchanged |
| clearance-blocked potential | 2.6 % vs 0.6 % of aligned shots | formulation (reward) | exclude shells from the ray · unchanged |
| light space, zero-depth contacts, shell-on-shell, under-terrain spawn | negligible or unmeasured | behaviour | fix as one batch · leave |
| 579 regression after 105 k | canon σ ×1.7 (side 300, save_3 81 k → save_5 135 k), turret < 5° 0.39 → 0.34; σ rose through the actor's shared trunk (+0.35 to +0.84 log), not the σ head; PPO pull on σ −0.008 to −0.013 per row, entropy bonus 25–50× smaller (`runs/…_train_579_ppo_liquid/probes/`) | launch (measurement) | measure which actor-loss term (μ, trigger, zoom, entropy) moves the trunk, save_3 vs save_5 · record as undecided |
