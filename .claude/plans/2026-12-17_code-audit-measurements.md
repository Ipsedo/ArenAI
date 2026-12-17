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

## Verdicts (detail in the note)

- Established: the liquid state is not reset at an episode start inside a training chunk (578 s2: first decision after
  a mid-chunk start median |log-ratio| 0.44, 78 % beyond the clip; 7 % of live rows, 45 % of armed rows).
- Refuted or negligible: deterministic trigger threshold as the game-dump cause, lead on a moving target as the yaw
  offset, shell-on-shell hits, under-terrain shells.
- Small, below its rule: clearance-blocked potential at fire (2.6 % of aligned shots against 0.6 %).
- Within noise: zoom wandering (578 s2, zoom on − policy 1.8 points).

## Steps left

1. ▶ Chunk reset fix, as decided: `liquid_actor`, `liquid_critic`, `liquid_ppo_trainer` (FlatRows, ChunkIndex),
   the four probes; `docs/neural_architecture.md` if it describes the chunk re-run. Verified by `chunk_reset_check`
   on 578 save_2: every row, episode start or not, |log-ratio| at float noise (p99 < 1e-2); then `final-check`.
2. Training gate for a run with the fix (the developer launches it).
3. Put the other Open pieces to the developer, one question per piece, the measured figure in each. The plan is
   deleted when every Open piece has an answer.

## Open (each with its gate)

| lead | measured | gate | options |
|---|---|---|---|
| dry tail | 83 % of live decisions dry, armed 6.5 % (578 s2) | formulation (episode) | shell lifetime bound to the arena · cut when no tank is armed and no shell can still land on a tank · unchanged |
| credit through flight time | critic does not separate hit and miss shots below 8 decisions of flight (570 s36) | formulation (credit) | landing pay credited to the fire step · shells in flight in the critic's input · unchanged |
| random palette per item | never varied | formulation (input production) | one colour per class (terrain, tanks, decor) · random per class · unchanged |
| clearance-blocked potential | 2.6 % vs 0.6 % of aligned shots | formulation (reward) | exclude shells from the ray · unchanged |
| light space, zero-depth contacts, shell-on-shell, under-terrain spawn | negligible or unmeasured | behaviour | fix as one batch · leave |
