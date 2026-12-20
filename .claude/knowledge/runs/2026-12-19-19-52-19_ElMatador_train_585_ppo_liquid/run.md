# train_585_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-19 19:52:19 |
| commit at launch | `14467c65` — feat(agent): kill a disarmed tank in training, in place of the all-dry episode end |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_585_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-20, CSV at 252 k (save_9): `starved` flat 0.93–0.95 from start to end; lifetime `s`
  5.6 → 8.0 s between 100–142 k and 200–252 k at equal spawn bin; `fire` ≥ 0.30 (trigger kept);
  bin 2 opens at 142 k (584: 64 k). No probe yet. `analysis.md`.
- 2026-12-20, probes save_1–save_9 side 290 (`probes/save_9.md`): restraint not learned by the
  decision rule (10th shell before 3 s at every save from s3, first empty 2.1–2.5 s flat); trigger
  kept (aligned p_fire 0.90 at s9); off-axis p_fire 0.87 → 0.68 over s6 → s9, gap 0.22 at s9 only
  (n aligned 38); hit/shell 0.10 vs 584 s5 0.30 (−12 se).
- 2026-12-20 02:18: stopped by the developer at index 260 k, last save save_9.
- 2026-12-20, economy gates (`probes/save_9_economy_gates.md`): at ρ = 2 no shot repays its shell,
  aligned included (ρ·h 0.55 at s9, 0.93 at 584 s5); window aligned-repays / off-axis-not 3.6 < ρ < ~300
  (584 s5: 2.2 < ρ < ~90). Critic price of one shell at the same step 0.0001 (n 4771) vs off-axis shot
  pay ≈ 0.003: no price at the trigger.
- 2026-12-20, forced restraint until 5 s under game rules (`matches/save_9_hold5.md`, 16 matches per side):
  held − free return per tank −0.12 ± 0.13 se (side 290), +0.03 ± 0.08 (500); held tanks land 0.44 / 0.13 hits
  and 0.04 / 0.01 kills after 5 s, about one death per match: dry tanks are not prey at this competence.
