# train_563_ppo_liquid — CSV analysis at 423 k (running)

Run 563 = 562 + aim potential on the nearest living enemy in sight + `gae_lambda` 0.8 (confounded,
G5 imposed). Launch 2026-12-01 13:29, ElMatador, 59 k steps/h; identity and earlier facts: `run.md`.

## CSV reading (train rules)

| D | 563 hit | 562 hit | 563 fire | 562 fire | 563 kill | 562 kill |
|---|---|---|---|---|---|---|
| 750 | 0.131 | **0.178** | 1.64 | 0.69 | **26.1** | 23.9 |
| 800 | 0.143 | **0.180** | 1.70 | 0.69 | **26.2** | 22.6 |
| 850 | 0.143 | **0.223** | 1.45 | 0.71 | **26.1** | 23.7 |
| 900 | 0.168 | **0.233** | 1.21 | 0.72 | 25.2 | 25.2 |

Curriculum identical to 562 up to D 900 (403 k). Since 340 k: fire ↓ 1.75 → 1.2, hit ↑ 0.143 → 0.176,
miss ↓ 87 → 80 m; Hd ↓ 0.36 → 0.25 with `alpha_fire`, `alpha_zoom` at floor; π ↑ 0.008 → 0.016.

## Diagnosis

- Established: the trigger is getting more economical and more accurate in training since 275 k;
  still ≈ 1.7× 562's fire rate and −0.065 hit at D 900.
- Undecided: whether the game dump (s10: dry at 10 s 0.91–0.94) has shrunk — the CSV `fire` is blind
  to the episode-start dump. Needs a game match.

## Markers

- Game match of save_15 (≈ 405 k, D 900) vs 562 at equal D: dry at 10 s, all_dry, hit/shell, kills/tank.
- CSV: fire reaching 562's 0.7 and hit crossing 0.2 at D 900–950.
