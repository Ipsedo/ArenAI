# The real-trajectory potential in the reward or in the advantage, on PPO's advantage with 570's critic (2026-12-16)

Asked by the developer: « rejoue les deux placements avec le critique de 570, et creusons aussi le facteur du
potential reward ». Instrument `.claude/skills/rl-hypothesis/scripts/potential_placement_critic_replay.py` (25 s, no
launch), exports side 500 saves 9 / 19 / 36, advantage as `LiquidPpoTrainer::compute_gae` with the exported critic
value, rewards in return units ($\sigma_R$ 2.4 / 2.9 / 3.1 estimated on the export; the critic's slope on the scaled
return 0.18 / 0.15 / 0.19 ≈ its corr² 0.21 / 0.18 / 0.22, as a calibrated critic gives). Cells and rule of
`flank_turn_hit_pay_redistribution.md`. Potential: nearest enemy, real trajectory (`flank_turn_trajectory_potential.md`).

**With the critic, as without it, no weight credits the flank turn and keeps the aligned shot, in either placement.
The turn passes from c ≈ 7 (reward) and c ≈ 10 (advantage); the aligned shot at save_9, +2.2 se under the run's
advantage, falls under +2 from c ≈ 2 in both. At c 7 the potential is 0.79–0.89 of the advantage variance in the
reward and 0.28–0.38 in the advantage alone.** A critic that has learned the potential gives back the run's advantage
exactly (Ng 1999), so the reward placement can only act before the critic catches up.

| c | turn 0–60 s36, reward | turn 0–60 s36, advantage | aligned shot s9, reward | aligned shot s9, advantage | share s36, reward | share s36, advantage |
|---|---|---|---|---|---|---|
| 0 (run) | +0.0 | +0.0 | **+2.2** | **+2.2** | 0 | 0 |
| 1 | +0.4 | +0.1 | **+2.0** | **+2.1** | 0.06 | 0.01 |
| 2 | +0.8 | +0.3 | +1.8 | +1.9 | 0.21 | 0.03 |
| 3 | +1.1 | +0.6 | +1.6 | +1.8 | 0.38 | 0.07 |
| 5 | +1.7 | +1.3 | +1.2 | +1.4 | 0.64 | 0.16 |
| 7 | **+2.1** | +2.0 | +0.8 | +1.1 | 0.79 | 0.28 |
| 10 | **+2.5** | **+2.9** | +0.5 | +0.7 | 0.89 | 0.44 |
| 20 | **+3.0** | **+5.3** | +0.0 | −0.2 | 0.98 | 0.75 |
| 30 | **+3.1** | **+6.8** | −0.2 | −0.7 | 0.99 | 0.87 |

Turn = the better of the instant and held readings. In the advantage alone the potential credits the instant turn and
barely the held one (s36 0–60 held +0.7 at c 10, instant +2.9): a one-step term pays the decision, not a sustained
turn. The aligned shot at save_36 stays above +2 up to c 5 in both placements; save_19 is under +2 for the run too
(+1.1). The aligned shot falls toward 0, not below: dilution, as without the critic.
