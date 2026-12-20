# train_586_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-20 09:42:24 |
| commit at launch | `2b43e645` — revert(agent): keep a dry tank alive in training, back to run 584's all-dry episode end |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_586_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-20, save_4 (108 k) side 290 against 584 save_4 ([probes/save_4.md](probes/save_4.md)): rule « emptied < 0.71 and hit/shell ≥ 0.30 » refuted — emptied 0.82 vs 0.71 (confounded by episode length 22.7 vs 8.8 s), hit/shell 0.265 vs 0.298 (−2.4 se), aligned p_fire 0.80 vs 0.90, opening dump unchanged (10.7 vs 11.1 shells by 3 s), canon σ 0.28 vs 0.035.
- 2026-12-20, save_5 (135 k) sides 290 / 425 against 584 save_5 ([probes/save_5.md](probes/save_5.md)): hit/shell equal (0.296 / 0.233 vs 0.295 / 0.231), off-axis p_fire lower (0.50 / 0.43 vs 0.69 / 0.56), shells by 3 s equal at 290 and −2.3 se at 425, emptied by 10 s 0.45 / 0.72 vs 0.74 / 0.90 with episodes 3× longer, canon σ ~7× 584's.
- 2026-12-20, save_6 (162 k): probe sides 290 / 425 ([probes/save_6.md](probes/save_6.md)) repeats s5 (hit/shell 0.319 / 0.225 vs 584 0.288 / 0.247, off-axis p_fire 0.48 / 0.45 vs 0.67 / 0.53, canon σ 0.37 vs 0.05–0.08); game match against 584 s6 at sides 1000 / 500 ([matches/save_6.md](matches/save_6.md)): no gap beyond both sds, leaning to 586 (hits / tank 3.46 vs 2.27 at 500, armed on target 0.27 vs 0.15 at 1000), turret command 2–3× faster, every 586 match at 500 ends all dry.
- 2026-12-20, save_8 (216 k) sides 290 / 425 against 584 save_6 (584's last save) ([probes/save_8.md](probes/save_8.md)): plan rule at 290 met by its letter (off-axis p_fire 0.44 ≤ 0.48, aligned 0.83, first empty 8.9 s ≥ 8 s, emptied 0.56), but the opening salvo is unchanged (10.3 shells by 3 s vs 10.9, −1.2 se) and the later empty reserve is refill: hit/shell 0.330 ≈ 1/3, the policy repays itself at ρ 3 (32.8 shells per tank-episode); at 425 first empty 3.8 s (fails cell); off-axis trigger falls save over save (0.50 / 0.48 / 0.44 at s5 / s6 / s8).
- 2026-12-20, save_8 game match against 584 save_6 and 586 save_6, sides 1000 / 500 ([matches/save_8.md](matches/save_8.md)): worse beyond both sds — living tanks dry at 10 s 0.93 / 0.89 vs 584 s6 0.64 / 0.77 and 586 s6 0.66 / 0.66, every match all dry within 26–50 s, kills / tank at 500 0.07 vs 0.14; nothing better beyond the sds; the probe's later empty reserve at 3 per hit does not carry to the game's 2 per hit.
- 2026-12-20, save_8 true price of one shell from the existing probe exports ([probes/save_8_shell_price.md](probes/save_8_shell_price.md)): the trigger ignores the reserve (aligned p_fire 0.65–0.72 at every reserve level); one extra shell is worth 0.37 / 0.19 at the dry moment (sides 290 / 425; first shot alone 0.11 / 0.09) and 0.16 / 0.13 at the episode start, against a critic price of 0.02 at 1 shell left and 0.02 / 0.09 at the start — 5–18× under at the dry moment; the dry moment comes 9–12 s after the start, beyond the GAE reach (γλ 0.948, ~1.9 s), so only the critic can carry a shot's cost to the trigger. `ev=2b43e645 on=reward,episode,network,loss,hyperparams,probe`
- 2026-12-20, save_8 critic price of one shell through its memory, sides 290 / 425 ([probes/save_8_critic_memory.md](probes/save_8_critic_memory.md), throwaway probe `diag/shell-price`): 0.076 / 0.085 at 1 shell left (input path alone 0.02) against a true price of 0.40 / 0.26 (chain-free first shot 0.12 / 0.10); 0.02 / 0.05 at armed decisions, flat in the angle; so the trigger sees an off-axis shot at about −0.02 instead of −0.15. `ev=2b43e645 on=reward,episode,network,loss,hyperparams,probe`
