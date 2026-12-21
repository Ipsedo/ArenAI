# train_584_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-19 11:05:12 |
| commit at launch | `4254bcf3` — docs(knowledge): record contact, not sight, as the barrier at range (580 s26, hit/shell 0.22–0.26 at 100–150 m) |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_584_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-19, [measured] (`probes/save_1_save_2.md`): the dump stands at s1 (27k, side 290): 0.91 of
  tank-episodes emptied, first empty 2.9 s, as 580 s1 (0.91, 2.9 s).
- 2026-12-19, [measured] (`probes/save_1_save_2.md`): the dump does not recede at s2 (54k, side
  290): emptied 0.85 vs 0.91 at s1 (1.5 se), first empty 3.0 vs 2.9 s, shots/s 1.97 vs 1.49.
- 2026-12-19, [measured] (`probes/save_3_save_4.md`): the trigger learns to fire when aligned, not
  to hold off axis: s1 → s4 (27k → 108k, side 290) armed p_fire aligned 0.71 → 0.90, off axis
  0.62 → 0.63.
- 2026-12-19, [measured] (`probes/save_3_save_4.md`): the dump is not restraint: shells by 3 s
  10.3 → 11.1 (s1 → s4); emptied 0.91 → 0.71 and first empty 2.8 → 4.5 s follow hit/shell 0.22 →
  0.30 (+2 shells per hit) and median life 12.8 → 8.8 s.
- 2026-12-19, [measured] (`probes/save_3_save_4.md`, split): the later empty from s1 to s4 is
  refill, not early deaths nor restraint: deaths censored, first empty p50 3.0 → 4.9 s; deaths and
  refill removed, 10th shell p50 2.4 → 2.2 s (−1.5 se), refill 7.5 → 11.1 shells per tank.
- 2026-12-19, [measured] (`probes/save_5.md`): the dump is settled at s5 (135k, side 290) by the
  rule set after s4: 10th shell fired p50 2.3 s (< 3 s, deaths censored), armed off-axis p_fire
  0.69 (> 0.5); aligned p_fire plateaus at 0.90 (s4 0.90).
- 2026-12-19, [measured] (`probes/save_5.md`, why section): at s5 shells ≥ 20° off axis hit 0.009
  (random 0.007) and are 19 % of shells at 290, 16 % at 425; at 425 the pace is unchanged (10th
  shell 2.45 s) with less refill (8.3), first empty 3.3 s. The curriculum opens bins on hit/shell
  slope, blind to the reserve.
- 2026-12-19, [measured] (`probes/save_5.md`, price section): under train rules at s5 the critic
  prices a kept shell at −0.002 (side 290) and 0.017 (side 425), and a dry tank loses at most 0.21
  and 0.03 hit per tank-episode: the training world does not charge for the dump.
- 2026-12-20, save_6 (162 k), measured as the reference of 586: probe sides 290 / 425 hit/shell 0.288 / 0.247, aligned p_fire 0.91 / 0.90, off-axis 0.67 / 0.53; game match sides 1000 / 500 in [586's matches/save_6.md](../2026-12-20-09-42-24_ElMatador_train_586_ppo_liquid/matches/save_6.md) (tanks without a hit 0.96 / 0.66, dry at 30 s 0.83 / 0.86).
- 2026-12-21, [measured] (`probes/save_0_save_5_prelaid.md`): in the game's world (16 tanks, side 1000) a gun pre-laid on the nearest enemy gives a start signal to a fresh network: tank-episodes with a hit within 1.5 s 0.211 ± 0.037 at 0°, 0.185 at 1°, 0.016 at 3°, 0.000 for the north-facing spawn (s0, 32 episodes); hits per tank-episode 0.23 against 0.008. A shell leaving a gun laid within 0.001° hits 0.39–0.49 at 150–250 m, misses not attributed. s5 (135 k) does not keep the lay: 30° off after 1 s, 9.5 shells by 3 s in every arm. `ev=c58ddb21 on=physics,action,episode,curriculum,network,distribution,probe`
- 2026-12-21, [measured] (`probes/save_0_laid.md`): the built lay (`reset_laid`, 16 guns at 0° on the nearest reachable enemy, 16 tanks, side 1000, 32 episodes) gives a fresh network 0.484 ± 0.031 hits per tank-episode (248 / 512), a hit within 1.5 s for 0.373 of tanks; known answer of the born-laid plan met (≥ 0.23, the servo pre-lay's 0° arm). `ev=869578f9 on=physics,action,episode,network,distribution,probe`
