# train_566_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-03 11:09:39 |
| commit at launch | `5b481cf0` — feat(agent): learning-progress spawn curriculum |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_566_ppo_liquid` on ElMatador |

## Established facts

- 52 k: curriculum still in uniform bootstrap (`p_bin_*` = 1/6, ≈ 248 episodes), sides uniform 250–1414; hit 0.013 / kill 0.04 / miss 87 m vs 565 0.25 / 7.4 / 17.5 m at 40–55 k; no learning visible yet ([analysis](analysis.md)).
- Bootstrap exit at 53.9 k (`p_bin_0` 0.44 on first row). 54–99 k: teacher focuses bin 0 (250–444) or bin 1 (444–638) — p_bin_0 0.67–0.81 at 64–66 k and 81–91 k, p_bin_1 0.57–0.74 at 70–79 k; far bins 3–5 at ε floor (0.034–0.05) from 77 k. Train hit 0.013 → 0.07–0.10 (89–99 k), kill/ep 0 → 0.6–1.1, miss 87 → 41 m; Hc −0.02 → −0.12 (still falling), Hd 0.688–0.690 (trigger untrained). Lag vs 565: hit 0.10 first at 89 k vs 9.9 k (565 at side 250, 566 mostly 250–444) ⟹ ≈ 80 k behind on hit.
- 195 k (19:12): train hit plateau 0.084 / 0.090 / 0.113 / 0.094 on 20 k windows 120–200 k (sd 0.016–0.031), kill/ep 1.1–1.8, miss 35–41 m; p_bin_0 0.53–0.68 mean, far bins at ε floor. Reference 565 (side ≤ 400 only): hit 0.29 / 0.36 / 0.35 / 0.35 at D 250 / 300 / 350 / 400, kill/ep 11–16. CSV `hit` mixes bins (≈ 30 % of episodes outside bin 0) ⟹ bin-0 hit not readable from the CSV; even assuming far episodes at 0, bin 0 ≈ 0.13–0.16 < 565 D 250.
- Experience budget at 198 k (CSV `p_bin_*`): 54 k uniform bootstrap (hit 0.011–0.018), then mean p_bin_0 0.53 ⟹ 47 % of post-bootstrap episodes outside bin 0; bin 0 (250–444) got 85 k index-equivalent in all. Hit progress follows the bin-0 share: +0.040 at 80–100 k (p_bin_0 0.63), −0.004 at 100–120 k (0.36), +0.019 at 120–140 k (0.66).
- Teacher rule replayed offline (`.claude/skills/rl-hypothesis/scripts/curriculum_teacher_replay.py`, 40 seeds, binomial noise of 320 shells): with no progress anywhere p_bin_0 = 0.32 (noise alone, favours the bin with the highest hit level); a bin progressing at the 565 rate (4e-4 per own episode) gets 0.55, the five flat bins keep 0.45. Hypothesis « the teacher locks on noise » refuted (observed 0.53–0.68 > 0.32); the 45 % spent on flat bins is by construction (ε 0.2 + |slope| of noise).
- Probe s7 (189 k) vs 565 s7, sides 250 / 444: hit/shell 0.243 / 0.119 vs 0.333 / 0.186; 565, trained at 250 only, is ahead at 444 too; 566 at side 250 = 565 at ≈ 30–45 k index. Turret < 5° equal, trigger less selective (p_fire aligned 0.57 vs 0.77). CSV hit 0.08–0.11 is a mix of sides, not the near-bin level. See `probes/save_7.md`.
