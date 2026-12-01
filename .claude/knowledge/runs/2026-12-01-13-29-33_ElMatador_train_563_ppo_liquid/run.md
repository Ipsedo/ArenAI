# train_563_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-01 13:29:33 |
| commit at launch | `594f8145` — docs(knowledge): record run 562 E4 nearest-target potential check |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_563_ppo_liquid` on ElMatador |

## Established facts

- Curriculum D identical to 562 up to 650 (400 at 114 k, 500 at 181 k, 600 at 233 k, 650 at
  267 k): both advanced at the maximum rate. Train window 230–281 k vs 562: hit 0.106 vs 0.163,
  fire 2.08 vs 0.87, kills / episode 26.7 vs 25.0.
- Game s10 vs 562 s10 (`matches/save_10.md`): gun within 5° of a target ×2.6 / ×4.6, but reserve
  emptied within ≈ 10 s (dry at 10 s 0.91–0.94 vs 0.30–0.31), all_dry 8/8, hit / shell 0.08 / 0.20
  vs 0.18 / 0.26: worse than 562; one seed, pieces 8 + 9 confounded.
