# train_582_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-18 16:24:24 |
| commit at launch | `952d78a9` — feat(agent): default to 32 training tanks on the game's sides |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_582_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-18 17:40, at 26 k index (`../../comparisons/2026-12-18_581_vs_582.md`): no kill; hit 0.0059 → 0.0054 flat over
  0–27 k (581: 0.0020 → 0.0006; 580: 0.070 → 0.197); r_hit −22 %; miss 75–78 m flat (581: 117–123 m); 20.4 k index/h,
  654 k tank-steps/h. Gap over 581 (0.5 point) under the noise floor and consistent with target density alone.
