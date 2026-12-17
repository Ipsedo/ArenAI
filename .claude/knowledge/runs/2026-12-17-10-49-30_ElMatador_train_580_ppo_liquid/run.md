# train_580_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-17 10:49:30 |
| commit at launch | `66e9a1a0` — feat(agent): end the training episode when no shell in flight can reach a tank |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_580_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-17, at 18 k (`analysis.md`): ep 24.4 → 11.6 s at 12–18 k vs 579; hit 0.154 vs 0.089,
  kill/ep 2.69 vs 0.70, miss 21.8 vs 26.1 m (beyond window sd); within noise of 570 at 12–18 k
  (hit 0.165, kill/ep 3.49). Hc −0.066 vs −0.007, still falling. 22.2 k steps/h (579: 24.7 k).
