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
- 2026-12-17, at 40 k (6 k windows, bin 0, bin 1 not open): 36–42 k hit 0.244 ± 0.004, kill/ep
  8.08 ± 0.33 vs 570 0.240 / 6.99 ± 0.44 and 579 0.170 / 3.38 ± 0.44: ahead of 579 beyond sd,
  level with 570 on hit, kill/ep +1.1 over 570 (≈ 2.5 sd). Hc −0.127 (570 +0.013, 579 −0.034),
  low since 24 k (−0.16 at 30–36 k); ev 0.86, kl 0.014, skip 0. 22.6 k steps/h.
- 2026-12-17, at 140 k: bin 1 opened at 95.3 k (579: 109.7 k, 570: 163.6 k). Hit around the
  opening, windows relative to it [−18,0] / [0,12] / [12,30] / [30,45] k: 0.298 / 0.283 / 0.287 /
  0.297 (579: 0.257 / 0.222 / 0.187 / 0.222; 570: 0.349 / 0.334 / 0.315 / 0.332). Kill/ep
  11.9 / 10.6 / 11.0 / 11.9. No collapse at the opening unlike 579; level below 570 at equal
  frontier state (bin 1). Miss 20.5 → 24.8 m while mean spawn side goes 288 → 365 and p_bin_1
  reaches 0.82. Hc ≈ −0.2, steady since 60 k (570: −0.35). kl 0.019, skip 0.005. Bin 2 not open.
