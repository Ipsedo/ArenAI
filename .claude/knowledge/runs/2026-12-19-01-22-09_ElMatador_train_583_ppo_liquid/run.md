# train_583_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-19 01:22:09 |
| commit at launch | `fa3d7ede` — feat(agent): add a distance potential toward 50 m to the training reward |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_583_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-19 07:05, at 111 k (`analysis.md`): $\Phi_{dist}$ flat −0.212 to −0.219 from 5 k (mean $|d-50| \approx 54$ m,
  no approach in the mean); kill 0 (582 first kill 63–72 k), hit 0.004–0.006; aim potential −0.429 vs 582 −0.464 at
  98–111 k, miss 67.7 vs 70.5 m; Hc −0.83, skip from 90 k.
- 2026-12-19 07:07, stopped by the developer at 113 k (last save_4, not probed): distance potential judged failed on
  $\Phi_{dist}$ flat and no kill.
