# train_576_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-16 15:31:56 |
| commit at launch | `cb678357` — docs(changelog): add released versions v1.3.1 to v1.3.4 |
| commits ≤ 90 min after | `bdb4944e`, `cd36005d`, `206c1ffe`, `33b240dd`, `6f0b760e`, `855b6016`, `43006b50`, `6c0aeef8`, `734801d8`, `91f0fa57`, `42d00581`, `0ba54b54`, `c9777b58`, `49051fa3`, `d85b307e`, `ce1f9935`, `968c4a5d`, `dc0c087d`, `66e29429`, `820e361f`, `ce4310d0`, `ca1d0f9a`, `4974da86`, `f9b5dd60`, `fc55ae09`, `da07b02c`, `340578b1`, `4b2db6d3`, `3826b9d2`, `18802b6d`, `f06e823a`, `5163f511`, `329d6484`, `6d1a50bc`, `b37ec911`, `a582814f`, `240e3d39`, `920b78fe`, `4741e3e8`, `962dcf96`, `b00e1b26`, `ac2990df`, `e5415d5b`, `4ba1e8a6`, `88fb377a`, `7943ac71`, `7d5fe1bd`, `9b57bde4`, `5e835e56`, `f1d593a5`, `d6815407`, `ce79a391`, `4ae97df6`, `e6f2db07`, `95f4a33e`, `e6564a71`, `60a5d924`, `af55587a`, `7ef4f446`, `dafa2904`, `4a3e2314`, `06093feb`, `311cb061`, `fd9f338e` |
| diff at launch | unknown (identity recorded after the run ended) |
| raw data | `outputs/train_576_ppo_liquid` on ElMatador |

## Established facts


Effective code: `fd9f338e` (launched uncommitted; `e6564a71` decor in the tanks' square, `06093feb` aim potential on
the real trajectory c = 7 in the reward), config = 570's less `aim_shaping_scale`. Two changes: confounded.

- 42 k (2026-12-16): hit 0.035 flat vs 570 0.08 → 0.23 at equal index, kill/ep ≈ 0 vs 6.7, `phi_share` 1.01,
  fire 0.44, bin 1 at 38 k (570: 164 k) with hit not rising, Hc 0.07 → −0.10.
- Removal test on an untrained policy (`probes/start_evaluator_validation.md`): valid on 570 vs 576 in both arenas;
  at the start the decor keeps the aligned shot's credit (+4.6 se), the potential removes it (+0.2 se coded).
