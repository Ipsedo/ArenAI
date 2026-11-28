# train_558_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| user | samuel |
| launch | 2026-11-27 22:09:19 |
| commit at launch | `5f3a41fe` — feat(agent): supervise the main-view vision with an aim mask read by a spatial softmax |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_558_ppo_liquid` on ElMatador |

## Established facts

- Tests the aim-mask Feature (plan `2026-11-27_view-aim-mask.md`): 557 twin, vision CNN cut to 4 blocks + 1×1 mask head, trunk reads only $s=(\bar x,\bar y,\tanh(\max\ell/4))$. Single change vs 557 (config diff = the 4-block cut, part of the Feature).
- Curriculum D milestones identical to 556/557 (index-driven): equal index = equal D.
- s11 (~300 k, D 700-750) probe side 1000: stage 1 passes (AUC 0.98 at 100-200 m), aligned share 100-200 m 0.36 vs 557 s14 0.15. See `probes/save_11.md`, `analysis.md`.
