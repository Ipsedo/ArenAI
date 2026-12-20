# train_586 save_8 — the critic's price of one shell through its memory, sides 290 and 425

| | |
|---|---|
| save | 586 save_8, index 216 k |
| binary | throwaway branch `diag/shell-price` on `2b43e645` (probe + `--diag_less_stream`, never merged): `value_one_shell_less` comes from a second critic memory, started equal, fed the same decisions with the reserve input one shell lower (clamped at 0) at every decision |
| settings | 4 episodes per side, stochastic, CUDA, economy 10 / 3 per hit / 30, GPU shared with 586's training |
| exports | `outputs/train_586_ppo_liquid/probes/save_8_critic_memory_side{290,425}*` |
| reading | price = (value − value of the second memory) × return-scaler sd 2.84; true price by `.claude/skills/rl-hypothesis/scripts/dry_shell_value.py` on the same episodes |

| | side 290 | side 425 |
|---|---|---|
| true price at the dry moment, refund chain included | 0.402 | 0.261 |
| first shot alone at the dry moment (chain-free lower bound) | 0.116 ± 0.012 | 0.101 ± 0.007 |
| **critic price through its memory, 1 shell left** | **0.076 ± 0.009** | **0.085 ± 0.008** |
| true price at the episode start | 0.184 | 0.158 |
| critic price at the episode start (memories still equal) | 0.046 | 0.082 |
| critic price at armed decisions, enemy < 5° / 5–20° / ≥ 20° | 0.023 / 0.023 / 0.025 | 0.045 / 0.052 / 0.044 |
| armed p_fire, same bins | 0.70 / 0.52 / 0.43 | 0.68 / 0.48 / 0.43 |

- Through its memory the critic prices the last shell 4× its input-only price (0.08 vs 0.02),
  still 5.3× / 3.1× under the true price, and 0.65× / 0.85× the chain-free first shot.
- The price is flat in the angle to the enemy; above 10 shells it turns slightly negative
  (−0.025 / −0.011).
- Under the true start price an off-axis shot (hit chance ~0.009) would carry an advantage of
  about −0.15; under the critic's armed price, about −0.02: 8× weaker. The off-axis trigger
  falls slowly save over save (0.50 / 0.48 / 0.44 at s5 / s6 / s8).
