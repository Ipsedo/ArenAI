# train_586 save_8 — true price of one shell against the critic's, sides 290 and 425

| | |
|---|---|
| save | 586 save_8, index 216 k |
| data | the existing probe exports `probes/save_8_side290*` and `save_8_side425*` (4 episodes × 32 tanks each, stochastic, economy 10 / 3 per hit / 30), no new episode |
| script | `.claude/skills/rl-hypothesis/scripts/dry_shell_value.py <save> 3 <probe.csv>` |

## Method

Premise, read on the same exports: the trigger ignores the reserve — armed p_fire with the enemy
< 5° off the gun 0.65 / 0.67 / 0.67 / 0.65 / 0.72 at 1 / 2–3 / 4–6 / 7–10 / > 10 shells; a dry tank's
unmasked p_fire 0.61. So a tank given one extra shell plays as recorded until its first dry
decision T (0 shells, nothing in flight, alive), then fires the extra shell at the first decision
its recorded trigger fires:

$$F = R\sum_{t \ge T} P(\text{first fire at } t)\,\gamma^{t-T} p_{hit}(\text{angle}_t, \text{distance}_t), \qquad \lambda_{dry} = \frac{F}{1 - k\,q}, \qquad \lambda_0 = \mathbb{E}\big[\mathbb{1}_{dry}\,\gamma^{T}\,\lambda_{dry}\big]$$

R = 3 hit + kill per hit (0.49 / 0.48), k = 3 shells per hit, q = the γ-weighted hit chance of
that shot, p_hit = hit rate of the recorded shots by angle × distance bin. Held-out check of
p_hit (fit on 2 episodes, predict the other 2): 721 / 663 / 445 / 418 hits vs 771 / 635 / 417 / 434.
Critic price = (value − value_one_shell_less) × return-scaler sd (2.84): one-step input change.

## Result

| | side 290 | side 425 |
|---|---|---|
| tanks that go dry while alive | 0.55, median at decision 118 (11.8 s) | 0.80, median at 91 (9.1 s) |
| hit chance of the extra shell's shot q | 0.232 | 0.182 |
| first shot alone, at the dry moment (lower bound) | 0.114 ± 0.009 | 0.087 ± 0.006 |
| **true price of one shell at the dry moment**, chain included | **0.373** | **0.191** |
| critic price at 1 shell left | 0.021 | 0.024 |
| **true price of the 10th shell at the episode start** | **0.156** | **0.127** |
| critic price at the episode start | 0.024 | 0.091 |

- At the dry moment the critic prices the last shell 5–18× under its true value (≥ 3.6–5.4× under
  the first shot alone, the chain-free lower bound). At the start: 6.5× under at side 290, 1.4×
  at 425.
- The cost of a shot lands at the dry moment, 9–12 s later. The advantage reaches it only through
  the critic: GAE γλ = 0.998 × 0.95 = 0.948 per decision, weight 0.005 after 100 decisions,
  horizon 1/(1 − γλ) ≈ 19 decisions (1.9 s).
- Limits: the critic price is the input path only (the liquid state may carry the reserve: lead
  not measured); p_hit uses angle and distance only; the chain assumes the refunded shells shoot
  at q (k q = 0.70 / 0.55); λ₀ treats tanks that never go dry as gaining 0.

Instrument note: paired episodes at equal seed (throwaway branch `diag/shell-price`) diverge from
the first decision — spawn positions differ by 1.3 m, critic value sd 0.35 — so 9-vs-10 counterfactual
episodes measure λ with tank-level return sd 4.3 (~900 episodes for se 0.05).
