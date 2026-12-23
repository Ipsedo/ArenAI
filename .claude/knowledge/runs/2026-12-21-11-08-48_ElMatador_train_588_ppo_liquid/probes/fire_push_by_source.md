# train_588 — the push on the fire logit by aim angle and by part of the advantage

Run 588 (`d7bac787`), read 2026-12-23 08:20 on recorded exports, sampled policy, 32 tanks, 10 shells:
save_5 (135 k) `save_5_side{550,1000}_laid_drawn_64ep` (training's spawn) and `save_5_side550_built_32ep`
(game's spawn); save_3 (81 k) `save_3_side{550,1000}_built_32ep`; save_0 `save_0_side550_built_64ep_feat`,
`save_0_side1000_built_16ep_feat`; save_11 (297 k) `save_11_side550_built_16ep`.
`rl-hypothesis/scripts/fire_bias_gradient.py <save> <prefix> --alpha_fire <metrics.csv at the save>`
(1.56e-4 at save_5, 3.0e-4 at save_3, 1e-3 at save_0, 1e-4 at save_11), 10 s for the eight exports.

## Verdict

At save_5 under the training's spawn the one push on the fire logit beyond noise is on the axis (enemy under
5°), paid by the event rewards. 20° or more off, where the fire probability is 0.79–0.86, the push of the
decisions themselves is within noise, the aim help's and the entropy bonus's included. What lifts the fire
probability off the axis is therefore not read on its own decisions: the next link is where the on-axis push
lands in the network, the gradient probe's reading (`arenai_agent_trigger_gradients`), not run on 588 or 589.

## Method

The trainer's advantage rebuilt per tank life from the exported critic values and rewards (reward / return sd,
γ 0.998, λ 0.95, cut at death and at the all-dry truncation, normalised over the export's live rows; no life of
these exports ends at the time limit). Push of a decision = $A\,(\text{fire} - p_\text{fire})$, the surrogate's
derivative on that row's fire logit at ratio 1; the entropy bonus's is $\alpha\,(-z)\,p\,(1-p)$. $A$ is linear in
its increments: split into event rewards (3 hit + kill + received + death), aim help (reward − events) and critic
($\gamma V' - V$). Armed decisions (can fire, shells > 0), binned by the angle to the best target. ± = se
clustered by tank life. Placebo: $A$ shuffled inside the bin, whole-push se 1.9–6.5, the clustered se's level.
A constant added to the advantage of a bin moves no mean: $E[\text{fire} - p_\text{fire}] = 0$ given the state
(normalisation offset: structural, no push).

## save_5, training's spawn, sides 550 / 1000 — push per armed decision × 1000

| angle | n | p_fire | whole | events | aim help | critic | entropy | share of the summed push |
|---|---|---|---|---|---|---|---|---|
| < 5° | 28 471 / 21 641 | 0.912 / 0.870 | **+10.5 ± 2.4 / +11.6 ± 3.3** | +6.0 ± 2.8 / +10.8 ± 3.4 | −0.0 ± 0.4 / −0.5 ± 0.5 | +4.4 ± 2.0 / +1.3 ± 2.5 | −0.025 / −0.028 | +1.11 / +1.20 |
| 5–10° | 6 530 / 6 386 | 0.870 / 0.797 | −4.5 ± 4.7 / −6.9 ± 4.9 | −3.8 ± 4.4 / −1.6 ± 3.9 | −0.2 ± 0.7 / +0.3 ± 1.1 | −1.0 ± 2.8 / −5.4 ± 3.7 | −0.026 / −0.028 | −0.11 / −0.21 |
| 10–20° | 4 050 / 3 758 | 0.855 / 0.768 | −1.4 ± 4.7 / +2.6 ± 5.9 | −0.3 ± 4.1 / −0.3 ± 4.2 | +0.6 ± 0.9 / +3.0 ± 1.3 | −1.2 ± 3.0 / −0.2 ± 4.8 | −0.025 / −0.027 | −0.02 / +0.05 |
| ≥ 20° | 5 102 / 3 453 | 0.859 / 0.793 | +0.9 ± 3.3 / −2.0 ± 4.6 | −0.6 ± 3.7 / −0.0 ± 3.4 | −0.3 ± 1.1 / +0.4 ± 1.7 | +1.8 ± 2.5 / −2.4 ± 4.0 | −0.025 / −0.027 | +0.02 / −0.03 |
| all armed | 44 153 / 35 238 | 0.894 / 0.839 | +6.1 ± 1.8 / +6.0 ± 2.4 | +3.3 ± 1.9 / +6.3 ± 2.3 | −0.0 ± 0.3 / +0.1 ± 0.4 | +2.8 ± 1.4 / −0.4 ± 1.8 | −0.025 / −0.028 | 1 |

Both sides pooled (inverse variance): under 5° +10.9 ± 2.0, events +8.0 ± 2.1; 20° or more −0.1 ± 2.7. The bound
on an own push 20° or more off is loose: two se are half the on-axis push.

## The other saves (game's spawn)

| save, side, episodes | < 5° whole | < 5° events | ≥ 20° whole | all armed whole | p_fire < 5° / ≥ 20° |
|---|---|---|---|---|---|
| 0, 550, 64 | +5.4 ± 5.5 | +8.9 ± 2.0 | +2.6 ± 3.8 | −0.1 ± 2.3 | 0.500 / 0.500 |
| 0, 1000, 16 | −5.0 ± 11.7 | −2.6 ± 2.3 | −7.6 ± 7.6 | −3.4 ± 4.6 | 0.500 / 0.500 |
| 3, 550, 32 | +3.6 ± 6.1 | +7.5 ± 6.6 | −0.8 ± 6.1 | −0.8 ± 3.9 | 0.827 / 0.770 |
| 3, 1000, 32 | +2.5 ± 9.3 | +7.2 ± 6.0 | +10.1 ± 8.6 | −0.1 ± 5.1 | 0.785 / 0.764 |
| 5, 550, 32 | +5.8 ± 5.4 | +9.9 ± 5.8 | +7.4 ± 4.4 | +5.0 ± 3.4 | 0.877 / 0.791 |
| 11, 550, 16 | −4.1 ± 4.8 | −3.7 ± 4.2 | −0.5 ± 5.7 | −4.6 ± 3.2 | 0.975 / 0.952 |

At save_0, side 550, the event rewards already pay the on-axis shot (+8.9 ± 2.0) and the untrained critic's part
hides it in the whole (−6.0 ± 4.9); the aim help's part over all armed decisions is +2.7 ± 1.0 (20° or more
+4.1 ± 1.9), not found again at side 1000 (+0.5 ± 1.5) nor at save_5 (−0.0 ± 0.3 / +0.1 ± 0.4). Saves 3 and 11:
nothing beyond 2 se, at 16–32 episodes.

## Not measured

- Saves 1 and 2 (27 k, 54 k), where the fire probability climbs from 0.5: no export.
- Where each term's push lands across angles through the shared weights, and the push the other heads' terms
  put on the fire logit: the gradient probe, which plays the game's spawn and splits the angle at 5° only.
