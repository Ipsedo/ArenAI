# Run 571, save_48 — which policy gradient reaches the panorama encoder (side 500)

| field | value |
|---|---|
| save | save_48 (1297 k) |
| binary | `build/arenai_agent/arenai_agent_panorama_gradients`, HEAD `802fcfde` + the uncommitted probe; inference code = `b38d906d` except the `gamma` default, overridden by `config.json` (0.998) |
| setup | side 500, 32 tanks, sampled, 16 episodes, 62 rollouts of ≤ 300 steps, 276 788 live rows, CUDA, 2026-12-12 04:09–05:11; output `outputs/train_571_ppo_liquid/probes/save_48_side500_panorama_gradients.{json,log}` |
| question | the developer, after M22 / M23 (`matches/save_48_dump_root_cause.md`): what is the problem, once pixels, resolution and fold are ruled out |
| rule (written before) | control: oracle `pg_canon_x` z > 5 off-field at 0–200 m, shuffled within ± 2 se, else the reading is invalid. Run `pg_canon_x` at 60–200 m within ± 2 se of 0 or < 10 % of the oracle ⟹ the gradient reaching the encoder does not ask to turn toward the off-field enemy; > 2 se and ≥ 10 % ⟹ the signal exists, the cause is downstream (optimisation) |

## Instrument

Per rollout, advantages rebuilt as `LiquidPpoTrainer::compute_gae` (normalised event GAE + one-step aim shaping, critic and `ReturnScaler` of the save). Per term $L = \sum_{i} A_i \log \pi_h(a_i \mid s_i)$, gradient $g$ on the 14 `panorama_encoder.*` tensors (61 716 values), Adam-preconditioned step $\delta = g / \sqrt{v}$ ($v$ = `exp_avg_sq` of `actor_optim.pt`). Effect measured: $\Delta z_b = \nabla_\theta \big(\sum_{i \in b} \mu_{x,i}\, s_i\big) \cdot \delta$, with $\mu_x$ the canon-yaw mean and $s_i$ the sign toward the nearest enemy; buckets $b$ of the nearest: off-field $|\text{yaw}|$ 30–150° by distance, in-field 5–30° under 100 m. Advantages: **run**; **oracle** = canon-yaw noise $(u - \mu_x)/\sigma_x \cdot s \cdot \mathbb{1}_{\text{off-field}}$, unit row sd (a known « turn toward » signal); **shuffled** = run advantage permuted over live rows. Mean and se over the 62 rollouts.

## Result (Adam $\Delta z$ of `pg_canon_x`, mean ± se, 62 rollouts)

| bucket | rows | mean μ toward | run | oracle | shuffled | run / oracle |
|---|---|---|---|---|---|---|
| off 0–60 m | 21 277 | 0.045 | 9.6 ± 22.7 (0.4 se) | 691 ± 139 (5.0 se) | 6.6 ± 16.0 | 1.4 % |
| off 60–100 m | 53 633 | 0.019 | 0.8 ± 5.2 (0.15 se) | 305 ± 37 (8.1 se) | 6.0 ± 5.1 | 0.3 % (≤ 3.7 % at +2 se) |
| off 100–200 m | 61 449 | 0.007 | 1.7 ± 5.5 (0.3 se) | 250 ± 44 (5.7 se) | 4.6 ± 5.4 | 0.7 % (≤ 5.1 % at +2 se) |
| off > 200 m | 7 864 | 0.005 | 6.2 ± 14.1 | 388 ± 133 (2.9 se) | 14.7 ± 15.3 | — |
| in-field 0–100 m | 19 845 | 0.261 | −12.7 ± 33.7 | 505 ± 130 (3.9 se) | 10.2 ± 21.7 | — |

Gradient norm on the encoder (sum over rollouts): run 0.66, shuffled 0.65, oracle 4.90. Other heads (canon_y, drive, fire, zoom) with the run advantage: $|z| < 3$ on every bucket, none toward the target by construction of the target. Entropy term: $|\Delta z| \le 0.07$.

## Reading

- Control: oracle z 8.1 / 5.7 at 60–100 / 100–200 m (the bands of the rule), 4.96 at 0–60 m (a hair under 5), shuffled within 1.2 se everywhere ⟹ **valid at 60–200 m**, 0–60 m borderline.
- **Link measured**: the run's policy gradient on the panorama encoder does not push the turret toward the off-field nearest enemy — 0.3 % / 0.7 % of the oracle at 60–100 / 100–200 m, bounded under 4–5 % at + 2 se; indistinguishable from the shuffled advantage in direction (both ≈ 0) and in size (norm 0.66 vs 0.65). The gradient the encoder receives is noise with respect to « where is the enemy off-field ».
- Policy state consistent with it: mean canon-yaw toward the off-field nearest 0.007–0.045 (tanh units) vs 0.26 in-field.
- Not measured here: why the run advantage carries no turn-toward credit (candidates: turning toward an off-field enemy does not raise the return within the horizon; the aim shaping only pays alignment on targets already in view; the credit is diluted over the yaw noise of every other row). 570 s36 turret credit off-field was also at noise ([`save_36_far_cause.md`](../../2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/probes/save_36_far_cause.md)).
- One checkpoint, one seed, side 500, sampled policy.
