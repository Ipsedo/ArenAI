# Decisions register

Audience: Claude. Normative. Loaded by `rl-hypothesis` (step 2) and before any proposal of a
remedy, lever or design. Each entry is a decision of the project owner. **Refused** ⟹ never
re-proposed unless new evidence is stated first and the owner re-opens it. **Lifted** ⟹ the earlier
refusal no longer binds, within the stated scope. Add an entry the moment a lever is refused or
lifted. Public file: no names, no quotes from conversations — state the reason and scope only.

| date | lever / design | status | words / scope |
|---|---|---|---|
| 2025-10 | training loop native in C++ on LibTorch, no Python in the loop | validated | |
| 2026-02-22 | hybrid action space: continuous (drive, aim) + discrete (fire) | validated | Bernoulli heads [fire, zoom] since 09-18 |
| 2026-03-03 | Gumbel-softmax for the discrete actions | removed | replaced by the exact expectation over discrete actions |
| 2026-07 | dense shaping added to the main reward ("shoot in aim", quality score, softmax over enemies) | removed | back and forth from 2025-10 to 2026-07 |
| 2026-07 | stack: Android/ExecuTorch dropped, OpenGL → Vulkan offscreen vision, Bullet → Jolt, RmlUi GUI | validated | desktop only |
| 2026-08-06 | shell reserve (scarcity) in place of a miss cost | validated | recharge on hit only since 10-23 |
| 2026-08-06 | ad-hoc caches (local maps) | refused | caching goes through `utils::Cache` |
| 2026-08-17 | training-only signal in `arenai_model` (e.g. starvation timer in the proprioception) | refused | module boundary beats the RL gain |
| 2026-08-23 | HUD hit marker and crosshair in the Battlefield style | validated | no kill score text; no hit sound (no audio channel) |
| 2026-08-25 | release targets: linux x86_64, linux arm64, windows x86_64 | validated | Windows ARM refused; macOS arm64 added 11-21 as experimental, non-blocking, release only |
| 2026-08-25 | portable RPATH (`ARENAI_PORTABLE_RPATH`) on by default | refused | off by default: no duplicated libraries in development |
| 2026-08-26 | PPO family as the current agent | validated | SAC removed 09-18, rewritten 11-10 as a factorised hybrid agent |
| 2026-08-27 | controls submenu: one fire slot, whole gamepad remappable, a conflict unbinds the previous action | validated | capture cancelled by Escape or a 15 s timeout; B as cancel refused (bindable); Start reserved for pause |
| 2026-08-27 | incoming-damage arc on the HUD, oriented from the impact position | validated | not from the firing position; vignette variants set aside |
| 2026-08-29 | heightmap / cubemap selectors in the graphics menu | refused | |
| 2026-09-01 | target-entropy annealing (cosine, warmup schedules) | refused | destructive in every run 08-22 → 09-01; constant target / PID Lagrangian only |
| 2026-09-06 | `ppo_liquid` agent (recurrent liquid cell, TBPTT) | validated | |
| 2026-09-06 | curriculum on the spawn zone | validated | driven by hit ratio, then by kills per tank since 11-18 |
| 2026-09-23 | Beta distribution for continuous actions | removed | tried 08-29 and 09-17, needs a very high concentration; tanh Gaussian since 11-08 |
| 2026-09-24 | absolute turret/canon position command; stiffer turret motor | refused | tried 09-23 and 11-11 (run 421), reverted twice: aim is a delta (velocity) command |
| 2026-10-20 | fire action masked when the tank cannot fire | validated | |
| 2026-10-21 | reward normalisation (running mean / std) | removed | return normalisation (`ReturnScaler`) validated instead |
| 2026-10-21 | agent at 10 Hz (`action_repeat` 3) | validated | |
| 2026-10-25 | long fire cooldown (1.5 s) to ration shells | refused | gameplay: the agent must learn restraint itself |
| 2026-10-28 | full-batch PPO update | refuted | runs 368/369: critic does not learn (ev ≤ 0); minibatches required (run 364, ev 0.69) |
| 2026-10-29 | IMPALA CNN agents | removed | 2.2× slower, no hit gain (run 364); replaced by PPG |
| 2026-11-03 | alignment / target angle / reticle bit in the proprioception (any information already visible on screen) | refused | no duplicated information: alignment is already in the vision |
| 2026-11-03 | auxiliary head / privileged label on the CNN | refused, then **lifted 2026-11-23** | lifted for the enemy-presence head only; any other auxiliary target is a new G3 question |
| 2026-11-06 | hit reward from the shell's closest miss distance (07-21) | removed | replaced by damage as a fraction of health ±1, kill/death ±1 |
| 2026-11-06 | starvation (frame budget, timer), win / last-survivor reward | removed | |
| 2026-11-06 | slow shell regeneration | refused | pure scarcity kept |
| 2026-11-07 | fire cost / miss cost in the reward | removed | at least 10 attempts since 2025-12; see the 11-09 refusal |
| 2026-11-08 | entropy coefficient: fixed, learned (08-10), PID Lagrangian (08-20), fixed again (10-11) | replaced | automatic α, one per action |
| 2026-11-08 | state-independent σ (free log σ parameter per axis; tried 10-18 and 10-31) | removed | σ is a state-dependent head, soft-clamped since 11-11 |
| 2026-11-09 | fire-rate constraint: fixed or adaptive fire cost, Lagrangian/PID on shell consumption | refused | restraint comes from the event reward and scarcity |
| 2026-11-10 | CNN perception as the cause of poor aim (perception probe, bigger CNN) | ruled out | perception works; look on the credit side |
| 2026-11-11 | SAC: n-step returns (10), state encoder shared critic → actor (detached) | validated | SAC only |
| 2026-11-11 | changing the reward to fix SAC; non-potential aim reward | refused | the reward is shared by all agents; SAC fixes stay in SAC |
| 2026-11-12 | gun laying (canon stabilised against hull motion) | validated | |
| 2026-11-14 | 512×256 vision + one more CNN block | removed | the cause was the discrete target entropy |
| 2026-11-16 | training under assisted / oracle aim (assisted, weaned, mixed) | refused | oracles stay measurement tools in the probe |
| 2026-11-17 | menu charter "Duel néon" | validated | replaces the 07-18 charter; tokens in the header of `resources/menu/menu.rcss` |
| 2026-11-17 | graphics menu: shadows and MSAA as stepped sliders, VSync, effects, render scale, fullscreen resolution, brightness | validated | |
| 2026-11-18 | asymmetric critic: privileged inputs (enemy geometry, yaw/pitch/distance) to the critic; any brute-force feature | refused | find why the network does not extract it from the image |
| 2026-11-21 | coloured AR(1) exploration noise + canon σ cap 0.25 (`81b4d6c0`) | removed | removed in `0137ae77` |
| 2026-11-21 | terminal state at the arena limits; received-hit direction in the proprioception | validated | |
| 2026-11-21 | per-OS branches (`#ifdef` linux / windows / macos) | refused | capability detection instead; exceptions: `__APPLE__` in the desktop `main.cpp`, `if (APPLE)` for the RPATH |
| 2026-11-22 | aim potential Φ (potential-based shaping) | removed | tried at least 8 times since 2025-10-28 |
| 2026-11-22 | empty reserve as death (10-25), penalised terminal state (10-30), no respawn (11-13, reverted) | removed | current rule: refill + constant penalty 0.25 under curriculum |
| 2026-11-22 | value bootstrap on the last state at the episode time limit | validated | an empty reserve cuts the value target like a death (11-08) |
| 2026-11-22 | separate aim credit (aim advantage, split log-probs, per-group KL stop; in 11-12, out 11-16, back 11-21) | removed | single policy optimisation group; see the 11-24 refusal |
| 2026-11-22 | hard σ floor / faster entropy regulator to compensate | refused | M6: no ad-hoc rule |
| 2026-11-24 | separate aim credit on a potential Φ | refused | Φ fixes the target in place of the event reward |
| 2026-11-24 | aim gradient through Q(s,a) or latent dynamics (SVG) | refused | same information as PPO |
| 2026-11-25 | `arenai_agent_match`: judging a checkpoint under the desktop game's rules | validated | only instrument supporting a game verdict |
| 2026-11-25 | enemy-presence auxiliary head on the actor and critic CNNs (`db9a825a`, run 552) | removed | after game matches against its twin 550: no gain on game outcomes, canon held low (−14 to −21° armed) on early/mid saves, ~340 k index late; one training seed. Re-opening needs new evidence |
| 2026-11-25 | spatial softmax (`7b612934`) + spatial aim action cell + offset (`95f1812c`, run 553) | removed | more armed time on target but no more hits than 552, reserve dumped at s8 and s36; only ever measured together with the presence head. Design doc `docs/spatial_aim.md` lives in git history at `95f1812c` |
| 2026-11-25 | second vision: full-turn low-resolution panorama (4 views of 90°, 512×32, turret frame, own tank not drawn) encoded by a circular 3-block CNN, in actor and critic of ppo, ppo_liquid, ppg and sac | validated | vision stays the main observation, panorama as a lidar; pieces validated one by one (`docs/neural_architecture.md`). Enemy bearing/distance as scalar inputs was the alternative set aside |
| 2026-11-26 | panorama encoder aggregation: mean over the 4 rows instead of the maximum | validated | supervised bench on labelled panoramas: every aggregation keeping the 64 bearing columns converges to the same detection (AUC 0.95 under 100 m), but after 3 epochs the 4-channel maximum is at 0.69 against 0.84 for the mean, same output size; supervised evidence only, run 554 (maximum) showed an actor panorama encoder at the level of an untrained one |
| 2026-11-27 | panorama encoder shared by the actor and the critic, trained only by a mask loss (visible enemy per bearing column, labels from the simulator at training time), trunks reading the 64 detached probabilities; all four agents | validated | re-opens the auxiliary-label lever on the panorama encoder only, on new bench evidence: with a policy-gradient signal alone the encoder stays at the level of an untrained one (runs 554/555, save 17), while a mask-trained encoder lets a weak signal train the turret head (bandit bench, side of the nearest off-field enemy 0.70 against 0.50–0.56). The 3-value bearing summary of the probabilities was set aside. Bench evidence only, no game verdict yet |
| 2026-11-27 | vision rendering: indexed meshes, sky texture and scene pipelines uploaded once and shared by every renderer of a backend; a drawable carries only its colour | validated | explicit handles from `AbstractDrawableFactory` (`make_mesh`, `make_cube_texture`), not a content-keyed cache; `ScenePipelines` per scene format. Rendered pixels unchanged |
| 2026-11-27 | wreck rendering: the parts of a dead tank keep their colour, crossed by dark diagonal screen-space hatching (bands at 0.2 of the light, period render height / 32), in the agent's vision and its panorama only | validated | the player view draws wrecks unhatched (hatching judged unsightly in game);  removes a missing input, not a reward patch: run 556 s24 fires at a wreck on the gun axis on 0.37 / 0.47 / 0.17 of decisions at < 60 / 60-100 / 100-200 m (living enemy 0.74 / 0.62 / 0.21; nothing within 20°: 0.012), and « wreck vs living tank » decodes at 0.58-0.69 from the pixels (chance 0.50). Uniform dark colour, 2 px pitch and a pattern painted on the part were set aside. Removing wrecks, changing the respawn and any reward on wreck hits are out of scope |
| 2026-11-27 | main-view aim mask: each vision CNN cut to 4 blocks (no flattened output, no blocks 5-7), a 1×1 head gives logits on its 8×16 grid supervised by the projected footprints of the enemies in sight (BCE ×1 added to the loss of its owner: actor, critic, ppg auxiliary, sac critic), the trunk reads only the 3-value spatial softmax of the logits (centroid x, y, tanh(max/4)), not detached; all four agents | validated | re-opens the auxiliary-label lever on the main view, on new bench evidence: run 557 s14 decodes a visible target at 100-200 / 200-400 m from its PG-only CNN at chance (0.52 / 0.43) while a supervised 4-block mask read by a spatial softmax learns the target side at advantage SNR 0.02 to 0.85-0.87 / 0.79-0.80 (PG CNN 0.57 / 0.51). Differs from the removed presence head (552) and spatial softmax on the PG CNN (553): the CNN has no flat output and the softmax reads a supervised map. Labels use the view-projection the frame was rendered with. Bench evidence only, no game verdict yet |
| 2026-11-28 | supervised target range in the aim mask (per-cell distance head read by the spatial softmax) | refused | environment leak (developer: « c'est un leak de l'env on ne fait pas »); the apparent target size in the vision already carries range |
| 2026-11-29 | `ppo_liquid` actor split in two liquid cells of 128 neurons reading the same encodings: a drive cell feeding the `dir_x`, `dir_y` μ/σ heads only, an aim cell feeding the canon μ/σ, fire and zoom heads; the drive gradient still reaches the shared encoders; one advantage, one joint ratio, one KL stop, one optimizer kept | removed | tried in run 559 (twin of 558): the trigger still collapses as in 558 (aligned fire probability 0.20-0.25 vs 0.19 at 567 k), so drive/aim interference inside the actor cell is not the cause of the trigger collapse; reverted to the single cell. Side fact: the throttle σ recovered at 567 k (0.10 vs 0.026) |
| 2026-11-30 | hit-probability potential in the reward: $r' = r + \gamma P(s')(1-e) - P(s)$, $P = 0.3\,[1-\prod_i(1-p_i^{yaw}p_i^{elev})]$ over living enemies whose theoretical shell path is clear of terrain, normal dispersion σ = 10° at the muzzle, tank half-sizes 4 m × 2.4 m, $e$ = done ∨ truncated (the GAE cut; the time limit keeps $\gamma P(s_T)$, consistent with the bootstrap); single advantage, one ratio, one KL stop; all four agents | validated | re-opens the in-reward aim potential removed 2026-11-22, on new evidence: the earlier trials (472, 473, 507) predate the image-lag fix and the gun laying, and the one-step credit of closing the angle beyond 100 m is null (corr 0.00-0.03) with or without the aim mask (557 s21, 558 s14), while 46-72 % of armed decisions sit on a flat 5 s return. Counter-evidence kept: 546 s20 (Φ₂ credit) was not above 550 / 552 in game. Separate aim credit stays refused (2026-11-24). Product of axes chosen over the sum knowing elevation carries alone 0.11-0.15 vs 0.06 in the product (2026-11-21). No game verdict yet |
| 2026-11-30 | main-view aim mask supervision (BCE on projected enemy footprints, labels, `aim_mask_loss_*` metrics, probe `--aim_mask` export) | removed | the 4-block CNN, its 1×1 logits and the spatial softmax stay, trained by the policy, value or $Q$ gradient alone; tests whether the shaped reward makes the main view converge without the supervision. No game verdict yet |
| 2026-11-30 | main-view 4-block CNN + 1×1 logits + 3-value spatial softmax without supervision (`8be10f68`, run 560); the 7-block flattened `ConvolutionNetwork` of run 557 (`25164f86`) is back as the vision encoder of the four agents, potential kept | removed | run 560 with the potential: curriculum stuck at D 650 ≥ 104 k (557/558 left at 281 k); game s14 sides 1000 / 500: hit/shell 0.09 / 0.17 vs 557 0.18 / 0.30, kills/tank 0.06 / 0.17 vs 0.18 / 0.39, all_dry 6/8 and 8/8; second removal of a spatial softmax on a PG-only CNN (553). Confounded with the potential; the next run isolates the potential against 557: kept only if hit/shell and kills/tank exceed 557 beyond both sds on sides 1000 and 500 at s14 and s21 (game match, 8 matches, seeds 0-7) without more living tanks dry at 10 s / 30 s, else removed; stop at s21 |
