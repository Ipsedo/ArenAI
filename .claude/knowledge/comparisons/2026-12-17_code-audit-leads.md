# Code audit of environment, vision and agent: leads, and what existing exports already settle (2026-12-17)

Audit asked by the developer at `990e1fa5` (run 578's code, `ppo_liquid`): bugs that would surely explain the game
symptoms, or a formulation flaw; action domains may be questioned per action, the state's domain stays. Four
read-only code readings (physics, vision, network, training), each lead verified in the code, each checked against
the archive. **No lead reaches every symptom with its chain measured. Four bugs never recorded before; three leads
are ruled out or reduced to negligible by existing exports.**

## Ruled out or negligible on existing exports

- **Deterministic game trigger (p > 0.5) as the cause of the game dump: refuted on trained saves.** On every
  trained save probed (550–578, save ≥ 9), the deterministic fire rate per armed decision equals the sampled one
  within a few points, off-axis lower: 570 s36 aligned 0.29 sampled / 0.26 deterministic, off-axis 0.046 / 0.017;
  575 s41 0.26 / 0.24 and 0.022 / 0.013. The threshold turns p into all-or-nothing only on early saves, where p
  ≈ 0.5–0.6 everywhere: 578 s2 0.59 / 0.99, 571 s2 0.61 / 0.99. Source: `metrics.trigger` of `probes/save_*.json`.
  `ev=2026-11 on=distribution,probe`
- **Shell-on-shell hit paying hit + kill: negligible.** 33 of 62 380 hit events in 27 probe reward exports of runs
  550–578 carry the 1.0 damage fraction of a shell. `ev=2026-11 on=physics,reward,probe`
- **Shell spawned under the terrain (gun low, 10 m spawn offset): minor.** Shells reaching their 20 s lifetime:
  median 0.6 % of shots over 202 probe exports of trained saves, 18 % on random policies (562 s0), 25 % with zoom
  forced off (570 s36). Source: `land_step − fire_step ≥ 195` in `probes/*_shots.csv`. `ev=2026-11 on=physics,probe`
- **The « ≈ 2° off the target » at range is mostly yaw, and the pitch part is the ballistic superelevation.** 570
  s36 `nolag_ep16_allframes`, shots where the nearest enemy is the best-aligned one and within 10°: median pitch
  offset −0.30 / −0.86 / −1.04° at 50–100 / 100–150 / 150–200 m against a needed −0.34 / −0.56 / −0.79° (target
  below the straight gun axis), median |yaw| 1.57 / 1.68 / 1.87°, flat with distance. The hit half-tolerance in yaw
  (atan(3.45 / d)) is 1.58° at 125 m: hit rate 0.61 / 0.32 / 0.19. Aimed shots beyond 150 m: 26 of 4 536. 575 s41
  deterministic: same pattern, |yaw| 1.32 / 1.27 / 0.97°. Whether the yaw part is lead on a moving target is not
  readable: target velocity is not exported. `ev=3f813b7e on=probe,physics`

## Bugs verified in the code, unmeasured

- **Liquid state not reset at an episode start inside a training chunk.** Collection resets the state at each
  episode start (`liquid_ppo_collector.cpp`), `evaluate_critic` too (`liquid_ppo_trainer.cpp:580`); the training
  forward of actor and critic (`liquid_actor.cpp:110`, `liquid_critic.cpp:78`) carries it through the 30-step chunk.
  Episodes last ≈ 235 decisions (CSV `ep` 23.5 s, 578), rollouts 300: the first decisions of almost every episode
  are re-evaluated with the previous episode's state, where the reserve is fired (p50 2.8 s). Never recorded; the
  owner's refusal of 2026-11-29 concerns a reset at inference.
- **The clearance ray of the aim potential is blocked by shells.** `BaseTanksEnvironment::clears_scenery`
  (`environment.cpp:199`) excludes living tanks' parts only; the tank's own shell just fired lies on the low arc of a
  precise shot, which then falls back to the unreachable high arc. Never recorded.
- **Light position in world coordinates read as view space** (`renderer.cpp:132`, `diffuse_fs.glsl:36`): shading
  follows each camera, panorama seams jump. Never recorded.
- **Contacts with penetration depth ≤ 0 dropped** (`jolt_engine.cpp:77`): every continuous-collision shell contact
  is registered one frame later through the residual penetration. Never recorded.

## Formulation leads, unmeasured or partly measured

| lead | fact in the code | measured |
|---|---|---|
| dry tail | the all-dry cut waits for every shell in flight (20 s life) | 578 s2: 83 % of living tank-decisions dry, armed 6.5 % |
| credit through flight time | landing pay reaches the shot as $(\gamma\lambda)^k$: 0.81 / 0.53 / 0.34 at 100 / 300 / 500 m | 578 s2: V step after the shot −0.0057 (hit, n 89) vs −0.0069 (miss, n 791); 570 s36 `nolag_ep16_allframes`: −0.0005 (hit, n 4 910) vs −0.0007 (miss, n 7 305), sd 0.084; by flight 2–4 / 4–8 / 8–16 decisions: hit − miss −0.001 / +0.004 / +0.014 (± 0.003 / 0.003 / 0.004) |
| zoom sampled, FOV unobserved | `fov()` steps 2.9° per render: 0.75 s transition | 570 s36: hit groups 0.41 zoom on / 0.16 off / 0.40 policy |
| random palette | every item a uniform random colour per observer per episode (`thread_pool.cpp:140`), never decided | 570 s36: shape vs tank AUC 0.989 from the image |
| chase camera | 20 m behind, 4 m above the canon, aimed at 100 m; image yaw error × d/(d+20) | pull-in on 1.7 % of decisions (563 proxy) |
| potential target | nearest enemy, seen or not; flat −1 when its arcs are blocked | never |
| panorama band | vertical field ±14° | never |
| proprioception | wheel spin phase, mixed frames, no FOV | 563 audit (read, not measured) |

Leads the archive had already answered: liquid cell as a low-pass filter (551 direct branch, no effect; network
frozen 2026-12-13); sampling noise as the cause of the swing (575 s15, refuted).
