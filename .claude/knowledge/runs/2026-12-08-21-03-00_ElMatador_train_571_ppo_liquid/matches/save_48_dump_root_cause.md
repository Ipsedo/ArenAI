# 571 save_48 — root cause of the opening salvo (existing exports only, 2026-12-11)

Question: why the within-episode event return does not pay a held reserve (what remains at
$\gamma = 1$ after `save_48_reserve_origin.md`). Nothing launched (G7): only the exports of
`outputs/train_571_ppo_liquid/probes/save_48_side{300,500,687,1000}_sto[_gate5_100]`, `_det`,
`_sph1`, `save_{10,24}_side300` (571 and 572) and the game matches of 568 / 570 / 571. Train
rules unless stated (32 tanks, sampled, 8 episodes = 256 tank-episodes per probe; ± = sd over the
8 episodes; se of a difference = $\sqrt{(s_a^2+s_b^2)/8}$). Probe binary of these exports:
throw-away build B at `b38d906d` (true-pose geometry, `probes/save_19_truegeom.md`). Scripts:
`/tmp/claude-1000/-home-samuel-CLionProjects-ArenAI/cb4a9858-1316-4f39-b5dd-1a3758e96785/scratchpad/dump_root_cause/`
(`m0`…`m12`, `common.py`, `classes.py`). **No remedy proposed (M6).**

Links 8 and 9 were read later the same evening: see M16–M18 and « Causal chain after M16–M18 »
at the end, which supersede « Unmeasured » below.

**Verdict: no single cause with every link measured.** Established: (1) the reading « the event
return pays the salvo at least as much as restraint where the policy trained » does not follow
from the 2026-12-10 gate — that gate also removed shots that hold the reserve; (2) the salvo is
three classes of shots with three different statuses; (3) at sides 300 / 500 the reward of an
episode sits in its first 10–30 s whether or not the reserve is held (less so at side 687);
(4) the tanks dry within 10 s fire aligned shots that keep missing and the trigger does not
react to the misses. Unmeasured: the worth of
one shell to one tank, and whether restraint limited to the wasted shots raises the return.

## Reward and economy read in the code (`b38d906d`)

- Reward of a tank per frame = hit + kill + received + death
  (`arenai_model/src/tank/jolt_enemy_tank.cpp:100-143`): hit = damage / initial health of the part
  touched (`:121`), kill +1 (`:122`), received −damage / health (`:134`), death −1 (`:104`);
  constants `arenai_model/include/arenai_model/constants.h:35-37`. The train environment scales
  the hit term ×3 (`arenai_agent/src/core/train_environment.cpp:23,134-135`). Shell damage 1
  (`parts/shell.cpp:37`), chassis health 10 (`parts/chassis.cpp:14`), turret / canon / wheel 5
  (`turret.cpp:28`, `canon.cpp:45`, `wheel.cpp:19`), tank dead when any part is
  (`jolt_tank.cpp:173-174`) ⟹ per hit +0.3 / +0.6 to the shooter, −0.1 / −0.2 to the target;
  a kill needs 5–10 hits on one part. No term on a shell fired, a miss, an empty reserve or time.
- Economy: −1 per shell (`jolt_enemy_tank.cpp:188`), +2 per hit (`:233`), cap 30 (`:157`), start
  10 (`shell_economy.h:11-14`) ⟹ the reserve holds iff hit / shell $h \ge 0.5$; the reward is
  positive for any $h > 0$. Fire only on the first frame of a decision
  (`train_environment.cpp:77`), cooldown 5 frames (`jolt_enemy_tank.cpp:43`) ⟹ ≤ 5 shells / s.
- Rewards of a tank stop at its death frame (`train_environment.cpp:92-93`). Episode ends when
  all dead, all dry with no shell in flight (living tanks truncated, `:127-130`, `:447-454`) or
  after 5400 frames = 180 s (`:472-474`).

## Instruments and their validation

| instrument | known answer | result |
|---|---|---|
| return per tank from `_rewards.csv` | recorded table of `save_48_reserve_origin.md` | side 500 +2.07 ± 0.25 / gated +1.99 ± 0.24, side 1000 +0.59 ± 0.19 / +0.94 ± 0.26: reproduced |
| reward quanta | code: only ±0.1 / 0.2 / 0.3 / 0.6 / 1 combinations | 8 most frequent values = 0.3, −0.1, 0.6, −0.2, 1.3, −1.1, 1.6, −1.2 in every export: no stray term |
| hit attributed to a shot (`_shots.csv`, `group_hits / group_size`, FIFO) | sum = log « hits »; < 2° and < 40 m must be ≈ 1, ≥ 20° ≈ 0 | sum 1950 = log (side 500); 0.91–1.00 at < 2° and < 40 m; 0.00–0.05 at ≥ 20°; shells sharing a landing step 3–9 % |
| `p_fire` as the sampling probability | fired share per `p_fire` bin = bin mean | 9 bins × 3 probes: gap ≤ 0.02 |
| advantage $\hat A$ = GAE(0.998, 0.95) of the exported critic (M7) | shots that hit minus shots that miss, same class, must be > 0 | +0.20 to +0.35 ± 0.02–0.07 value units in the 9 class × side cells (≥ 3 se) |
| effect of one fire decision on the return-to-go, inverse-propensity weighting on the sampled trigger (M2) | placebo = reward of the 5 s before; injected −0.1 | injected effect recovered; placebo off by up to 3 se in single-side cells; se 0.17 pooled (81 k decisions, 3873 wasted shots) against an effect scale of 0.1 ⟹ **not used**: it cannot price a shell (same failure as the instrument recorded 2026-12-10, measured here as a noise floor) |

Identity used below (measured): return per tank = 0.27 × hits per tank in the ten probes (the hit
is positive-sum +0.3 / −0.1, kill and death cancel) ⟹ « gated − policy » on the undiscounted
return **is** the gap in hits per tank. Hits per tank here = log hits / 256 (9.47 / 7.62 / 5.00 /
2.25 policy, 9.05 / 7.43 / 6.09 / 3.52 gated at sides 300 / 500 / 687 / 1000); the 2026-12-10
note quotes values 2–5 % higher (definition not recorded), ratios unchanged.

## M1 — hit / shell by gun angle × target distance (policy, sampled, side 500, 5381 shots)

Angle = gun axis to the best-aligned living enemy, distance = that enemy.

| hit / shell (share of shots) | < 40 m | 40–60 | 60–100 | 100–150 | > 150 m |
|---|---|---|---|---|---|
| < 2° | 0.91 (0.004) | 0.87 (0.038) | 0.68 (0.122) | **0.63 (0.096)** | 0.28 (0.131) |
| 2–5° | 0.80 (0.017) | 0.76 (0.039) | 0.52 (0.105) | 0.20 (0.064) | 0.14 (0.138) |
| 5–10° | 0.42 (0.007) | 0.49 (0.007) | 0.19 (0.009) | 0.01 (0.017) | 0.05 (0.052) |
| 10–20° | 0.00 (0.002) | 0.43 (0.001) | 0.14 (0.004) | 0.00 (0.009) | 0.01 (0.033) |
| ≥ 20° | — | 0.00 (0.003) | 0.05 (0.012) | 0.01 (0.012) | 0.01 (0.078) |

Side 687: same profile (< 2° at 100–150 m 0.54, < 2° beyond 150 m 0.27, 2–5° at 100–150 m 0.18).
Per-episode hit / shell inside / outside the 2026-12-10 gate: 0.674 ± 0.075 / 0.213 ± 0.038
(side 500), 0.623 ± 0.056 / 0.152 ± 0.034 (side 687).

Classes used everywhere below (defined on these buckets, same exports — in-sample):
**good** $h \ge 0.5$: < 5° and < 100 m, or < 2° and < 150 m; **mid** $0.1 \le h < 0.5$: < 2°
beyond 150 m, 2–5° beyond 100 m, 5–10° under 100 m; **waste** $h < 0.1$: the rest.

Prediction written before the reading (« the gate is crude »): true if the shots outside the
gate carry ≥ 30 % of the hits and buckets with $h \ge 0.3$ hold ≥ 1/3 of them; false if every
bucket outside is < 0.15. Read: 40 % of the hits; buckets ≥ 0.3 hold 16 % of the outside shots
(36 % at $h \ge 0.28$), one of them self-financing (< 2° at 100–150 m, 0.63) ⟹ « false » refuted,
« true » met on the hits.

## M3 — what the salvo is made of (first 10 s, shots per tank ± sd, hit / shell)

| 0–10 s | side 300 | side 500 | side 687 (game side-500 density) | side 1000 | side 500 deterministic |
|---|---|---|---|---|---|
| good | 8.17 ± 1.25, 0.66 | 6.02 ± 0.87, 0.69 | 3.76 ± 1.17, 0.60 | 1.05 ± 0.48, 0.62 | 5.75 ± 0.63, 0.63 |
| mid | 4.03 ± 0.62, 0.38 | 4.42 ± 0.68, 0.24 | 4.00 ± 0.42, 0.17 | 3.65 ± 0.81, 0.12 | 4.58 ± 0.79, 0.28 |
| waste | 1.56 ± 0.32, 0.09 | 2.22 ± 0.65, 0.03 | 2.68 ± 0.72, 0.02 | 3.39 ± 0.55, 0.00 | 1.12 ± 0.55, 0.04 |
| mid + waste | 5.6 | 6.6 | 6.7 | 7.0 | 5.7 |
| net shells per tank (2 × hits − shots) | **+0.3** | −2.1 | −4.4 | −5.9 | −1.6 |
| tank-episodes dry within 10 s | 0.19 | 0.28 | 0.38 | 0.35 | 0.25 |

- Each tank fires 6–7 reserve-negative shots in its first 10 s **at every density**; what changes
  is the number of good shots, whose refunds hide the drain at side 300 and no longer do at the
  game's density.
- Whole episode, side 500: good 8.84 shots (0.66) net +2.9 shells; mid 7.51 (0.22) net −4.2;
  waste 4.67 (0.03) net −4.4. Of the good shots, 2.02 per tank (0.63) are **beyond the gate's
  100 m** (1.31 / 1.54 / 1.62 at sides 300 / 687 / 1000, hit / shell 0.56 / 0.54 / 0.61).
- Sampling vs deterministic (side 500): mid 4.42 vs 4.58, early-dry 0.28 vs 0.25 — only the waste
  halves (2.22 vs 1.12). Of the waste shots fired, 31–34 % had `p_fire` < 0.1, 33 % ≥ 0.5; of the
  mid shots 62–64 % ≥ 0.5; of the good shots 88–92 %.

Tanks dry within 10 s against the others (shots of 0–10 s per tank, hit / shell):

| | side 500 dry < 10 s | side 500 others | side 687 dry < 10 s | side 687 others | side 500 det. dry < 10 s |
|---|---|---|---|---|---|
| good | 4.71, **0.38** | 6.53, 0.77 | 1.97, **0.25** | 4.87, 0.69 | 6.19, 0.40 |
| mid | 5.54, **0.09** | 3.98, 0.32 | 5.78, **0.09** | 2.90, 0.28 | 6.84, 0.07 |
| waste | 3.40, 0.02 | 1.76, 0.04 | 3.87, 0.02 | 1.94, 0.03 | 2.67, 0.02 |
| `p_fire` at their good / mid shots, median | 0.96 / 0.86 | 0.98 / 0.70 | 0.94 / 0.83 | 0.97 / 0.53 | — |
| good shots landing short (flight < 0.6 × target distance) | 0.34 | 0.12 | 0.31 | 0.10 | 0.25 |
| good shots missing by > 10 m | 0.45 | 0.12 | 0.57 | 0.21 | 0.40 |
| still dry at 10 s without their waste / without waste + mid (shell accounting, same hits) | 0.36 / 0.06 | | 0.25 / 0.00 | | 0.52 / 0.05 |

⟹ under train rules the early-dry tanks are not mainly off-axis shooters: 67–86 % of their
opening shots are geometrically aligned (good + mid; 86 / 75 / 67 % at sides 300 / 500 / 687, 83 %
deterministic), fired with a confident trigger, and miss (0.38 / 0.09 against 0.77 / 0.32). In
the game matches the aligned share is lower (571 s48 side 500: 57 %, M9).

## M10 — misses persist, the trigger does not react (first 30 s)

| current run of misses of the tank | side 500: next good shot hit / shell (n) | armed `p_fire`, good geometry | side 687: next good shot | armed `p_fire` | side 500 det.: next good shot | armed `p_fire` |
|---|---|---|---|---|---|---|
| last shell hit | 0.78 (1216) | 0.80 | 0.75 (684) | 0.78 | 0.78 (1054) | 0.75 |
| 1 miss | 0.63 (235) | 0.48 | 0.60 (142) | 0.45 | 0.62 (226) | 0.55 |
| 2 misses | 0.55 (161) | 0.54 | 0.48 (104) | 0.52 | 0.53 (141) | 0.62 |
| 3–4 misses | 0.49 (171) | 0.56 | 0.48 (162) | 0.54 | 0.40 (162) | 0.67 |
| ≥ 5 misses | **0.27** (204) | 0.56 | **0.21** (178) | 0.42 | **0.17** (264) | 0.74 |

Mid geometry: next shot 0.41–0.53 after a hit, 0.07–0.08 after ≥ 5 misses; armed `p_fire` 0.16 →
0.30 (side 500), 0.12 → 0.14 (687), 0.17 → 0.25 (det.) from 1 to ≥ 5 misses. Shots of 0–10 s fired
after ≥ 3 landed misses: 2.0–2.3 per tank at hit / shell 0.19–0.24 (other aimed shots 0.44–0.64);
for the early-dry tanks 3.0–5.2 of their 11.6–15.7 shots at 0.04–0.11; without them 0.09 / 0.23 /
0.29 of those tanks would still be dry at 10 s (sides 300 / 500 / 687, accounting). `p_fire` by
run is observational (open triggers select into long runs); « does not fall » is the fact.

## M4 / M11 — where the reward of an episode is

| | side 300 policy | side 300 gated | side 500 policy | side 500 gated | side 687 policy | side 687 gated |
|---|---|---|---|---|---|---|
| positive reward earned before 10 s | 0.72 ± 0.08 | 0.63 ± 0.05 | 0.67 ± 0.08 | 0.52 ± 0.10 | 0.57 ± 0.12 | 0.29 ± 0.12 |
| positive reward earned before 30 s | 0.93 ± 0.06 | 0.89 ± 0.05 | 0.92 ± 0.07 | 0.76 ± 0.07 | 0.85 ± 0.11 | 0.55 ± 0.10 |
| alive at 10 s / 30 s | 0.52 / 0.32 | 0.55 / 0.32 | 0.62 / 0.48 | 0.69 / 0.52 | 0.79 / 0.67 | 0.82 / 0.69 |
| tank life, median (s) | 11.0 | 11.4 | 25.6 | 33.7 | 87.9 | 155.6 |
| dry among living tanks at 10–30 s | 0.48 | — | 0.56 | 0.10 | 0.58 | 0.07 |
| armed tanks in good geometry, 0–10 / 10–30 / 30–60 / 60–180 s | 0.33 / 0.19 / 0.07 / 0.02 | 0.34 / 0.22 / 0.08 / 0.03 | 0.20 / 0.13 / 0.05 / 0.01 | 0.21 / 0.14 / 0.08 / 0.03 | 0.12 / 0.08 / 0.06 / 0.01 | 0.12 / 0.10 / 0.06 / 0.03 |
| positive reward per living tank-second, same windows | 0.41 / 0.13 / 0.02 / 0.007 | 0.36 / 0.15 / 0.03 / 0.009 | 0.29 / 0.09 / 0.02 / 0.001 | 0.22 / 0.07 / 0.04 / 0.006 | 0.15 / 0.05 / 0.02 / 0.002 | 0.09 / 0.05 / 0.04 / 0.009 |
| nearest enemy, median, 0–10 / 30–60 s (m) | 43 / 77 | 40 / 84 | 68 / 92 | 70 / 93 | 94 / 105 | 91 / 115 |

- With the reserve **held** (gated: 7–10 % of living tanks dry at 10–30 s) the reward flow per
  living tank still falls ×2.4–2.9 from 0–10 s to 10–30 s and ×5–13 to 30–60 s at sides 300 /
  500: the front-loading is in the opportunities (aligned-and-close share of armed tanks ÷ 2.5–4
  by 30–60 s, ÷ 7–10 after 60 s; tanks dead; nearest enemy +23–44 m), not in the empty reserves.
- Predictions written before: « survival at 30 s < 0.5 at sides 300–687 » met at 300 (0.32),
  borderline at 500 (0.48), not met at 687 (0.67); « good-geometry rate of armed tanks ÷ ≥ 2 from
  0–10 s to after 30 s » met in the six cells.
- After 120 s the gated runs still earn 2–7 % of their positive reward: the 180 s limit hides no
  late pay-off of a held reserve at these sides.

## M8 — what the 2026-12-10 gate removed and gained (hits per tank, whole episode)

| | side 300 | side 500 | side 687 | side 1000 | side 500, 1 shell / hit |
|---|---|---|---|---|---|
| policy → gated | 9.47 ± 1.09 → 9.05 ± 0.76 | 7.62 ± 0.76 → 7.43 ± 0.68 | 5.00 ± 1.35 → 6.09 ± 0.79 | 2.25 ± 0.71 → 3.52 ± 0.82 | 5.61 ± 0.92 → 7.27 ± 0.77 |
| gap (se) | −0.42 (−0.9) | −0.18 (−0.5) | +1.10 (+2.0) | +1.26 (+3.3) | +1.66 (+3.9) |
| removed: good beyond 100 m, shots / hits | 1.31 / 0.74 ± 0.24 | 2.02 / 1.28 ± 0.51 | 1.54 / 0.83 ± 0.35 | 1.62 / 0.99 ± 0.32 | 1.18 / 0.74 ± 0.29 |
| removed: mid, shots / hits | 5.60 / 1.82 ± 0.37 | 7.51 / 1.64 ± 0.48 | 6.42 / 1.13 ± 0.35 | 5.47 / 0.67 ± 0.32 | 4.23 / 0.95 ± 0.38 |
| removed: waste, shots / hits | 4.12 / 0.25 ± 0.23 | 4.67 / 0.12 ± 0.06 | 5.38 / 0.10 ± 0.05 | 5.52 / 0.03 ± 0.02 | 2.49 / 0.14 ± 0.09 |
| gained: in-gate hits | +2.39 ± 0.41 | +2.86 ± 0.36 | +3.15 ± 0.44 | +2.95 ± 0.36 | +3.49 ± 0.34 |
| net shells saved per tank | 5.4 | 8.1 | 9.2 | 9.2 | 6.1 |
| in-gate hits gained per net shell saved | 0.44 | 0.35 | 0.34 | 0.32 | 0.57 |
| at that rate, hits the shells of the waste shots would buy / hits they earned | 1.60 / 0.25 | 1.56 / 0.12 | 1.77 / 0.10 | 1.75 / 0.03 | 1.35 / 0.14 |
| same for the mid shots | 0.86 / 1.82 | 1.49 / 1.64 | 1.42 / 1.13 | 1.32 / 0.67 | 1.88 / 0.95 |

- Measured: the gate's null at sides 300 / 500 is « +2.4 / +2.9 in-gate hits gained, 2.8 / 3.0
  hits removed », and 26–42 % of the removed hits came from shots that hold the reserve
  ($h$ 0.56–0.63), 54–65 % from mid shots. A held shell bought 0.32–0.44 in-gate hit (≈ 0.13–0.18
  reward) when **every** tank holds.
- Inferred (two last rows; one collective rate applied to each class, linearity assumed, pool and
  opponent effects not separated): mid shots pay at side 300, break even at side 500, lose from
  side 687 up; waste shots lose 1.3–1.7 hits per tank at every side. Against it: sampled vs
  deterministic at side 500 — 1.7 fewer waste shells, 2.0 more net shells per tank, hits 7.62 vs
  7.61 (± 0.76 / 0.74, se 0.37; the rate predicts +0.7, 1.9 se away). ⟹ whether restraint
  limited to the waste raises the return where the policy trained is **unmeasured**.

## M6 / M12 — the trigger by class

- Armed `p_fire` by time since spawn (side 500): good 0.13 (0–0.5 s) → 0.75 (2–5 s) → 0.57 (10–30
  s) → 0.35 (> 60 s); mid 0.11 → 0.26 → 0.18 → 0.025; waste 0.11 → 0.10 → 0.047 → 0.021. At equal
  reserve (> 12 shells) mid 0.21 at 2–10 s against 0.037 after 30 s: the mid trigger is open in
  the opening only. Mid hit / shell at side 300: 0.38 in 0–10 s, 0.13–0.21 after.
- First 0.5 s: `p_fire` 0.11–0.13 in every class, good included (uninformed start) ⟹ ≤ 0.3 shell
  per tank. Waste trigger 0–2 s vs 5–10 s: ×1.3–1.5 (prediction « opening reflex » needed ≥ ×2):
  not a reflex of the first seconds.
- Wrecks: a wreck within 5° of the gun on 0.04–0.14 of armed waste decisions and 0.05–0.24 of the
  waste shots fired at `p_fire` > 0.5; `p_fire` > 0.5 on 0.028–0.036 of waste decisions with such
  a wreck against 0.014–0.018 without (0.018 vs 0.014 at side 1000) ⟹ contributor (×1.3–2), not
  the bulk.
- Across saves, side 300, shots per tank in 0–10 s (571 s10 → s24 → s48): waste 4.85 ± 0.34 →
  2.37 ± 0.29 → 1.56 ± 0.32; mid 5.43 → 5.83 → 4.03 at hit / shell 0.29 → 0.39 → 0.38; good 7.6
  → 7.8 → 8.2; net shells −3.8 → −0.6 → +0.3; dry within 10 s 0.46 → 0.23 → 0.19. Training removes
  waste shots, not mid shots. 572 ($\gamma$ 0.9995) at s24: waste 3.43 ± 0.28 (571 2.37), mid
  3.89 ± 0.76 (571 5.83), dry within 10 s 0.28 vs 0.23: no class moves with the horizon in a
  consistent direction.

## M7 — what the learning signal says of one shot

Return scale (raw reward per value unit, slope of the realised $\gamma = 0.998$ return on the
exported critic): 3.7 / 3.4 / 3.7 at sides 300 / 500 / 687; corr 0.40–0.44. Critic by reserve at
5–10 s, side 500, in raw reward against the realised return: dry −0.60 / −0.77, 1–3 shells −0.41 /
+0.16, 4–7 +0.24 / +0.69, 8–10 +0.75 / +2.00, > 10 +0.94 / +2.42 (cross-sectional, situation
confounded; the critic's spread is ≈ 0.5 of the realised one at the three sides).

$\hat A$(fire) − $\hat A$(hold) on armed decisions, inverse-propensity weighted, value units ± se
(tank-episode bootstrap), whole episode:

| class | side 300 | side 500 | side 687 |
|---|---|---|---|
| good | +0.055 ± 0.043 | +0.058 ± 0.042 | +0.071 ± 0.032 |
| mid | −0.034 ± 0.023 | +0.019 ± 0.026 | −0.012 ± 0.015 |
| waste | +0.040 ± 0.030 | −0.002 ± 0.014 | −0.014 ± 0.012 |

- Prediction written before: « signal blind » ⟹ waste within 2 se of 0 or positive; « signal
  present » ⟹ negative beyond 3 se. Read: within 2 se of 0 at the three sides. Noise floor
  0.012–0.030 value units = 0.04–0.11 raw: of the size of the worth at stake (0.13–0.18 raw per
  held shell, collective) ⟹ at sides 500 / 687 the signal is smaller than that worth by 2.7 / 2.0
  se, and not separable from 0. Undecided on the sign.
- Recorded 2026-12-10: the critic moves by ≈ 0.005 value units after one isolated wasted shell
  = 0.017–0.019 raw with the scale above, i.e. 0.1–0.15 of the collective worth of a held shell.

## M9 — same classes under game rules (matches, deterministic, 16 tanks + idle player)

| 0–10 s | 571 s48 side 500 | 571 s32 side 500 | 570 s36 side 500 | 570 s56 side 500 | 568 s13 side 500 | 571 s48 side 1000 | 570 s36 side 1000 |
|---|---|---|---|---|---|---|---|
| tank-matches dry within 10 s | 0.27 | 0.36 | 0.19 | 0.27 | 0.73 | 0.23 | 0.12 |
| good / mid / waste shots per tank | 3.86 / 2.94 / 2.85 | 4.77 / 2.27 / 4.45 | 5.45 / 2.99 / 1.91 | 5.02 / 2.96 / 3.14 | 7.40 / 5.04 / 5.36 | 0.19 / 1.16 / 2.73 | 0.25 / 1.27 / 2.04 |
| hit / shell | 0.36 | 0.34 | 0.36 | 0.31 | 0.29 | 0.07 | 0.10 |
| dry < 10 s tanks: shots, hit / shell | 12.8, 0.12 | 17.6, 0.23 | 17.2, 0.23 | 15.4, 0.18 | 17.7, 0.23 | 11.2, 0.05 | 11.3, 0.06 |
| dry < 10 s tanks: good / mid / waste share | 0.20 / 0.37 / 0.43 | 0.31 / 0.23 / 0.47 | 0.52 / 0.26 / 0.23 | 0.42 / 0.33 / 0.25 | 0.34 / 0.29 / 0.37 | 0.03 / 0.24 / 0.73 | 0.07 / 0.38 / 0.56 |

Nearest enemy at spawn 92 m (side 500) = the side-687 probe (94 m). Composition of 571 s48 in
game 0.40 / 0.30 / 0.30 against the sampled side-687 probe 0.36 / 0.38 / 0.26 (prediction « same
phenomenon » = shares within 0.1: met). 5.8 reserve-negative shots per tank in 10 s in game (570
s36: 4.9); 571 s48 differs from 570 s36 by more waste (2.85 vs 1.91) and fewer good shots (3.86
vs 5.45). Hits are per row, not per shot: no hit / shell by class in game. Fewer living targets
in game ⟹ fewer distant tanks within 5° of the gun by chance: mid / waste shares are not
comparable with the 32-tank probes beyond ± 0.1.

## Causal chain — each link tagged

1. *read in code* — the reward pays a hit whenever it lands and nothing else; a shell is worth
   only the later hit it can still buy; the reserve holds iff $h \ge 0.5$ while the reward is
   positive for any $h > 0$.
2. *measured* (M4) — that later hit is scarce: 0.52–0.63 of an episode's positive reward is
   earned before 10 s and 0.76–0.89 before 30 s at sides 300 / 500 **with the reserve held**
   (0.29 / 0.55 at side 687); armed tanks sit in good geometry 0.21 → 0.08 → 0.03 of the time,
   tanks live 11 / 26 / 88 s (median).
3. *measured* (M3) — in the first 10 s each tank fires 4 mid shots ($h$ 0.38 / 0.24 / 0.17 at
   sides 300 / 500 / 687) and 1.6–2.7 waste shots ($h$ 0.02–0.09) at every density, deliberately
   for the mid ones (`p_fire` ≥ 0.5 on 0.62–0.64 of them, same count in deterministic play and in
   game matches: 2.9 mid + 2.9 waste per tank).
4. *measured* (M3) — good shots refund them where targets are dense (net +0.3 shells per tank in
   10 s at side 300) and not at the game's density (−4.4 at side 687) ⟹ 0.19 → 0.38 of tanks dry
   within 10 s.
5. *measured* (M3, M10) — the tanks dry within 10 s fire mostly aligned shots that miss (good
   0.25–0.38, mid 0.09, against 0.69–0.77 / 0.28–0.32), a third of the good ones landing short;
   a miss predicts the next one (0.78 → 0.17–0.27 after ≥ 5) and the trigger stays open
   (0.42–0.74).
6. *measured for the gate, inferred per class* (M8) — where the policy trained most, the mid
   shots earn about what their shells would have bought (1.82 vs 0.86 hits per tank at side 300,
   1.64 vs 1.49 at side 500): the return is neutral on them. The waste shots earn 0.03–0.25 hits
   per tank for shells worth 1.3–1.8: the return is against them.
7. *measured* (M12) — training does remove waste shots (4.85 → 1.56 per tank in 0–10 s at side
   300 from save 10 to 48) and not mid shots (5.4 → 4.0).
8. *unmeasured* — why the rest of the waste and the shots after a run of misses persist: the
   worth of one shell to one tank under this policy, and the price the critic gives it by
   reserve and time (one figure only: 0.005 value units ≈ 0.02 raw for an isolated wasted shell;
   the advantage of a waste shot is 0 ± 0.012–0.030).
9. *unmeasured* — why the aligned shots of the early-dry tanks miss (masked target, range,
   elevation): no line-of-sight per shot in the exports.

Link 6 replaces the reading « C2 refuted, C1 supported » of `save_48_reserve_origin.md`: the gate
measurement stands, the conclusion that the return gives restraint no price where the policy
trains does not follow from it.

## Ruled out

| candidate | number that rules it out |
|---|---|
| reward / refund bug | reward quanta exact in every export; no hit nor refund on an own or already dead part (`jolt_enemy_tank.cpp:209-233`) |
| « beyond 100 m = wasted » | < 2° at 100–150 m hits 0.54–0.67 at the four sides (1.3–2.0 shots per tank) |
| sampling noise of the trigger | deterministic side 500: dry within 10 s 0.25 vs 0.28, mid 4.58 vs 4.42 shots; only waste halves; game (deterministic) 2.85 waste shots per tank |
| reflex of the first seconds | `p_fire` 0.11–0.13 for 0.5 s in every class ⟹ ≤ 0.3 shell; waste trigger 0–2 s vs 5–10 s ×1.3–1.5 |
| wrecks as the target of the waste shots | 5–24 % of the confident waste shots within 5° of a wreck (lift ×1.3–2) |
| time limit / all-dry truncation hiding a late pay-off | gated runs earn 2–7 % of their positive reward after 120 s; nothing can be earned after all-dry (code) |
| game symptom ≠ train-rule symptom | class shares within 0.1 of the side-687 probe; same 5–6 reserve-negative shots per tank in 10 s |
| discount factor (already discarded) | 572 s24 vs 571 s24, side 300: no class moves consistently (waste 3.43 vs 2.37, mid 3.89 vs 5.83) |
| training distance (already ruled out for bin 3) | mid + waste per tank in 0–10 s constant 5.6–7.0 from side 300 to 1000 |

## Open

- Worth of a shell to one tank (the gate gives a collective average under a population that
  holds); the critic's marginal price of a shell.
- Whether removing only waste shots, or only the shots after a run of misses, raises the return
  at sides 300 / 500 / 687.
- Why mid shots are fired at the game's density although they lose there by the collective rate
  (1.13 hits earned vs 1.42): generalisation of a trigger that is neutral or paying in bins 0–2,
  or individual worth below the collective one — not separated.
- Cause of the persistent misses of aligned shots (link 9).
- 571 s48 vs 570 s36 in game (more waste, fewer good shots): not addressed here.
- One checkpoint and one seed for every class figure except M12 (three saves, one side).

## Launch requests (nothing launched; each needs G7)

1. **Angle-only gates, existing binary, no new code.** Build B with the gate patch:
   `/tmp/claude-1000/-home-samuel-CLionProjects-ArenAI/ad6369ff-9af6-4fec-a3fd-3377f7af3952/scratchpad/wt_tg_b38d906d/build/arenai_agent/arenai_agent_probe`
   `--run_folder <run view: config.json + save_48> --save save_48 --resources_folder resources`
   `--output outputs/train_571_ppo_liquid/probes/save_48_side<S>_sto_gate<A>_any.csv`
   `--nb_episodes 16 --spawn_side <S> --shells 10 --shells_per_hit 2 --max_shells 30 --cuda`
   `--fire_gate_angle <A> --fire_gate_distance 100000` (command rebuilt from
   `probe_checkpoint.py:run_probe` and the patch; `/tmp` may have been purged ⟹ rebuild, 16 s).
   A = 10: removes the shots ≥ 10° off every living target (69–77 % of the waste, $h$ 0.01–0.05,
   3.2 / 3.2 / 4.0 shots per tank at sides 300 / 500 / 687); A = 5: every shot ≥ 5° off, keeps all
   aligned shots at any distance.
   Sides 500 and 687 (then 300). Measures the collective worth of the waste shots alone.
   If the return is against them: hits per tank above the policy's by ≥ 2 se (se ≈ 0.32 / 0.52
   with 16 gated episodes; the collective rate predicts +1.0 to +1.3) at both sides, emptied
   share down. If it gives them no price: gap within ± 2 se. ≈ 15 min per cell (8-episode probes
   took 7–8 min on 2026-12-10, GPU shared); A = 10 at two sides ≈ 30 min.
2. **Gate on half of the tanks** (3 more lines in the throw-away patch: gate even tank indices
   only), A = 10, sides 500 and 687, 32 episodes. Reads the worth to **one** tank: own positive
   reward of gated vs ungated tanks inside the same episodes. Noise: per-tank sd 5.1–5.4 ⟹ se
   0.33 with 512 tanks per arm. Individually penalised ⟹ gated tanks higher by ≥ 2 se (≥ 0.7);
   within ± 2 se ⟹ upper bound ≈ 0.2 reward per shell saved. ≈ 30 min per side; may stay
   undecided at that cost.
3. **Critic's marginal price of a shell**: export $V$ of the same decision with the shells input
   (state vector index `ENEMY_PROPRIOCEPTION_SIZE`, `constants.h:11-13`) shifted by ± 1/30, same
   recurrent carry (≈ 20 lines in the throw-away probe, two more critic passes per decision).
   Read $\Delta V$ × 3.4–3.7 by reserve × time × class against 0.13–0.18 raw (M8) and request 2.
   Known answer for validation: $\Delta V \ge 0$ everywhere, largest from 0 to 1 shell.
   « Critic under-prices » ⟹ < 0.05 raw at 8–10 shells in 0–10 s; else ≥ 0.1. ≈ 10 min per side.
4. **Line of sight of the target fired at**: per decision, whether the best-aligned living enemy
   is in sight (`TrainTankEnvironment::in_sight` is private, `train_environment.h:143`: call it
   inside `aim_geometry` in the throw-away build). Splits the aligned misses of the early-dry
   tanks into masked target / range / elevation. « Masked » ⟹ ≥ half of them without a clear
   path (flight reading: 0.31–0.34 land short). ≈ 8 min per side.

## M13 — angle-only gate, launch request 1 run (2026-12-11 20:06–20:38)

Launch authorised (G7, « Oui, lancer les 2 sondes »). Throw-away binary of 2026-12-10
(`wt_tg_b38d906d`, gate patch), run view = 571 config (γ 0.998) + `save_48`,
`--fire_gate_angle 10 --fire_gate_distance 100000`: fire forced to 0 when the gun is ≥ 10° off
every living target, aligned shots allowed at any distance. Train rules, sampled, 32 tanks,
**16** episodes per side (16 min 17 s / 16 min 07 s, GPU shared with training 572); reference =
the ungated sampled probes (8 episodes). Exports:
`outputs/train_571_ppo_liquid/probes/save_48_side{500,687}_sto_gate10_any*`. Reading script:
scratchpad `dump_root_cause/gate10_read.py`. ± = sd over episodes, gap in se of the difference.

Prediction written before the launch: the return is against the waste shots ⟹ hits per tank
above the policy's by ≥ 2 se at both sides (collective rate of M8 predicts +1.0 to +1.3); it
gives them no price ⟹ gap within ± 2 se.

| 571 save_48 | side 500 policy | side 500 gate 10° | gap | side 687 policy | side 687 gate 10° | gap |
|---|---|---|---|---|---|---|
| shots ≥ 10° off / tank (gate check) | 3.23 ± 0.96 | 0.00 | | 3.96 ± 0.44 | 0.00 | |
| waste shots / tank | 4.67 ± 1.02 | 1.94 ± 0.45 | −7.2 se | 5.38 ± 0.50 | 2.46 ± 0.28 | −15.2 se |
| mid shots / tank | 7.51 ± 0.83 | 7.87 ± 0.84 | +1.0 se | 6.42 ± 0.98 | 7.73 ± 1.04 | +3.0 se |
| good shots / tank | 8.84 ± 1.24 | 9.15 ± 1.53 | +0.5 se | 6.21 ± 1.59 | 6.87 ± 1.71 | +0.9 se |
| tank-episodes that empty | 0.60 ± 0.09 | **0.45 ± 0.13** | −3.2 se | 0.78 ± 0.06 | **0.59 ± 0.09** | −6.1 se |
| dry within 10 s | 0.28 ± 0.09 | 0.21 ± 0.11 | −1.8 se | 0.38 ± 0.08 | **0.26 ± 0.06** | −3.9 se |
| hits / tank | 7.62 ± 0.76 | 7.64 ± 0.97 | +0.03 (+0.1 se) | 5.00 ± 1.35 | 5.58 ± 1.54 | +0.58 (+1.0 se) |
| return / tank | 2.07 ± 0.25 | 2.10 ± 0.28 | +0.3 se | 1.36 ± 0.47 | 1.54 ± 0.43 | +0.9 se |
| episode length (s) | 151 ± 40 | 180 | | 139 ± 45 | 180 | |

- Verdict: **no price** — gap within ± 2 se at both sides. At side 500 the gain is +0.03 hits per
  tank (se 0.36) against +1.0 predicted by the collective rate ⟹ that rate does not apply to the
  waste shots (the M8 per-class inference « the return is against them » is refuted at side 500);
  at side 687 +0.58 (se 0.61) is compatible with both 0 and +1.3: undecided there.
- Established: removing the ≥ 10° shots (2.7–2.9 waste shots per tank, hit / shell ≈ 0.02) keeps
  the reserve (tank-episodes that empty −0.15 / −0.19, dry within 10 s −0.07 / −0.12) and the
  return per tank does not move: under the training objective those shots are free, and so is
  the reserve they burn. The saved shells are partly re-spent on mid shots (+0.36 / +1.31 per
  tank, +3.0 se at side 687).
- Link A (collective worth of a shell saved from a waste shot): measured ≈ 0 at side 500 (bin 2),
  undecided at side 687. Individual worth (gate on half of the tanks, request 2) still unmeasured.
- Scope: one checkpoint, one seed, every tank gated, policy not retrained, 16 vs 8 episodes,
  classes defined in-sample.

### M13b — side 687 decided on 32 episodes per arm (2026-12-11 20:45–21:06)

Launch authorised (G7, « 32 épisodes par bras »). Same binary and run view; added batches
`save_48_side687_sto_b` (policy, 24 episodes, 20:45–20:57) and
`save_48_side687_sto_gate10_any_b` (gate 10°, 16 episodes, 20:57–21:06), pooled with the first
ones. Reading script: scratchpad `dump_root_cause/gate10_read_687.py`. Batch means of hits per
tank: policy 5.00 ± 1.35 (8) / 5.28 ± 1.11 (24), gate 5.58 ± 1.54 (16) / 5.63 ± 1.15 (16).

Rule written before the launch, on the gap of hits per tank: « price » if > 2 se; « no price »
if < 2 se and the expected +1.3 is excluded at 2 se; undecided otherwise.

| 571 save_48, side 687, 32 episodes per arm | policy | gate 10° | gap |
|---|---|---|---|
| shots ≥ 10° off / tank (gate check) | 3.58 ± 0.68 | 0.00 | |
| waste shots / tank | 5.15 ± 0.66 | 2.45 ± 0.53 | −18.1 se |
| mid shots / tank | 6.86 ± 1.03 | 8.07 ± 1.16 | +4.4 se |
| good shots / tank | 6.20 ± 1.53 | 6.65 ± 1.48 | +1.2 se |
| tank-episodes that empty | 0.76 ± 0.07 | **0.59 ± 0.08** | −8.5 se |
| dry within 10 s | 0.35 ± 0.08 | **0.26 ± 0.07** | −4.5 se |
| hits / tank | 5.21 ± 1.16 | 5.60 ± 1.34 | +0.40 (+1.3 se) |
| hits / tank, shots fired before 30 s | 4.40 ± 0.85 | 4.35 ± 0.90 | −0.05 (−0.2 se) |
| return / tank | 1.45 ± 0.36 | 1.54 ± 0.39 | +0.10 (+1.0 se) |
| episode length (s) | 141 ± 42 | 180 | +5.2 se |

- Verdict by the rule: **no price** — gap +0.40, se 0.31, upper bound +1.02 < 1.3. Margin narrow:
  a true gain up to ≈ +1.0 hit per tank is not excluded, the collective rate's +1.3 is.
- Established: whatever gain there is comes late — hits from shots fired before 30 s are equal
  (4.40 vs 4.35), the +0.40 sits after 30 s, in episodes the gate lets run to the 180 s limit
  (policy episodes end all-dry at 141 s on average). The 3.6 shells per tank saved in the opening
  buy nothing inside the first 30 s; they go to mid shots (+1.21 per tank, +4.4 se).
- Link A, collective, at the game's side-500 density: the training return gives the off-axis
  shots and the reserve they burn no measurable price (≤ +1.0 hit per tank for 2.7 shells saved
  and 0.17 fewer tanks emptied), and none at all within 30 s.

## M14 — half-gate instrument prepared, placebo read (2026-12-11, nothing launched)

Launch request 2 prepared: throw-away worktree `wt_tg_b38d906d`, `probe.cpp` gains
`--fire_gate_every N --fire_gate_offset K` (gate applied to tanks `K, K+N, …`; defaults 1 / 0 =
every tank, as before). **Not built** (build ⟹ G7). Reading script: scratchpad
`dump_root_cause/half_gate_read.py` — per episode, mean over even tanks minus mean over odd
tanks (16 each), then mean ± se over episodes.

Placebo on the existing exports (no half gate: the gap must be 0), 571 save_48, sampled:

| even − odd tanks, per episode | 500 policy (8) | 687 policy (32) | 500 gate 10° (16) | 687 gate 10° (32) | pooled (88) |
|---|---|---|---|---|---|
| hits / tank | −1.03 (−1.0 se) | −0.84 (−1.5) | −0.70 (−0.7) | −0.85 (−1.4) | −0.84 ± 0.36 (−2.3 se) |
| hits / tank, shots before 30 s | −0.89 (−1.1) | −0.94 (−2.3) | −0.59 (−0.7) | −0.97 (−2.3) | −0.88 ± 0.26 (−3.4 se) |
| return / tank | −0.69 (−1.1) | −0.61 (−1.8) | −0.33 (−0.7) | −0.39 (−1.2) | −0.49 ± 0.19 (−2.5 se) |
| emptied | −0.04 | −0.06 (−2.1) | +0.04 | +0.01 | −0.01 ± 0.02 |
| sd of the per-episode gap, hits / return | 2.93 / 1.74 | 3.24 / 1.91 | 3.92 / 1.82 | 3.45 / 1.83 | 3.36 / 1.82 |

- Placebo **fails**: even-index tanks land ≈ 0.85 fewer hits per tank than odd-index ones in all
  four independent sets (pooled −2.3 se, −3.4 se on shots before 30 s). Cause not looked for
  (index-dependent spawn position is the candidate). A half gate on a fixed parity would read
  this bias as an effect ⟹ the gated parity must alternate (`--fire_gate_offset 0` on half of
  the episodes, `1` on the other half; effect = half the difference of the two gaps).
- Noise: sd of the per-episode gap 3.36 hits / 1.82 return (tanks of one episode are not
  independent: the request's « se 0.33 with 512 tanks per arm » was optimistic). With the
  alternating design se = sd / √n over all episodes: 64 episodes ⟹ 0.42 hit / 0.23 return
  (resolves an individual gain ≥ 0.84 hit per tank at 2 se), 150 episodes ⟹ 0.27 / 0.15
  (≥ 0.55 hit). The collective upper bound at side 687 is +1.0 hit per tank (M13b): an
  individual price of that size needs ≈ 150 episodes ≈ 2 h 30 per side.

## M15 — individual worth of the withheld off-axis shells: half gate, alternating parity (2026-12-11 22:05–22:42)

Launch authorised (G7, « 64 épisodes »; build of the throw-away binary included, 16 s). Side 687,
sampled, 32 tanks, gate 10° (no shot ≥ 10° off every living target, any distance) on every other
tank: `--fire_gate_every 2 --fire_gate_offset 0` (even tanks gated, 32 episodes, 18 min 27 s)
then `--fire_gate_offset 1` (odd tanks gated, 32 episodes, 18 min 49 s). Exports
`outputs/train_571_ppo_liquid/probes/save_48_side687_sto_gate10_half{0,1}*`. Scripts: scratchpad
`dump_root_cause/half_gate_verdict.py`, `half_gate_discount.py`. Effect = gated − ungated tanks
of the same episodes = half the difference of the two « even − odd » gaps (parity bias cancels;
residual bias here −0.29 hit). Rule written before the launch: individual price iff gated tanks
above ungated by > 2 se on hits per tank.

| per tank, 64 episodes | gated | ungated | effect (se) |
|---|---|---|---|
| shots ≥ 10° off (gate check) | 0.00 | 3.81 | −3.81 |
| hits | **5.98** | 4.79 | +1.19 (0.41, +2.9 se) |
| hits, shots fired before 30 s | 4.46 | 4.11 | +0.35 (0.31, +1.1 se) |
| return | **1.76** | 1.16 | +0.60 (0.22, +2.7 se) |
| positive reward | 2.91 | 2.32 | +0.59 (0.20, +3.0 se) |
| shots | 17.88 | 17.34 | +0.54 (+0.6 se) |
| emptied | **0.61** | 0.75 | −0.14 (−6.3 se) |
| dry within 10 s | **0.26** | 0.34 | −0.08 (−4.8 se) |
| alive at 30 s | 0.65 | 0.65 | 0.00 |

Effect on the return discounted from the first decision, and by time window:

| $\gamma$ (horizon $0.1/(1-\gamma)$) | 0.99 (10 s) | 0.995 (20 s) | 0.998 (50 s, run 571) | 0.999 (100 s) | 0.9995 (200 s, run 572) | 0.9998 | 1 |
|---|---|---|---|---|---|---|---|
| effect (se) | +0.08 (+1.0) | +0.13 (+1.2) | +0.24 (+1.6) | +0.34 (+1.9) | +0.44 (+2.3) | +0.52 (+2.5) | +0.60 (+2.7) |

| window (s) | 0–10 | 10–30 | 30–60 | 60–120 | 120–180 |
|---|---|---|---|---|---|
| effect on the return (se) | +0.10 (+0.9) | +0.07 (+0.7) | +0.17 (+2.6) | +0.11 (+1.9) | +0.15 (+4.2) |

- Verdict by the rule: **individual price** — a tank that withholds its ≥ 10° shots (3.8 shells)
  while half of the others do not lands +1.19 hits (+2.9 se) and earns +0.60 return (+2.7 se)
  per episode, ≈ 0.16 return per withheld shell, at equal survival.
- Established: the price is late — 0.43 of the +0.60 comes after 30 s, hits from shots fired
  before 30 s are within noise (+1.1 se) — and so it shrinks with the discount: +0.24 (+1.6 se,
  not separable from 0) at the run's $\gamma$ 0.998, +0.44 (+2.3 se) at 0.9995.
- Consequence for the earlier readings: the collective gates (M13, M13b: +0.40 hit per tank when
  every tank withholds) and the individual effect (+1.19) differ — late hits go to the tanks
  that still have shells, a relative advantage that partly cancels when all hold. The quantity
  each tank's advantage sees is the individual one ⟹ « the training return gives the reserve
  no price » holds collectively, **not** for one tank; « the horizon is not the cause »
  (2026-12-10 gate, 2026-12-11 removal-test reading of $\gamma$) rested on the collective gate
  and is not supported by this reading: at the limit $\gamma = 1$ the individual signal exists,
  at 0.998 it is 0.39 of it.
- Orders of magnitude, not a result: recorded critic price of one wasted shell ≈ 0.02 raw
  (0.005 value units) against 0.06 (γ 0.998) to 0.16 (γ 1) measured here per withheld shell;
  per-tank return sd ≈ 5 per episode.
- Scope: one checkpoint, one seed, half of the tanks gated (not a single deviating tank), gate
  defined on geometry the policy does not observe directly, policy not retrained; 572
  ($\gamma$ 0.9995) shows no reserve effect at save_24 under train rules, its game decision
  rule (save_32 / save_48) is unread.

## M16 — link 8: the critic's price of one shell along the trajectory (2026-12-11 23:35–23:59, existing exports, nothing launched)

Asked by the developer (« oui mesure »). Scripts: scratchpad
`/tmp/claude-1000/-home-samuel-CLionProjects-ArenAI/1ee93dc2-66eb-4b14-bcc8-c6279dd06097/scratchpad/dump_measure/`
(`n1_critic_price.py` 71 s — over the 1 min bound, not announced; `n1b_cell.py` 18 s). Instrument:
natural experiment on the sampled trigger — armed decisions in waste geometry with `p_fire` < 0.2
(306 077 decisions, 7 325 fired, fired share 0.024 = mean `p_fire` 0.024), effect of firing on
$V(t+k) - V(t)$, stratified by `p_fire` bin, se by episode bootstrap; exports 300 / 500 / 687
(a, b) / 1000 policy + the ungated tanks of the two half-gate runs. Replaces request 3 (input
shifted by ± 1/30): same quantity, read on the states the GAE bootstraps on. Raw = value × 3.6 (M7).

Validation: placebo $V(t) - V(t-k)$, $k$ = 1 / 3 / 5: −0.0006 ± 0.0008 / +0.0010 ± 0.0018 /
+0.0007 ± 0.0021 (null); net shells at $t+k$ fired − held −0.99 → −0.89 from $k$ = 1 to 20 (the
treatment is one shell); $k$ = 1 is positive (+0.0044: shell in flight), read from $k \ge 3$.

| waste, `p_fire` < 0.2 | fired | $k$ = 3 (0.3 s) | $k$ = 10 (1 s) | $k$ = 20 (2 s) |
|---|---|---|---|---|
| all | 7325 | −0.036 ± 0.004 raw | −0.054 ± 0.008 | −0.053 ± 0.010 |
| 0–10 s, reserve 8–10 (rule cell) | 1983 | −0.068 ± 0.013 | **−0.129 ± 0.025** | −0.096 ± 0.032 |
| 0–10 s, reserve 4–7 | 746 | −0.033 ± 0.013 | −0.055 ± 0.026 | −0.085 ± 0.039 |
| 0–10 s, reserve 1–3 | 227 | −0.003 ± 0.019 | +0.020 ± 0.035 | −0.006 ± 0.044 |
| ≥ 10 s, reserve 4–10 | 1946 | −0.034 ± 0.006 | −0.056 ± 0.010 | −0.068 ± 0.012 |
| ≥ 10 s, reserve 1–3 | 1009 | −0.015 ± 0.005 | −0.017 ± 0.007 | −0.012 ± 0.010 |
| reserve > 10, any time | 1414 | −0.013 ± 0.010 | +0.019 ± 0.017 | +0.011 ± 0.024 |
| side 687 exports only | 5510 | −0.038 ± 0.005 | −0.059 ± 0.010 | −0.063 ± 0.010 |

Mid geometry, `p_fire` < 0.2 (4 146 fired): −0.040 / −0.070 / −0.080 raw at $k$ = 3 / 10 / 20.

- Rule written in request 3 (« critic under-prices » ⟹ < 0.05 raw at 8–10 shells in 0–10 s; else
  ≥ 0.1): 0.129 ± 0.025 at 1 s, 0.096 ± 0.032 at 2 s ⟹ **the critic does not under-price the
  shell**. At side 687 its price (0.059–0.063 raw) equals the individual worth measured by the
  half gate at the run's discount (M15: +0.24 / 3.81 shells = 0.063 raw at $\gamma$ 0.998).
- The figure recorded 2026-12-10 (0.005 value units ≈ 0.02 raw after one isolated wasted shell)
  is superseded: 0.015 value units ≈ 0.054 raw on 7 325 shots with a null placebo.
- Known answer « largest from 0 to 1 shell » **not** met: the last shells are the cheapest
  (reserve 1–3: 0.00–0.02 raw), a shell above 10 is free. The critic prices the reserve between
  4 and 10 shells and gives going dry no price of its own.

## M17 — the trigger against that price (existing exports, `n2_trigger_vs_price.py`, < 1 s)

Shooter's positive reward per hit: 3.64 / 7.62 = 0.478 raw (side 500), 2.45 / 5.00 = 0.490 (side
687) ⟹ break-even hit / shell of a shot under the learning signal
$h^\ast = \lambda / (g + 2\lambda)$ ($\lambda$ price of a shell, $g$ gain of a hit, 2 shells refunded
per hit, each worth $\lambda$) = 0.054 / 0.588 = **0.09** (0.14–0.17 in the opening at reserve
8–10; 0.20 at $\gamma = 1$ with the half gate's 0.157), below the 0.5 that holds the reserve.
Structural: $h^\ast < 1/2$ for every finite $\lambda$ and $g > 0$ — with $k$ shells refunded per
hit, $h^\ast = \lambda/(g + k\lambda) < 1/k$ — so a reward-maximising trigger always fires
reserve-negative shots; the gap closes only as $\lambda / g \to \infty$. (First written as
$\lambda / g$ = 0.11 / 0.33, which left out the refund's worth; corrected 2026-12-11.)

Armed fire rate per decision against the bucket's hit / shell (side 500 / 687):

| gun angle, target distance | hit / shell | expected gain of a shot (raw) | fire rate per armed decision |
|---|---|---|---|
| < 2°, 60–100 m | 0.68 / 0.68 | 0.32 / 0.34 | 0.79 / 0.72 |
| < 2°, 100–150 m | 0.63 / 0.54 | 0.30 / 0.26 | 0.55 / 0.45 |
| 2–5°, 60–100 m | 0.53 / 0.47 | 0.25 / 0.23 | 0.53 / 0.41 |
| < 2°, > 150 m | 0.28 / 0.27 | 0.14 / 0.13 | 0.23 / 0.15 |
| 2–5°, 100–150 m | 0.20 / 0.18 | 0.10 / 0.09 | 0.25 / 0.25 |
| 2–5°, > 150 m | 0.14 / 0.07 | 0.07 / 0.04 | 0.11 / 0.07 |
| 5–10°, > 150 m | 0.05 / 0.03 | 0.03 / 0.01 | 0.05 / 0.04 |
| ≥ 20°, > 150 m | 0.01 / 0.00 | 0.00 / 0.00 | 0.04 / 0.04 (median `p_fire` 0.008) |

- The trigger is ordered by the expected gain and stays partly open down to gains of 0.07–0.14
  raw, i.e. above the critic's price and below the reserve's break-even. Mid shots fired at
  `p_fire` ≥ 0.8: 3.42 / 2.86 per tank at $h$ 0.30 / 0.25 (gain 0.14 / 0.12 raw > price): fired
  on purpose, paying under the signal, reserve-negative.
- Waste shots per tank by `p_fire` at fire (side 500 / 687, 4.67 / 5.38 in all): < 0.05: 0.91 /
  1.22 (rate 0.010 / 0.011 over 90 / 107 armed waste decisions per tank); 0.05–0.2: 1.24 / 1.42;
  0.2–0.5: 0.96 / 0.95; ≥ 0.5: 1.56 / 1.79 (median 17–28° off axis, 210–240 m, $h$ 0.01).
  ⟹ 0.46–0.49 of the waste is a leak of a trigger that is closed (`p_fire` < 0.2) integrated
  over ≈ 100 decisions at 10 Hz; 0.33 is confident fire at nothing hittable — **unexplained**
  (wrecks: 5–24 %, M6).
- Fire entropy regulator ruled out for the leak: `alpha_fire` at its floor 1e-4 over the whole
  run (CSV), `discrete_target_proba` 0.01.

## M18 — link 9: the aligned misses of the early-dry tanks and the terrain (`n3_fire_path.py`, < 3 s)

Instrument: clearance of the low ballistic arc from the gun pivot to the nearest enemy against
the height map (geometry of `.claude/skills/rl-hypothesis/scripts/fire_line_clearance.py`,
validated on the oracle 2026-12-08), good-geometry shots whose best-aligned enemy is the nearest,
first 30 s. Validation here: hit / shell 0.14–0.29 with the path blocked against 0.69–0.86 with
> 1 m of clearance, short landings 0.53–0.74 against 0.06–0.32, at the three sides.
Prediction written before: « terrain » ⟹ blocked share ≥ 0.4 among the early-dry tanks' good
shots **and** their clear-path hit ≥ 0.6; « not terrain » ⟹ blocked share within 0.1 of the
others' and clear-path hit ≤ 0.5.

| good shots on the nearest, 0–10 s | side 300 | side 500 | side 687 (a) | side 687 (b, 24 ep.) |
|---|---|---|---|---|
| early-dry: n, hit / shell | 100, 0.25 | 153, 0.36 | 109, 0.22 | 505, 0.33 |
| early-dry: path blocked / clearance < 1 m | **0.47 / 0.58** | 0.23 / 0.39 | 0.28 / 0.52 | 0.37 / 0.52 |
| others: path blocked / clearance < 1 m | 0.02 / 0.08 | 0.01 / 0.04 | 0.07 / 0.21 | 0.04 / 0.16 |
| early-dry: hit blocked / hit clear > 1 m | 0.19 / 0.38 | 0.06 / 0.55 | 0.03 / 0.37 | 0.12 / 0.52 |
| others: hit clear > 1 m | 0.86 | 0.85 | 0.76 | 0.77 |
| median `p_fire` of the early-dry tanks' blocked shots | 0.99 | 0.98 | 0.95 | 0.98 |
| blocked good shots per early-dry tank-episode | 0.96 | 0.49 | 0.32 | 0.71 |

- Verdict: **half terrain**. The early-dry tanks fire 0.39–0.58 of their aligned shots through a
  blocked or grazing path (others 0.04–0.21) at a confident trigger, and those hit 0.03–0.19; the
  rule's two bounds are not both met (blocked share ≥ 0.4 at side 300 only; clear-path hit 0.37–
  0.55 < 0.6): with a clear path they still hit 0.37–0.55 against 0.76–0.86 — selection on the
  outcome (early-dry is defined by the misses) or another cause, not separated.
- Sight line (eye to eye, `aim_p` ≥ 0.26 proxy): the nearest enemy is in sight on 0.97–0.98 of
  these shots, early-dry tanks included ⟹ « masked target » refuted; the target is seen, the low
  arc clips the ground.
- The trigger reads the clearance partly: armed `p_fire` median 0.38–0.47 blocked against 0.78–
  0.95 at > 1 m (sides 500 / 687), fire rate 0.46–0.53 against 0.60–0.74; not at side 300 (0.96).
- Size: 0.3–1.0 blocked aligned shot per early-dry tank-episode out of ≈ 13 opening shots ⟹ the
  terrain explains why some aligned shots miss, not why the reserve empties: mid + waste shots
  are 8.9 of the 13.6 opening shots of the early-dry tanks at side 500 (M3).

## Causal chain after M16–M18

1. *code* — reward on hits only; reserve holds iff $h \ge 0.5$.
2. *measured* — a hit is worth 0.48–0.49 raw to its shooter (M17).
3. *measured* — a shell is worth 0.063 raw to one tank at $\gamma$ 0.998 (M15), and the critic
   prices it 0.054 ± 0.008 (0.059–0.063 at side 687; 0.10–0.13 at reserve 8–10 in 0–10 s) (M16).
4. *measured* — the trigger is ordered by the expected gain and fires on purpose shots at
   $h$ 0.25–0.30, above $h^\ast$ = 0.09–0.17 and below 0.5 (M17).
5. ⟹ at this checkpoint the opening salvo is the policy **following** its learning signal, not
   a signal it fails to learn: the objective's break-even $h^\ast$ sits under the reserve's 0.5
   at every discount (0.20 at $\gamma = 1$) and by construction ($h^\ast < 1/2$ for any finite
   shell price), the price being low because a kept shell buys ≈ 0.31 later hit (M15).
6. *open* — the 0.33 of waste shots fired confidently at nothing hittable; the 0.46–0.49 leak of
   a closed trigger sampled at 10 Hz (0.9–1.2 + 1.2–1.4 shots per tank); the clear-path misses of
   the early-dry tanks; why a kept shell buys so little later (opportunities ÷ 2.5–4 after 30 s
   with the reserve held, M4: game or policy, not separated).

Scope: one checkpoint, one seed, train rules; prices read on the policy's own states; no remedy
proposed (M6).

## M19 — why a kept shell buys little later: target supply against take-up (2026-12-11 23:58, existing exports, `n4_supply.py` / `n4b_supply.py`, 6–33 s)

Asked by the developer (« Oui, prépare-la »: separate the game from the policy). Per living tank,
one decision in five: **supply** = a living enemy within 150 m whose low ballistic fire path
clears the height map by > 1 m (a settled gun hits 0.81–0.97 there, 570 s36 oracle);
**take-up** = gun within 5° of an enemy within 150 m. Held-reserve exports (`gate5_100`), mean
± sd over 8 episodes. Rule written before: « game » ⟹ supply after 30 s ≤ 1/3 of the 0–10 s one;
« policy » ⟹ ≥ 2/3 while the take-up given supply halves.

| side 500, reserve held | 0–10 s | 10–30 | 30–60 | 60–120 | 120–180 |
|---|---|---|---|---|---|
| living tanks | 27.6 | 18.5 | 14.8 | 12.8 | 11.8 |
| supply, per living tank-decision | 0.93 ± 0.04 | 0.73 ± 0.11 | 0.54 ± 0.11 | 0.35 ± 0.13 | 0.23 ± 0.12 |
| hittable seconds per tank-episode | 8.0 | 8.4 | 7.4 | 8.2 | 5.1 |
| gun within 5° of a near enemy, given supply | 0.27 ± 0.03 | 0.27 ± 0.10 | 0.25 ± 0.10 | 0.17 ± 0.08 | 0.13 ± 0.13 |
| aligned and hittable seconds per tank-episode | 2.2 | 2.3 | 1.9 | 1.5 | 0.7 |
| gun > 30° off the hittable nearest enemy | 0.62 | 0.71 | 0.65 | 0.69 | 0.71 |
| median `p_fire`, armed, aligned, supply | 0.78 | 0.76 | 0.78 | 0.94 | 0.97 |

Side 687 (held): supply 0.77 → 0.56 → 0.37 → 0.29 → 0.26; hittable seconds 7.1 / 8.5 / 7.1 / 9.6 /
8.2; take-up 0.20 / 0.24 / 0.19 / 0.22 / 0.23; aligned-and-hittable seconds 1.4 / 1.9 / 1.3 / 2.2 /
2.1; median `p_fire` aligned 0.83–0.90. Side 300 (held): supply 0.99 → 0.82 → 0.47 → 0.34 → 0.30;
hittable seconds 7.8 / 6.6 / 4.1 / 5.2 / 4.3; take-up 0.41 → 0.37 → 0.26 → 0.26 → 0.24. Policy
exports (tanks go dry): same supply (side 500: 0.92 → 0.67 → 0.54 → 0.40 → 0.32); take-up rises
0.28 → 0.42–0.48 while the armed share given supply falls 0.89 → 0.16 → 0.00.

- By the rule: **neither pure** — supply per living tank-decision after 30 s is 0.25–0.62 of the
  opening's (between 1/3 and 2/3), the take-up does not halve (it is low from the first second).
- Established: after 30 s a tank still has a hittable enemy for 20.7 s (side 500), 24.9 s (687),
  13.6 s (300) per tank-episode — 1.7 to 3.5 × the hittable seconds of the opening 10 s — and
  its gun is within 5° of a near enemy during 0.13–0.27 of them (> 30° off the hittable nearest
  on 0.6–0.7 of the decisions, at every window, opening included). When it is aligned the
  trigger is open (median `p_fire` 0.76–0.97, no closing with time).
- ⟹ lead, observational: the late worth of a shell is bounded by the gun laying (target
  acquisition), not by the targets the arena offers nor by the trigger. Intervention to confirm:
  M20.

## M21 — camera placement as a candidate cause (2026-12-12 00:05–00:16, existing exports, `n6_view.py` 13 s, `n7_parallax.py` < 1 s)

Asked by the developer: « est-ce que ça ne pourrait pas être du fait de la position et de la
direction de la caméra de l'agent ? […] ça serait peut être mieux qu'elle soit devant le canon et
qu'elle pointe dans sa direction ? ». Code at `b38d906d` (`arenai_model/src/tank/parts/canon.cpp:
137-147`): the vision camera is attached to the canon body, at (0, 4, −20) in its frame, looking
at (0, 0, 100) — it follows the gun in yaw and pitch, 20 m behind and 4 m above, its axis
crossing the gun axis at 100 m. Vertical field 45° on 256 × 128 ⟹ ± 39.6° wide, ± 22.5° at zoom
× 2 (`ZOOM_MAGNIFICATION`); `p_zoom` > 0.5 on 1.00 of the decisions of s48: the policy is always
zoomed.

Target acquisition (decisions where the nearest enemy is hittable, held-reserve exports, sides
500 / 687, all windows): out of the main view at zoom 2 on **0.62 / 0.63** (behind, > 90°: 0.34–
0.43 of all), in view with the gun within 5° 0.18 / 0.22, in view with the gun ≥ 5° off 0.20 /
0.15; stable from 0–10 s to 120–180 s (out of view 0.66–0.70 → 0.49–0.53). Unzoomed bound: out
of view 0.50 / 0.51. ⟹ the unlaid gun of M19 is mostly a target outside the main view, which a
camera at the muzzle does not change (same field).

Parallax trace in the elevation (aligned shots on the nearest, |yaw| < 2°, policy exports of
the four sides, median pitch of the target in the canon frame, > 0 = gun low):

| distance (m) | n | policy | ballistic | target centred in the image | hit / shell | hit within 0.5° of ballistic |
|---|---|---|---|---|---|---|
| 20–40 | 359 | +1.36° | −0.16° | +3.56° | 0.78 | 0.95 (n 38) |
| 40–60 | 747 | +0.48° | −0.23° | +1.81° | 0.80 | 0.83 (n 188) |
| 60–80 | 1487 | −0.14° | −0.32° | +0.76° | 0.68 | 0.75 (n 546) |
| 80–100 | 1655 | −0.57° | −0.40° | +0.22° | 0.63 | 0.75 (n 630) |
| 100–130 | 1224 | −0.84° | −0.50° | −0.18° | 0.52 | 0.71 (n 462) |
| 130–170 | 343 | −0.99° | −0.63° | −0.54° | 0.37 | 0.53 (n 153) |

- The parallax leaves a trace under 60 m (gun 1.5° low at 20–40 m, 0.7° at 40–60 m, 0.35–0.4 of
  the way to the image-centred aim) and none beyond 60 m; it costs hits under 40 m only (0.78
  against 0.95, n 38). Interquartile range of the pitch 1.2–2.8° at every distance: dispersion,
  not parallax, is the elevation error beyond 60 m. Consistent with 2026-11-12 (« parallax −30 %
  < 50 m »).
- Removal test for the dump (M6): the limit « no parallax » is the ballistic-aligned subset —
  effect under 40 m only, where hit / shell is already 0.78–0.80, and no effect on the 0.62 of
  hittable time spent with the target out of view ⟹ **discarded lever for the dump**; a real,
  small term of the short-range aim.

## M20 — one tank in four with a perfect gun: first launch invalid (2026-12-12 00:03–00:16)

Launch authorised (G7, « Lancer 2 × 16 épisodes »). Throw-away patch on build B: `--oracle_every`
/ `--oracle_offset` (the oracle drives the gun and trigger of tanks `i % every == offset` only,
the others keep the policy) and `--oracle_clear_view` (the oracle's target = nearest enemy with a
clear straight line from the gun pivot), with the fire gate 5° / 150 m on the same tanks.
**Instrument broken, exports deleted, no verdict**: the clear-view ray started 6 m from the pivot
(`in_sight`, `OWN_TANK_CLEARANCE`), i.e. inside the tank's own 10 m barrel as soon as the gun
came within a few degrees of the target, so an aligned target read as masked — oracle tanks fired
0.74 shell per tank (policy 18.1), none before 30 s, gun within 5° of a near enemy 0.38 of the
time. Run 0 complete (16 episodes), run 1 stopped at episode 2. Miss: launched at full size
without the known-answer check the method requires (an all-oracle episode must fire and hit
≥ 0.7 at 60–100 m, as on 570 s36). Fix prepared, not built: ray started 12 m from the pivot.

## M20b — one tank in four with a perfect gun: corrected launch (2026-12-12 02:32–02:52)

« Diagnostic jetable, pas un remède. » Relaunch authorised (G7, « Relancer avec validation »).
Fix: clear-view ray started 12 m from the gun pivot. Validation, one all-oracle episode (side 687,
36 s): 400 shots, hit / shell 0.855, 325 shots in 0–10 s, 0.96 / 0.95 / 0.78 at 0–60 / 60–100 /
100–150 m (known answer ≥ 0.7 at 60–100 m: met). Then `--oracle --oracle_clear_view
--oracle_every 4 --oracle_offset {0,1} --oracle_tolerance 1 --fire_gate_angle 5
--fire_gate_distance 150 --fire_gate_every 4 --fire_gate_offset {0,1}`, 16 episodes each (9 min
16 s each), sampled, 32 tanks, side 687: 8 tanks per episode have their gun servoed on the
nearest enemy with a clear straight line and fire only within 1° and 150 m, their driving and
the 24 other tanks stay the policy's. Exports `probes/save_48_side687_sto_oracle4_o{0,1}*`,
script `n5_oracle.py`. Effect = oracle − policy tanks of the same episodes, se over 32 episodes.
Rule written before: « policy » ⟹ hits from shots fired after 30 s ≥ 2 × the policy tanks',
beyond 2 se, reserve kept; « game » ⟹ within 2 se.

| per tank | oracle gun (256) | policy, same episodes (768) | effect (se) |
|---|---|---|---|
| hits | **18.80** | 3.68 | +15.13 (+28 se) |
| hits, shots of 0–10 / 10–30 / 30–60 / 60–180 s | 10.66 / 3.54 / 2.10 / 2.51 | 2.79 / 0.68 / 0.14 / 0.06 | +7.87 / +2.86 / +1.95 / +2.45 |
| hits, shots fired after 30 s | **4.61** | 0.21 | +4.40 (0.46, +9.5 se) |
| shots | 22.56 | 13.69 | +8.87 |
| hit / shell, same four windows | 0.88 / 0.78 / 0.79 / 0.79 | 0.29 / 0.24 / 0.19 / 0.20 | |
| return | 7.62 | 0.12 | +7.50 (+24 se) |
| emptied / dry within 10 s | 0.00 / 0.00 | 0.61 / 0.33 | |
| reserve at 30 s (shells) | 22.1 | 2.0 | |
| alive at 30 s / life (s) | 0.67 / 115 | 0.47 / 74 | |

- Verdict by the rule: **policy**. With the same driving, in the same arena, a tank whose gun is
  laid for it lands 4.61 hits with its shots of after 30 s (policy tanks of the same episodes
  0.21; policy tanks of all-policy episodes 0.68, held-reserve ones 1.52: M15), hits 0.78–0.88
  per shell at every window and never empties: its reserve grows to 22 shells at 30 s. The arena
  offers late targets; the reserve economy holds by itself for a gun that is laid
  ($h$ > 0.5 ⟹ refunds exceed shots).
- ⟹ the low worth of a kept shell (M15–M17) comes from the policy's gun laying, not from the
  game: the dump is downstream of target acquisition. Chain: target out of the main view on 0.62
  of the hittable time (M21) and gun within 5° on 0.13–0.27 of it (M19) ⟹ few good shots and a
  kept shell that buys ≈ 0.31 later hit ⟹ break-even $h^\ast$ 0.09–0.20 ⟹ mid shots pay ⟹ reserve
  emptied.
- Scope: the oracle reads true positions all around (360°) — an upper bound on what laying buys,
  not a statement that the policy's observations allow it; 25 % of the tanks are oracles, so the
  policy tanks of these episodes die sooner (alive at 30 s 0.47 against 0.65 all-policy) and
  their own figures are not the all-policy ones; oracle late hits are then limited by enemies
  left within 150 m (gun within 5° of an enemy < 150 m 0.05 of the time after 30 s: the near
  ones are dead, the tank does not approach). One checkpoint, one seed, train rules.
- Open: why the gun is not laid on a target that exists — out-of-view targets (panorama read
  only under 60 m, 570 s36) against in-view targets not held (0.15–0.20 of the hittable time).

## M22 — panorama resolution as a candidate cause of the unlaid gun (2026-12-12 03:07–03:20)

Asked by the developer: « pourquoi le canon n'est pas pointé ? le panorama ne manque-t-il pas de résolution
verticale et horizontale ? quitte à ajouter plus de conv pour compresser le tout ». Code (`arenai_core/types.h`,
`panorama_camera.cpp`, `panorama_encoder.cpp`): 1024 × 64, four 90° views ⟹ 0.35°/px wide, 0.44°/px high
(vertical field 28.1°); 4 stride-2 blocks ⟹ 4 × 64 map, fold ⟹ 256 values, one column = 5.6°. An 8 m tank spans
22 / 13 / 9 px at 60 / 100 / 150 m; the hittable out-of-view targets of M19 / M21 are within 150 m.

- Supervised bench on the 567 s32 export, native against half and quarter resolution (launch authorised, G7;
  `runs/2026-12-03-22-19-28_ElMatador_train_567_ppo_liquid/probes/bench_panorama_capacity.md`, last section):
  detection AUC native / half 0.917 / 0.916 (< 60 m), 0.934 / 0.928 (60–100 m), 0.807 / 0.787 (100–200 m) ⟹
  plateau under 100 m; ≈ 0.02 AUC per doubling at 100–200 m (at the rule's threshold: undecided).
- The trained actor reads less than its pixels carry: 570 s36 side of the nearest 0.78 / 0.69 / 0.66 against the
  supervised 0.92 / 0.93 / 0.81 (neighbouring tasks), flat from 108 k to 985 k (0.84 / 0.69 → 0.76 / 0.67, same
  decoder). No panorama export exists for 571.
- ⟹ **lever « more panorama resolution + one more convolution » discarded under 100 m** (M6); undecided at
  100–150 m with an effect size 7–12 × smaller than the actor's gap to the supervised reading. « Why the gun is
  not laid » stays open: what remains is why the policy gradient leaves the panorama encoder under its ceiling.

## M23 — the encoder's height reduction as a candidate cause (2026-12-12 03:25–03:39)

Asked by the developer: « je me dis que c'est peut être le pb cette réduction si on ne l'a pas testé ». Tested
on the trained actor of 570 s36 (same lineage; no panorama export for 571), launch authorised (G7):
`runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/probes/save_36_panorama_fold.md`. Side of the off-field
nearest enemy read after the actor's fold 0.801 / 0.684 / 0.666 (< 60 / 60–100 / 100–200 m) against a fold
refitted on the map before it 0.823 / 0.637 / 0.667 ⟹ the fold drops nothing measurable (reader noise 0.03–0.05);
supervised, the reduction is not a ceiling (three benches). **Lever discarded (M6)**; what remains: the policy
gradient leaves the panorama convolutions under what they can carry (supervised 0.92 / 0.93 / 0.81).

## M24 — the policy gradient received by the panorama encoder (2026-12-12 04:09–05:11)

Asked by the developer after M22 / M23: « alors quel est le pb ? », then « Oui, prépare-la ». New probe
`arenai_agent_panorama_gradients` (launch authorised, G7; control episode first, then 16 episodes, side 500,
sampled): [`probes/save_48_panorama_gradients.md`](../probes/save_48_panorama_gradients.md). Adam-preconditioned
effect of each policy-gradient term on the panorama encoder, measured on the canon-yaw mean toward the nearest
enemy. Oracle advantage (yaw noise toward the off-field enemy) z 8.1 / 5.7 at 60–100 / 100–200 m (control valid
there; 4.96 under 60 m), shuffled within 1.2 se. Run advantage: 0.8 ± 5.2 / 1.7 ± 5.5 vs oracle 305 / 250 ⟹
0.3 % / 0.7 % (≤ 4–5 % at + 2 se), gradient norm 0.66 = shuffled 0.65. ⟹ **link measured: the encoder receives
no « turn toward the off-field enemy » signal from the training objective**; the panorama is under its ceiling
because nothing asks it for the bearing. Mean canon yaw toward the off-field nearest 0.007–0.045 vs 0.26 in view.
Open: why the run advantage carries no turn-toward credit off-field (return within the horizon, aim shaping in
view only, dilution) — the next link, upstream in the credit signal.

## M25 — why the advantage gives no credit for turning toward the off-field enemy (2026-12-12, existing exports)

Asked by the developer: « prépare la mesure de pourquoi l'avantage ne crédite pas ce virage ». Script
`.claude/skills/rl-hypothesis/scripts/turn_credit_decomposition.py` (1.4 s per export) on the sampled policy
exports `save_48_side{300,500,687,1000}_sto` (8 episodes each). $z$ = canon-yaw exploration noise in σ units,
signed toward the nearest enemy; per cell, slope of each term on $z$. Known answers met on every side:
in view, armed, < 100 m, one σ moves the gun 0.86–1.19° toward the enemy at the next decision (−5.1 to −7.4 se);
the trainer's advantage rebuilt offline has $|\mathrm{corr}(z, \hat A)| \le 0.0024$ off-field at 60–200 m
(M24: 0.3–0.7 % of an oracle).

Side 500, off-field ($|\text{yaw}|$ 30–150°), armed rows (dry rows alike):

| term (slope per σ of noise) | 0–60 m | 60–100 m | 100–200 m |
|---|---|---|---|
| armed share of the cell | 0.32 | 0.42 | 0.30 |
| $\Delta|\text{yaw}|$ at +1 decision (°) | −1.17 (−11.7 se) | −1.24 (−15.8 se) | −1.64 (−18.2 se) |
| at +5 / +10 / +30 decisions (°) | −0.19 / +0.38 / +0.50 | −0.32 / +0.04 / +0.06 | −1.35 / −0.26 / +0.29 |
| trainer advantage $\hat A$ | −0.2 se | +0.2 se | +0.4 se |
| event GAE (critic) | −0.2 se | +0.1 se | +0.3 se |
| $cF$ one-step, $c = 1$ | +0.0002 (+5.1 se) | +0.0002 (+5.4 se) | +0.0002 (+5.9 se) |
| event return to life end, $\gamma$ 0.998 / $\gamma = 1$ | +0.9 / +0.9 se | −0.9 / −0.7 se | +1.1 / +1.0 se |

Sides 300 / 687 / 1000 alike: every event term within 2 se of 0 off-field; the gesture's $\Delta|\text{yaw}|$ is
−0.9 to −1.7° at +1, decayed to 0 by +10 (side 687: by +30) decisions.

- **The gesture does not last**: one σ of noise toward the off-field enemy turns the gun 1–1.6° toward it, and
  that offset is gone within 1–3 s; the policy's continuation brings the gun back (mean yaw toward the
  off-field nearest 0.007–0.045, M24). A consequence that vanishes in 1–3 s cannot change a later hit.
- **Horizon lever discarded (M6, limit value)**: at $\gamma = 1$, $\lambda = 1$ to the end of the life the credit
  is still within noise on every side and band.
- **Aim shaping**: $F$ does point the right way (+5 to +8 se), but at $c = 1$ its weight in $\hat A$ is
  $\approx 2 \times 10^{-4}$ per σ, invisible. Not a remedy proposal: $c$ 100 (568) dumped the reserve
  (`docs/decisions.md` 2026-12-06), and $F$ only pays the transient one-step gesture.
- **Empty reserve dilutes** (0.58–0.70 of off-field rows dry at side 500) but the armed rows carry no credit
  either: not the cause.
- Chain so far: a held turn toward an off-field enemy is valuable to a laid gun (M20b oracle: 18.8 vs 3.7 hits)
  → each decision's exploration noise only nudges the gun 1–1.6° and the policy undoes it within 1–3 s → no
  term of the return depends on the nudge → $\hat A$ uncorrelated with it → no bearing gradient reaches the
  panorama encoder (M24). Open link: does a *held* turn pay with the policy's own laying and trigger (if not,
  the null credit is right and the cause is downstream of turning). Throw-away probe, run in M26: `--oracle_turn_release 15` on the M20b worktree (`b38d906d` + true-pose patch), one tank in
  four, oracle yaw only while the nearest clear-view enemy is > 15° off the gun; analysis `turn_hold.py`
  (placebo on `save_48_side500_sto`: 8 of 9 metrics within 2 se, `hits_late` −2.1 se).

## M26 — does a held turn pay under the policy's own laying and trigger (2026-12-12 10:59–11:13)

« Diagnostic jetable, pas un remède. » Launch authorised (G7, « Lancer »). Throw-away probe on the M20b worktree
(`b38d906d` + true-pose patch) with `--oracle_turn_release 15`: `--oracle --oracle_clear_view --oracle_every 4
--oracle_offset {0,1} --oracle_policy_pitch --oracle_policy_fire --oracle_turn_release 15`, side 500, economy
10 / 2 / 30, sampled, 32 tanks, 16 episodes per offset. One tank in four has its yaw servoed toward the nearest
clear-view enemy while that enemy is > 15° off the gun; under 15° the policy keeps yaw, pitch, trigger and drive.
Known answer first (one episode, every tank turned, 30 s): nearest enemy within 15° on 0.650 of decisions
(policy 0.267, rule ≥ 0.6: met). Rule written before: hits per tank turned − policy ≥ + 2 se ⟹ the held turn
pays and the per-step credit is blind to a behaviour that lasts; within ± 2 se ⟹ the null credit is right and the
cause is downstream of turning. Analysis `turn_hold.py` (scratchpad), effect over 32 episodes, offsets
alternate tank parity.

| per tank | turned (256) | policy, same episodes (768) | effect (se) |
|---|---|---|---|
| nearest within 15° (share of decisions) | 0.577 | 0.256 | +0.321 (+16.4 se) |
| gun within 5° / 1° of a target < 150 m | 0.325 / 0.046 | 0.283 / 0.048 | +0.042 (+2.1 se) / −0.002 |
| shots | 24.5 | 19.1 | +5.5 (+3.1 se) |
| hits | **10.09** | 6.75 | **+3.34 (0.80, +4.2 se)** |
| hits from shots after 30 s | 0.85 | 0.48 | +0.37 (+1.3 se) |
| return | **3.37** | 1.65 | **+1.72 (0.45, +3.8 se)** |
| emptied | 0.56 | 0.59 | −0.03 (−0.8 se) |
| hit / shell | 0.411 | 0.354 | |

- Verdict by the rule: **the held turn pays** — +3.3 hits (+50 %) and +1.7 return per tank with the policy's
  own laying and trigger; the policy uses a target the turn brings in view (more shots, better hit / shell).
  The fine laying is unchanged (within 1° 0.046 vs 0.048): the gain is acquisition, not precision.
- **Chain with every link measured**: a sustained turn toward the off-field nearest is worth +1.7 return per
  tank (M26) → the policy does not sustain it: one decision's exploration noise turns the gun 1–1.6° toward
  the enemy and the policy's mean undoes it within 1–3 s (M25) → no return term depends on a single
  decision's noise, at any horizon including $\gamma = 1$ (M25) → the advantage has no bearing credit and the
  panorama encoder receives none (M24) → the panorama stays under what its pixels carry (M22). The value of
  turning is a property of a many-decision behaviour that per-decision Gaussian exploration around a mean
  that restores its sweep never visits: the policy gradient at this policy is ≈ 0 in that direction.
- Scope: one checkpoint, one seed, side 500, train rules; the oracle reads true positions with a clear line
  (the panorama carries the side at 0.92 supervised, M22); 25 % of tanks turned, so the policy tanks of these
  episodes are not the all-policy ones. No remedy derived here (M6: formulation changes are the developer's,
  G3, each with its removal test).

## M27 — one general root cause? Laid gun with the policy's trigger (2026-12-12 11:24–11:50)

Asked by the developer: « il n'y a pas du coup une root cause plus générale qui expliquerait tout ? ». Candidate
trunk (hypothesis): only what one decision produces by itself is credited; what must be held over many decisions
(turn, laying, hence a kept shell's worth, hence the dump) gets ≈ 0. Free reading first: in view, armed,
$|\text{yaw}|$ 0–15°, sides 500 / 687, the yaw noise credit ($\hat A$, GAE, $G_{0.998}$) is within 2.1 se of 0
(n 1.2–3.1 k per cell); the gesture's effect is not measurable near 0° with $\Delta|\text{yaw}|$ ⟹ compatible,
not discriminating. Launch authorised (G7, « Lancer »): `--oracle --oracle_clear_view --oracle_every 4
--oracle_offset {0,1} --oracle_policy_fire` on the M26 throw-away binary, side 500, 10 / 2 / 30, sampled,
32 tanks, 16 episodes per offset; one tank in four has yaw and pitch servoed on the nearest clear-view enemy,
the policy keeps trigger and drive. Rule written before: hits ≥ + 2 se and emptied down ≥ 2 se ⟹ the dump is
downstream of laying (trunk supported); emptied within ± 2 se ⟹ the trigger has its own cause.

Known answer: the criterion written before (gun < 1° of a target < 150 m on ≥ 0.5 of all decisions) failed at
0.21 and the launch stopped; the criterion was miscalibrated, not the oracle: the validated M20b oracle scores
0.035 on it (targets < 150 m exist on 0.09–0.31 of decisions). Conditional on a target < 150 m: laid 0.57,
M20b oracle 0.38, M20b policy 0.11 ⟹ corrected criterion « ≥ 0.38 » met; relaunch authorised by the developer
(G7, « Lancer »). Lesson: a known-answer threshold is calibrated on the validated instrument before it is
written.

| per tank | laid (256) | policy, same episodes (768) | effect (se) |
|---|---|---|---|
| gun < 1° of a target < 150 m (share of decisions) | 0.203 | 0.040 | +0.163 (+14.8 se) |
| shots | 40.4 | 14.7 | +25.7 (+19.1 se) |
| hits | **21.6** | 5.2 | **+16.5 (0.70, +23.6 se)** |
| hits from shots after 30 s | 2.26 | 0.16 | +2.10 (+6.0 se) |
| return | **8.36** | 0.48 | **+7.88 (+21.9 se)** |
| emptied | 0.367 | 0.444 | **−0.077 (0.043, −1.8 se)** |
| life (s) | 59.3 | 37.3 | +21.9 (+4.0 se) |

Shots by angle of the best target at fire, share / hit per shell: laid < 1° 0.40 / 0.79, 1–5° 0.38, ≥ 5° or none
**0.23 / 0.055**; policy 0.14 / 0.62, 0.60, **0.26 / 0.055**.

- Verdict by the rule: **no single trunk** — emptied −1.8 se (within 2 se). Laying held pays enormously (+16.5
  hits, ×4; +7.9 return), so acquisition (M26) and laying are both multi-decision behaviours the policy does not
  produce and that pay when held, but the dump is not removed by them: with a laid gun the policy's trigger
  still spends 0.23 of its shots off axis at 0.055 hit / shell, the same share as the policy tanks (0.26). The
  waste-shot component of the trigger (M18: leak of a closed trigger, 0.46–0.49, plus 0.33 confident and
  unexplained) is independent of the gun.
- Limit: the policy is not retrained; its trigger was learned under poor laying, so « the trigger's threshold
  would move if laying were learned » is not tested here; what is measured is that the off-axis share does not
  depend on the gun at inference.
- One checkpoint, one seed, side 500, train rules; oracle reads true positions with a clear line.

## M28 — P2 laying: credit, servo and fine-error reading near the target (2026-12-12 12:13–12:26)

Plan `2026-12-12_agent-problems-root-causes.md` step 1. Launch authorised (G7, « Lancer »): `build/arenai_agent/arenai_agent_probe`
at `46d69342` (no inference diff vs `b38d906d`), side 500, economy 10 / 2 / 30, sampled, 32 tanks, 32 episodes,
`--features` (384 = 128 head inputs + 256 main-view encoding); export `save_48_side500_sto_feat`, 12 min, GPU free.
Free readings first on `save_48_side500_sto` (8 ep.) and `save_48_side687_sto_b` (24 ep.).

Instruments: `laying_signed_credit.py` (new; signed gesture $s_k = -\mathrm{sign}(\text{yaw}_t)\,\mathrm{wrap}(\text{yaw}_{t+k} - \text{yaw}_t)$,
slope on $z$, the yaw noise in σ signed toward the nearest; known answer 5–30°, < 100 m, armed: $s_1$ +0.93°/σ,
+10.2 se); `servo_near_target.py --cubic` (new flag: joystick $= a^3$; the linear reading overstates 571's gain ×2;
slope check on the laid oracle tanks of `save_48_side500_sto_laid_o0`: 0.29 vs the oracle's 0.30, R² low because
the oracle lays on the nearest *clear-view* enemy, the column is the nearest living one); `fine_error_readout.py`.

(a) Signed credit, side 500, 32 episodes, armed, slope per σ of yaw noise:

| arc, band | n | $s_1$ (°) | $s_{10}$ (°) | $\hat A$ | $G_{0.998}$ | $G_1$ |
|---|---|---|---|---|---|---|
| 0–5°, 0–60 m | 5 957 | +0.28 (+1.2 se) | −0.11 (−0.2 se) | +1.1 se | −0.2 se | −0.4 se |
| 0–5°, 60–100 m | 11 882 | +0.28 (+1.8 se) | −0.09 (−0.2 se) | +0.3 se | +0.9 se | +1.0 se |
| 0–5°, 100–150 m | 3 836 | +0.66 (+3.1 se) | +0.82 (+1.2 se) | +0.5 se | −1.2 se | −1.8 se |
| 5–15°, 60–100 m | 4 719 | +0.86 (+6.5 se) | −0.27 (−0.5 se) | +0.1 se | −1.0 se | −1.3 se |

Side 687 (24 ep.): 0–5° at 60–100 / 100–150 m $s_1$ +0.86 (+5.5 se) / +0.85 (+4.8 se), $s_{10}$ within 1.2 se,
every credit term within 1.3 se. Near the target the policy's σ is small (median 0.04–0.08 at 0–5° vs 0.20 at
5–15°) and the cube shrinks it further: commanded joystick 0.5–0.9° per σ (1.1–1.6° linear).

(b) Servo through the cube, side 500, 32 episodes (570 s36 linear in brackets, `save_36_far_cause.md` §7):

| band | yaw gain | yaw R² | yaw sign flips | median \|yaw\| | pitch gain | pitch R² | median \|pitch + drop\| |
|---|---|---|---|---|---|---|---|
| 0–60 m | 0.87 (1.44) | 0.23 (0.18) | 0.37 (0.43) | 1.73° (1.68°) | 0.04 (0.98) | 0.06 (0.25) | 1.53° |
| 60–100 m | 0.71 (1.33) | 0.14 (0.16) | 0.37 (0.41) | 1.80° (1.57°) | 0.05 (0.99) | 0.08 (0.26) | 0.97° |
| 100–150 m | 0.67 (0.59) | 0.09 (0.04) | 0.33 (0.34) | 1.80° (1.73°) | 0.05 (0.95) | 0.06 (0.22) | 1.12° |

(c) Fine-error readout, side 500, n 8 000 per band (570 s36 head inputs 1.48–1.57°):

| band | yaw sd | head inputs RMSE (R²) | main-view RMSE (R²) | camera-frame yaw, head | corr(μ, decoded) / corr(μ, true) |
|---|---|---|---|---|---|
| 0–60 m | 2.03° | 1.59° (0.39) | 1.59° (0.39) | | −0.59 / −0.36 |
| 60–100 m | 2.13° | 1.62° (0.42) | 1.59° (0.44) | 1.25° (0.43) | −0.49 / −0.31 |
| 100–150 m | 2.17° | **1.82° (0.30)** | 1.71° (0.38) | 1.60° (0.25) | −0.53 / −0.30 |

Controls met: μ from head inputs R² 1.000, shuffled R² 0.00, label aligned within a decision (0.08 / 0.43 / 0.00).

- Verdict by the rules written in the plan: **reading at the head ruled out** (main-view encoding not better than
  the head inputs: 1.59–1.71° vs 1.59–1.82°); **over-correcting servo ruled out** (gain through the cube 0.67–0.87,
  not ≫ 1 — the 570 swing is gone, as `b38d906d` intended); **perception: the fine yaw error is not in the
  encoder** (1.82° ≥ 1.2° at 100–150 m) — the gun sits at the error it can read (median |yaw| 1.73–1.80°
  ≈ readout RMSE 1.59–1.82°), and the command follows what is read (corr −0.49…−0.59 vs −0.30…−0.36 with the truth).
- **C1 pattern extends to P2**: near the target a single decision's yaw noise moves the gun 0.3–0.9° toward it,
  gone by +10 decisions, and no credit term ($\hat A$, GAE, $G_{0.998}$, $G_1$) is beyond 1.8 se at 0–5° on either
  side ⟹ the objective gives the encoder no fine-bearing signal either. With 570 §9 (the same encoder trained
  supervised reads 0.88° from scratch), the chain is: no credit for a fine gesture ⟹ encoder not shaped below
  ≈ 1.6° ⟹ laying error ≈ 1.6–1.8° ⟹ laid share 0.04.
- New fact: **the pitch command ignores the error** (gain 0.01–0.05, R² ≤ 0.08; 570 linear 0.95–0.99, R² 0.22–0.26)
  while the pitch error is readable as well as yaw (head 1.04–1.20° at 60–150 m). Not explained; not in the step's
  rule. Lead only.
- Camera parallax ruled out for the pitch lead (2026-12-12, `save_48_side500_sto_feat`, ad hoc scratch script, < 5 s):
  with the error taken in the camera frame (camera (0, 4, −20) in the gun frame, axis crossing the gun's at 100 m;
  camera − gun offset −1.6 / −0.7 / −0.1° at 0–60 / 60–100 / 100–150 m) the pitch command through the cube stays
  flat — gain 0.05–0.08, R² 0.06–0.10 vs 0.06–0.08 in the gun frame (570 s36 R² 0.22–0.26); at 100–150 m both frames
  coincide and the command is still flat.
- Scope: one checkpoint, one seed, side 500 (687 for the free reading), train rules, sampled; credit nulls bound
  the slope within ≈ 2 se, not a proof of 0.

## M29 — why the pitch command ignores the error (2026-12-12, existing exports, nothing launched)

Asked by the developer: « investiguons la cause du tangage ». Scratch scripts (`pitch_cause.py`, `pitch_response.py`,
< 3 s each) on `save_48_side500_sto_feat` (571, cubic response) and `570 save_36_side500_ep8_feat` (linear, the
reference: 571 differs from 570 by `b38d906d` only). Error $e$ = pitch + drop, armed, $|\text{yaw}| < 5°$. Code fact:
the gun is stabilised (`GunLaying`, `arenai_model/src/tank/parts/gun_laying.cpp`): the elevation set point is held
in the world frame, the joystick moves it by $j \cdot 7.2°$ per decision, $j = a^3$ in 571, $a$ in 570.

| | 571 s48 (cubic) | 570 s36 (linear) |
|---|---|---|
| mean pitch command toward the target, \|e\| 0–1 / 1–2 / 2–5 / 5–10° (°/decision) | 0.03 / 0.07 / 0.16 / 0.09 | 0.27 / 1.25 / 2.46 / 2.23 |
| median \|tanh μ_y\| near the target | 0.15–0.20 | 0.37–0.57 |
| median σ_y, \|e\| < 5° | 0.04–0.09 | 0.06–0.09 |
| gun moved by one σ of pitch noise toward the target, +1 decision (°/σ) | +0.003…+0.06 (≤ 2.4 se) | +0.16…+0.32 (2.7–3.8 se) |
| credit of that noise ($\hat A$, $G_{0.998}$) | within 1.8 se of 0 | within 1.2 se of 0 |
| median \|e\| at 0–60 / 60–100 / 100–150 m | 1.53 / 0.97 / 1.12° | 1.48 / 1.17 / 1.25° |

Stake (571 shots with $|\text{yaw}| < 1°$ at fire, hit / shell by \|e\| 0–0.5 / 0.5–1 / 1–2 / 2–3°): 60–100 m 0.79 / 0.75 /
0.64 / 0.25, 100–150 m 0.72 / 0.55 / 0.14 / 0.06; \|e\| > 1° on 0.49–0.66 of the armed decisions near the target.
Across 571 saves the pitch gain through the cube is low from the start (s10 0.10–0.21, s19 0.14–0.17, s24 0.04–0.14,
s32 0.09–0.18, s48 0.04–0.05; 570 linear 0.95–0.99).

- **571 does not lay the gun in pitch at all**: at every error size up to 30° its mean command moves the set point
  ≤ 0.16° per decision (570: 1.3–2.5°); the stabiliser holds the elevation, the error is what the terrain gives.
- **Mechanism (cubic dead zone)**: $\partial j / \partial a = 3a^2$; at $|a| \approx 0.17$ it is 0.09 vs 1 for the linear
  response, so one σ of noise moves the gun 0.03° (measured 0.003–0.06°) instead of 0.2–0.3°. As the entropy target
  shrinks σ from its initial 0.3, the cube's gesture falls as $\sigma^3$ around $\mu \approx 0$ (×216 from 0.3 to 0.05)
  against $\sigma$ (×6) for the linear response: a pitch gesture with no consequence gets no credit, so the mean
  never leaves the dead zone. Yaw escapes partly (full scale 18° vs 7.2°, larger means at coarse bearings).
- Pitch credit is null in 570 too, so the per-decision credit does not discriminate; what differs between the runs is
  the actuation the noise produces (×5–10) and the mean command (×10–15). Causality between the cube and the learned
  flat mean is not isolated: it rests on the single-variable 570 → 571 change and the mechanics above.
- Stake real: pitch errors above 1° cost hits at 100–150 m (0.72 → 0.14). Not measured: the share of the laying
  deficit (P2) due to pitch vs yaw. Exports are one frame late (view lag); with a gun that barely moves the lag is
  negligible here.
- **Removal test of « pitch response back to linear » (M6), 2026-12-12**: at the limit value (linear, 570 s36) the flat
  command is gone (1.25–2.46° per decision at 1–5°) but the pitch error is not lower (median 1.17–1.25° vs 571
  0.97–1.12° at 60–150 m); in both runs the error ≈ the head reading of the pitch error (570 1.11–1.19°, 571
  1.04–1.20°) ⟹ **discarded lever for the laying error**: the cubic dead zone explains the flat command, not the
  error, which sits at the perception bound of M28 (C1 trunk). A remedy has to act on the fine-bearing credit /
  perception, common to yaw and pitch.


## M30 — P3 trigger waste: leak vs confident, and what the confident fire sees (2026-12-12, existing exports, nothing launched)

Plan `2026-12-12_agent-problems-root-causes.md` step 2. Scratch scripts `p3a.py`, `p3b.py` (< 2 s each). Off-axis shot
= no living enemy within 5° of the gun at fire (`best_angle` ≥ 5°: the export always names a best target, no sentinel).

(a) Off-axis shots per tank, sampled vs deterministic probe at equal rules (32 tanks, side 500 / 1000): whole episode
5.41 vs 3.83 / 5.70 vs 4.94 (opening 0–10 s: 2.56 vs 1.54 / 3.49 vs 1.90) ⟹ sampling adds 0.29 / 0.13 of the
off-axis shots (0.40 / 0.46 in the opening); the rest is fired at `p_fire` > 0.5. The game match export samples
`best_angle` once per second, not at fire (game 0–10 s side 500: 3.11 per tank, share 0.32): not comparable shot by
shot, same order.

(b) Rule written before the reading: a scene class ≥ 0.5 of the confident off-axis fires (`p_fire` ≥ 0.5) ⟹ its
cause candidate; « nothing » ≥ 0.5 ⟹ trigger not driven by the scene, then reserve and time. Classes in order:
wreck within 5° / an enemy within 5° in the 3 previous decisions / best enemy 5–10° / 10–20° / nothing.

| class (share) | confident 500 | confident 687 | det. 500 | leak (p < 0.2) 500 | base: armed off-axis not fired, 500 / 687 |
|---|---|---|---|---|---|
| wreck on axis | **0.25** | 0.12 | 0.22 | 0.15 | 0.13 / 0.07 |
| aligned ≤ 3 decisions ago | 0.16 | 0.14 | 0.15 | 0.14 | 0.14 / 0.15 |
| near miss 5–10° | 0.15 | **0.20** | 0.11 | 0.14 | 0.11 / 0.11 |
| 10–20° | 0.13 | 0.13 | 0.10 | 0.19 | 0.19 / 0.19 |
| nothing (≥ 20°, no wreck) | 0.30 | 0.41 | 0.42 | 0.38 | 0.43 / 0.48 |

n confident 1 912 / 1 234 (1.87 / 1.61 per tank), deterministic 854. Nearest enemy at the confident fires: median
80–99 m at $|\text{yaw}|$ 84–92° (quartiles 69 / 112 / 139° in the « nothing » class); best target 14–15° off at 179–240 m.

- Verdict by the rule: **no branch met** — no scene class reaches 0.5 and « nothing » is 0.30–0.42. The scene
  composition of confident waste is close to the base rate of armed off-axis decisions; enriched only for wrecks
  (×1.7–1.9, 0.12–0.25 of it) and near misses (×1.4–1.8). Recent alignment (« target just left ») is not enriched.
- Descriptive, outside the rule: confident fire at nothing is **time-locked to the opening** — share of armed
  « nothing » decisions with `p_fire` ≥ 0.5: 0.040–0.053 at steps 10–100 vs 0.000–0.011 after step 600 at equal
  nearest-enemy distance (0–250 m bands), 0.040 vs 0.002 at equal living-tank count (17–24, side 500; 687 0.025 vs
  0.005); flat in the reserve (0.026–0.031 across reserve 1–3 … 10–30 shells, side 500). Neither proximity nor
  crowding nor the reserve carries it; time since the episode start does.
- Candidates for the time lock, not measured: transient of the liquid network's recurrent state after its reset;
  an input that tracks episode time (own health, ammunition history); a learned « fire early » prior matching the
  front-loaded reward (M4: 0.52–0.63 of the positive reward before 10 s). Discriminating evaluator: a probe that
  warms the recurrent state up (k decisions without fire before the episode starts counting) — launch ⟹ G7.

## M31 — is the opening's confident fire at nothing a recurrent-state transient? (2026-12-12 12:51–13:04)

Launch authorised (G7, « Lancer »). New probe option `--reset_hidden_at <step>` (re-draws every tank's actor, shadow
and critic recurrent state at that step, as at an episode start), `build/arenai_agent/arenai_agent_probe` at
`086c4e83` + that option (inference diff vs `b38d906d`: none, `panorama_gradients.cpp` only). Known answer first
(1 episode, reset at step 400): mean |Δ critic value| at step 400 = 6.8 × its neighbours (rule ≥ 3: met; μ canon_x
1.4 ×). Then side 500, economy 10 / 2 / 30, sampled, 32 tanks, 32 episodes, reset at step 400 (40 s); export
`save_48_side500_sto_reset400`, reference `save_48_side500_sto_feat` (same setup, no reset).

Rule written before: share of armed « nothing » decisions (no enemy within 20°, no wreck within 5°, no enemy within 5°
in the 3 previous decisions) with `p_fire` ≥ 0.5 at steps 400–500 ≥ 0.03 ⟹ the opening's fire comes from the
recurrent state; ≤ 0.016 ⟹ it does not; between ⟹ partial.

| steps | reference (se over episodes, n) | reset at 400 |
|---|---|---|
| 10–110 (opening) | 0.045 (0.007, 9 120) | 0.039 (0.006, 10 441) |
| 300–400 | 0.013 (0.006) | 0.009 (0.014) |
| **400–500** | 0.010 (0.007, 2 933) | **0.007** (0.003, 3 421) |
| 500–600 | 0.002 | 0.006 |
| all off-axis armed, `p_fire` ≥ 0.5, 400–500 | 0.019 (0.005) | 0.015 (0.005) |

- Verdict by the rule: **not the recurrent state** — 0.007 ≤ 0.016 after a reset that moves the critic value 6.8 ×;
  the opening rate of the same run is reproduced (0.039). The time lock of M30 comes from what the agent observes in
  the opening (an input tracking episode time, or opening-specific scene features beyond enemy distance and living
  count) or from a learned prior on them. Candidates left, not measured: own health / damage, ammunition history in
  the sensors, the panorama of a fresh spawn (enemies spread around, none dead).
- Own damage ruled out (same day, existing exports, proxy = steps with a negative reward so far): never-hit tanks fire
  at nothing with `p_fire` ≥ 0.5 on 0.033–0.049 of armed « nothing » decisions at steps 10–110 and 0.003–0.008 after
  step 600, as tanks hit 1–2 or ≥ 3 times (sides 500 / 687, with and without the reset) ⟹ the time lock is not the
  life ratios. Left: fresh-spawn kinematics, fresh-spawn panorama — not pursued.
- Stake (side 500, per tank-episode): 20.3 shots, 4.87 off axis, 1.87 off axis at `p_fire` ≥ 0.5, 0.57 confident at
  nothing, **0.31 of them in the first 11 s** ⟹ ≈ 0.05 return per tank at the M15 individual worth (0.16 per withheld
  shell), against +1.7 for a held turn (M26) and +7.9 for a laid gun (M27). Investigation of the opening lock stopped
  there.


## M32 — P1 history: when did the turn loop form? (2026-12-12, existing exports + save_0 probe 13:10–13:11)

Plan step 3. `turn_credit_decomposition.py` on the sampled exports `save_10_side300`, `save_19_side500_truegeom`,
`save_24_side300`, `save_32_side500_truegeom`, `save_48_side300_sto`, `save_48_side500_sto_feat` (known answer 1 met
in sign everywhere, below the script's 5 se at s10 / s32: −3.9 / −4.5 se, run with `-O`), then a new export
`save_0_side300_sto` (G7 « Lancer »; side 300, sampled, 32 tanks, 8 episodes of 103–279 steps: the random policy
empties every reserve within ≈ 10–25 s; armed share 0.16; σ_R 1.0, critic untrained). Known answer at save_0 on dry
rows in view: $\Delta|\text{yaw}|_1$ −0.54°/σ (−5.6 se); armed in view −0.17 (−0.6 se, n 1 055).

Off-field nearest ($|\text{yaw}|$ 30–150°), 0–60 m, slope per σ of yaw noise toward it:

| save (index) | $\Delta|\text{yaw}|$ +1 | +10 | +30 | $\hat A$ armed | $G_{0.998}$ armed |
|---|---|---|---|---|---|
| 0 (random) | −0.69 (−7.0 se) | −1.03 (−3.2 se) | −0.53 (dry −0.60, −3.6 se) | +0.3 se | +0.1 se |
| 10 (280 k, side 300) | −1.10 | −1.24 (−2.5 se) | −0.96 (−1.1 se) | **+2.3 se** | +0.9 se |
| 19 (605 k, side 500) | −2.18 | −3.34 (−2.7 se) | −0.70 | +1.9 se | +0.8 se |
| 24 (≈ 710 k, side 300) | −0.85 | −0.56 (−1.1 se) | +0.82 | −1.3 se | −0.1 se |
| 32 (884 k, side 500) | −1.35 | −1.01 (−1.1 se) | +0.75 | −0.3 se | +1.2 se |
| 48 (1297 k, side 300 / 500) | −0.88 / −0.56 | −0.24 / +0.13 | +0.16 / −0.11 | +1.2 / +0.8 se | +1.7 / −0.8 se |

60–100 and 100–200 m alike: $|\hat A|$ and $|G|$ ≤ 2.2 se in every cell of every save (one cell of 30 beyond 2 se, s10).

- Rule written in the plan: « persistence at +10 and credit > 2 se at an early save, gone later ⟹ the loop formed
  during training; null at every save ⟹ present from the start ». **Split verdict**: the *undoing* formed during
  training — at save_0 and s10 / s19 the gesture still holds at +10 decisions (−1.0 to −3.3°, 2.5–3.2 se) and at
  save_0 at +30, from s24 (≈ 710 k) it is within noise at +10; the *credit* never existed — null at every informative
  save (s10 one cell at +2.3 se among 30, the multiple-comparison level), and at save_0 uninformative (no hits to
  credit). The missing bearing credit precedes the learned undoing: the undoing is a consequence (nothing paid a
  held gesture), not the origin of C1.
- Limits: different sides across saves (300 / 500), s19 / s32 exports on the true-pose build, few armed rows at s0
  and s10 off-field 100–200 m; one seed.

## M33 — removal test of a bearing-offset action (option B) for C1 (2026-12-12 13:25–13:53)

Asked by the developer: « Chercher le remède et on peut re-ouvrir l'action qui fixe le cap de visée » (re-opens the
refused absolute command of `docs/decisions.md` 2026-09-24; three failures 411/413, 421, 505: noise × π became a
73–80° set-point dispersion). Form discussed: option B, a continuous offset $o$ added to the stabilised world set
point, $\psi \leftarrow \psi + 180°\,o + 18°\,r^3$, the rate $r$ kept for fine laying; the developer rejected a
categorical sector choice (« c'est bullshit de faire du catégoriel alors qu'on est en continu »). Mechanism to remove:
off the field of view the return is a plateau in bearing ($\partial R/\partial\theta \approx 0$), so a 1–2° per-decision
gesture gets no credit; a one-decision jump of tens of degrees would leave the plateau.

Evaluator (G7 « Lancer »): probe options `--jump_every 30 --jump_deg {45, 0}` (`build/arenai_agent/arenai_agent_probe`,
master + these options; built before asking — a G7 slip, reported); one tank in four starts, with probability 1/30
per decision when its nearest enemy is 30–150° off the gun, a held full-rate turn of 45° or of the enemy's exact
bearing (the limit value), toward or away 50 / 50; the policy drives everything else. Side 500, economy 10 / 2 / 30,
sampled, 32 tanks, 32 episodes per arm; script `jump_credit.py`. Known answer (1 episode, then both arms): |yaw| at the
jump end −41 / −81° toward, +39 / +30° away (≥ 19 se).

Rule written before: event return to life end ($\gamma$ 0.998) toward − away > 2 se ⟹ a bearing decision of that size
is credited under the current policy, B stays a candidate; within noise at the exact bearing ⟹ discarded lever.

| arm (jumps, toward) | $G_{0.998}$ toward − away | $G_1$ | hits in the next 100 decisions | same, armed at start |
|---|---|---|---|---|
| 45° (1 776, 876) | +0.039 (+1.2 se) | +0.052 (+1.3 se) | +0.26 (+1.6 se) | +0.45 (+1.1 se) |
| exact bearing (1 797, 888; median 86°) | +0.051 (+1.2 se) | +0.059 (+1.1 se) | +0.26 (+1.1 se) | +0.66 (+1.6 se) |

After an exact-bearing jump toward, median |yaw| of the nearest: 5.6° at the jump end, 29° at +10 decisions, 45° at
+30, 55° at +50 (away: 119 → 108 → 85 → 75°); share of decisions with the gun within 5° of any target 0.35 → 0.30
→ 0.27 (away 0.12 → 0.24).

- Verdict by the rule: **discarded lever** — at the limit value (gun put on the nearest enemy in one move) the event
  return is not higher beyond noise; the policy leaves the enemy it was turned to within 1–3 s, as it undoes its own
  gestures (M25). A bearing action makes a turn one decision, but the policy's next decisions drive the gun away; the
  credit of the jump is then what the policy does with it, ≈ 0 here.
- Consistent with M26 (a *held* servo pays +1.7 return): what pays is holding, not reaching. The remaining question
  for C1 is why the policy leaves a target it faces (M30–M32: it keeps the gun on *some* target ≈ 0.3 of the time).
- Scope: current policy, trained without the action; one checkpoint, side 500, train rules.

## M34 — why the policy leaves a target it is put on (2026-12-12, existing exports, nothing launched)

Asked by the developer: « Chercher pourquoi ». Scratch scripts `leave.py`, `los_hold.py`, `credit_los.py` (< 5 s) on the
M33 exports and `save_48_side500_sto_feat`. Gun world yaw = `turret_yaw` + `chassis_heading` (degrees; corr with the
yaw command −0.73); line of sight = eye-to-eye segment to the nearest enemy clear of the terrain (`Ground`,
heightmap6, pivot 4.5 m + eye 1.5 m).

| situation, nearest < 150 m | n | still within 10° at +10 decisions | line of sight clear |
|---|---|---|---|
| policy's own fast turn (≥ 3 decisions > 10°) ending on its nearest | 450 | **0.72** (clear 0.76, blocked 0.17) | 0.94 |
| imposed exact jump onto the nearest (M33) | 613 | 0.37 (**clear 0.49, blocked 0.08**) | 0.72 |
| imposed, tank engaged on another target before / free before | 192 / 218 | 0.49 / 0.31 | |

After an imposed jump the gun does not go back to its pre-jump heading (within 10° at +10: 0.08–0.10): no memory of a
previous target. Policy alone, nearest faced (< 5°, < 150 m): still within 5° at +10 / +30 decisions 0.81 / 0.72.

- **The policy holds targets it can see and leaves hidden ones**: 0.28 of the imposed jumps put the gun on an enemy
  behind terrain, left 92 % of the time; its own turns end on visible enemies (0.94). With line of sight the imposed
  hold is 0.49 vs 0.76 for its own turns — a residual gap, unexplained.
- **M33 re-read by line of sight (post hoc, not the pre-written rule)**: jump toward − away, visible nearest: 45°
  $G_{0.998}$ +0.063 (+1.4 se), hits in 10 s +0.40 (+1.8 se); exact bearing +0.098 (**+1.9 se**), hits +0.47 (+1.7 se);
  blocked: +0.00 / −0.03 (≤ 1 se). The pre-written rule (all jumps) stays « discarded »; restricted to visible enemies
  the test is **undecided**, one third of the jumps having diluted it.
- **C1 is not a visibility artefact**: off-field nearest < 200 m, line of sight clear on 0.75; restricted to clear lines
  the per-decision turn credit stays null ($\hat A$ +1.2 se, $G_{0.998}$ −0.7 se armed; n 6 805), the gesture lasts a
  little longer ($\Delta|\text{yaw}|_{30}$ −1.35°, −2.2 se).

## M35 — option B removal test at the limit value, visible targets (2026-12-12 14:08–14:36)

Launch authorised (G7, « Lancer »): 64 more episodes, `--jump_every 30 --jump_deg 0` (export
`save_48_side500_sto_jump0_b`), same setup as M33. Rule written before the launch (after M34): on jumps whose nearest
enemy has a clear line of sight at the jump start, the 32 M33 episodes + the 64 new ones, event return ($\gamma$ 0.998)
toward − away > 2 se ⟹ B stays a candidate; within ± 2 se ⟹ discarded.

| jumps (96 episodes unless stated) | n | $G_{0.998}$ toward − away | $G_1$ | hits in the next 100 decisions |
|---|---|---|---|---|
| **visible nearest (rule)** | 3 299 | **+0.073 (+2.9 se)** | +0.084 (+2.7 se) | +0.36 (+2.7 se) |
| visible, new 64 episodes alone | 2 102 | +0.060 (+2.1 se) | +0.063 (+1.9 se) | +0.29 (+2.1 se) |
| visible, < 150 m | 2 438 | +0.099 (+2.7 se) | +0.111 (+2.5 se) | +0.50 (+2.8 se) |
| hidden nearest | 1 539 | −0.008 (−0.3 se) | −0.016 | −0.04 |
| all jumps | 4 838 | +0.046 (+2.2 se) | +0.051 (+2.0 se) | +0.22 (+2.0 se) |

- Verdict by the rule: **B passes at the limit value** — a one-decision jump onto a visible enemy's bearing is worth
  +0.07 scaled return (+0.36 hits within 10 s) over the same jump away, under the current policy; the new episodes
  alone replicate the sign at +2.1 se. The M33 « discarded » verdict (all jumps, 32 episodes) is superseded: it was
  diluted by jumps onto hidden enemies (worth 0) and under-powered.
- Not done: the removal test at a proposed value (45° arm: visible +0.063, +1.4 se on 32 episodes — undecided);
  the jitter risk of B (offset noise 180°·σ_o each decision, the 505 failure) is not measurable at inference — a G4 /
  G3 matter.
- Size: a per-decision yaw-noise gesture (1–2°) gets 0 credit (M25, M34); a jump of the enemy's bearing gets +0.07,
  i.e. B turns the plateau into a credited decision. One checkpoint, one seed, side 500, train rules.

## M36 — option B removal test at the proposed value (45°), visible targets (2026-12-12 14:41–15:09)

Launch authorised (G7, « Bras 45° (64 ép.) »): `--jump_every 30 --jump_deg 45`, 64 episodes (export
`save_48_side500_sto_jump45_b`) + the 32 of M33; same rule as M35 (visible nearest at the jump start, toward − away
> 2 se).

| jumps of 45° (96 episodes unless stated) | n | $G_{0.998}$ toward − away | hits in 10 s |
|---|---|---|---|
| **visible nearest (rule)** | 3 867 | **+0.029 (+1.2 se)** | +0.17 (+1.3 se) |
| visible, new 64 episodes alone | 2 677 | +0.014 (+0.5 se) | +0.07 (+0.4 se) |
| visible, < 150 m | 3 123 | +0.034 (+0.9 se) | +0.21 (+1.0 se) |
| hidden nearest | 1 803 | −0.009 (−0.7 se) | −0.05 |

- Verdict by the rule: **not met at the proposed value**. With M35: a jump is credited when it lands the gun on a
  visible enemy (exact bearing, +0.073, +2.9 se); a 45° jump toward an enemy 30–150° off (median 86°) mostly leaves it
  out of view and is worth ≈ 0. The plateau is not removed by B's mechanism, it is moved: the offset space is flat
  wherever the jump does not reach the field of view.
- By `docs/rl_method.md` M6 (limit passed, proposed value failed) **B is a discarded lever**, readings: limit +2.9 se,
  45° +1.2 se. Only the developer re-opens it. What remains measured: what pays is putting a *visible* enemy in view
  and holding it; partial progress toward it is not credited by the event return, for the rate command or for B.

## M37 — aim shaping weight $c$ against turn credit and fire credit (2026-12-12, existing export, < 10 s)

Asked by the developer: « Nouvelle piste C1 ». Levers on record: coloured AR(1) noise removed (2026-11-21, « never
propose again »), oracle training refused, privileged critic refused, panorama mask supervision refused, separate aim
credit refused, per-head credit removed, horizon discarded (M25), bearing action B discarded (M36). Open: the weight
$c$ of the knee aim potential, set to 1 by the developer on 2026-12-06 (« je suis sûr qu'il faut juste mettre c = un,
et pas cent ») after 568 ($c$ 100: $cF$ 0.86–0.90 of Var($\hat A$), reserve dumped, but « finds targets more », armed
< 5° 0.34 vs 0.15 at side 1000).

Credit replay on `save_48_side500_sto_feat` (571, $c$ 1 at training): $\hat A_c = \mathrm{norm}(\mathrm{GAE} + cF/\sigma_R)$
rebuilt offline (`turn_credit_decomposition.load`); turn credit = slope of $\hat A_c$ on the yaw noise toward the
off-field nearest (30–150°, < 200 m, armed); fire credit = slope of $\hat A_c$ on $u$ = fire − `p_fire` (the Bernoulli
score), armed, gun < 2° / ≥ 10° off every target.

| $c$ | Var share of $cF$ | turn credit off-field (↑ mieux) | fire credit aligned < 2° (↑ mieux) | fire credit off axis ≥ 10° (↓ mieux) |
|---|---|---|---|---|
| 1 | 0.001 | +0.003 (+0.6 se) | **+0.143 (+2.5 se)** | −0.006 (−0.3 se) |
| 3 | 0.005 | +0.004 (+0.9 se) | +0.143 (+2.5 se) | −0.005 |
| 10 | 0.056 | +0.009 (+1.8 se) | +0.140 (+2.5 se) | −0.000 |
| 30 | 0.342 | +0.018 (+4.1 se) | +0.120 (+2.3 se) | +0.011 (+0.5 se) |
| 100 | 0.837 | **+0.026 (+8.8 se)** | +0.064 (+1.6 se) | +0.022 (+1.0 se) |

- At the run's $c$ 1 the shaping is invisible in $\hat A$ (0.1 % of the variance): the turn gets no credit from any
  source. The turn credit grows with $c$ and the aligned-fire credit decays only once $cF$ takes a large share of the
  normalised advantage: $c$ 30 keeps 0.84 of it with the turn credit at +4.1 se; $c$ 100 halves it and makes off-axis
  fire drift positive — the 568 mechanism.
- Status by `docs/rl_method.md` M6: moving $c$ makes the symptom move; whether a non-policy-invariant potential at a
  tuned weight is a remedy or a patch is the developer's call (the 2026-12-06 decision binds; this table is the new
  evidence). Offline replay at fixed policy only; what a training at $c$ 10–30 does is a G4 question.

## M38 — calibrating $c$ on the measured value of a turn (2026-12-12, existing exports, < 10 s)

The developer on the G4 proposal ($c$ 30): « c'est du pifometre non ? ». Calibration: on M35's visible-target jumps
(96 episodes) the potential rises by $\Delta P$ = +0.081 toward vs −0.017 away (difference 0.098) while the event
return rises by 0.073 ± 0.025 σ_R. The weight at which the shaping pays a turn exactly its measured worth:
$c^\ast = \Delta G\,\sigma_R / \Delta P$ = **2.3** (0.7–3.8 at ± 2 se).

- $c$ 10–30 pays a turn 4–13 × its measured worth (568's $c$ 100: ≈ 40 ×) — the proposal was indeed a tuned
  coefficient, a patch by M6; not launched.
- At the calibrated $c$ ≈ 2–3 the per-decision turn credit stays within noise (+0.9 se, M37): a one-σ gesture is worth
  ≈ 0.073 × (1.5° / 86°) ≈ 0.001 σ_R against an advantage of unit sd. **C1 is a signal-to-noise problem of the
  per-decision estimator, not a missing or biased value**: the worth of turning exists (M26, M35) but each gesture's
  share of it is ~10⁻³ of the advantage's noise.

## M39 — can a better baseline reduce the variance that hides the turn? (2026-12-12, existing export, < 10 s)

Asked by the developer: « Piste variance ». Levers on record for credit: separate aim credit removed (2026-11-22) and
refused on Φ (11-24), aim gradient through Q(s,a) / SVG refused (11-24). Evaluator: the unbiased control variates
available — a state baseline (least squares of $\hat A$ on distance, |yaw|, best angle / distance, reserve, critic
value, `p_fire`, `p_zoom`, step, wreck angle and their squares) and action-dependent terms of the *other* heads
(fire score $u$, its interactions, pitch noise $z_y$) — subtracted from $\hat A$; turn credit re-read on the
off-field armed rows of `save_48_side500_sto_feat` (n 92 130).

| advantage | variance removed | turn credit off-field (↑ mieux) |
|---|---|---|
| $\hat A$ (run, $c$ 1) | — | +0.0031 (+0.6 se) |
| − state fit | 0.040 | +0.0030 (+0.6 se) |
| − other heads' noise (action-dependent baseline) | 0.000 | +0.0030 (+0.6 se) |
| − both | 0.040 | +0.0030 (+0.6 se) |

Where the variance is: 9 % of the rows (an event reward of the tank within the next 10 decisions) carry 66 % of
Var($\hat A$) — own hits / kills 41 %, damage received 16 %, both 9 %; the other 91 % of rows 34 %.

- **No baseline remedy**: the critic already captures what the state predicts (4 % left), the other heads' noise
  explains nothing; the variance is the tank's own future events, which no baseline of the decision's state can
  subtract. With M38: a one-σ turn is worth ≈ 0.001 σ_R; the event noise is ≈ 1 σ_R; this ratio is fixed by the
  game's reward, not by the estimator's baseline.

## M40 — where the bearing information is lost: panorama columns vs actor head (2026-12-12, existing exports, < 1 min)

The developer on the re-openable levers (separate Φ credit, AR(1) noise, oracle imitation): « ça a l'air nul, faut
trouver mieux ». Readings, out-of-fold ridge by tank-episode, target = side of the nearest enemy 30–150° off, < 200 m:

| features | 570 s0 (init) | 570 s36 | 571 s48 |
|---|---|---|---|
| majority class | 0.509 | 0.529 | 0.555 |
| actor head inputs (liquid output, 128) | 0.478 | 0.585 | 0.555 |
| main-view encoding (256) | 0.480 | 0.542 | 0.554 |
| panorama encoding, free readout (4 channels × 64 columns) | | 0.599 | (not exported) |
| panorama encoding, **shared readout** $\sum_k (\sin\beta_k, \cos\beta_k)\,h_k$, 8 parameters | | **0.641** | |

$h_k \in \mathbb{R}^4$ = panorama features of column $k$, $\beta_k$ its bearing. In view (5–30°) the shared readout is at
chance (0.494; free 0.641).

- The side of an off-field enemy is **not in the actor's head inputs**, neither at initialisation nor after training
  (571: = majority); the policy's mean turn sign agrees with the side 0.503. It is in the panorama columns, and a
  readout with weights **shared across bearings** (8 parameters) reads it better than a free one (256).
- Consequence for C1: the head cannot turn toward what it does not receive; the dense liquid input layer must learn
  the column → turn-sign map separately for every column, each with its own (null, M25) credit. A bearing-shared
  pathway would learn one map where credit exists and apply it at every bearing. Lead only — no training, one save.
- Lead withdrawn the same day: a bearing-shared sin / cos readout added to $\mu$ canon_x was judged a patch by the
  developer (« c'est encore un coup de pansement à la con ») — a hand-designed path that compensates the missing credit.
  The measurement stands: the off-field side is in the panorama columns and not in the head inputs.


## M41 — root cause of C1: a stationary point of the per-decision gradient (2026-12-12, existing exports)

Mean yaw command toward the nearest (< 150 m, °/decision, response applied) by |yaw| band
0–5 / 5–10 / 10–15 / 15–20 / 20–25 / 25–30 / 30–40 / 40–60 / 60–90 / 90–150°:
571 s10 0.71 / 1.67 / 1.29 / 1.32 / 1.47 / 1.16 / 0.50 / 0.34 / 0.36 / 0.17; s24 0.09 / 0.91 / 1.39 / 0.84 / 0.96 / 0.67 /
0.68 / 0.63 / 0.36 / 0.26; s48 0.55 / 2.72 / 2.22 / 1.00 / 0.74 / 0.89 / 0.24 / 0.15 / 0.10 / 0.11; 570 s36 0.09 beyond 30°.
Zoom engaged on every decision from s10 (`p_zoom` > 0.5 on 100 % of decisions, with or without a target): main field
± 22.5°. Nearest < 150 m: in the zoomed field 0.34–0.36, at 22.5–39.6° 0.06–0.07, beyond 39.6° 0.58–0.59.
Panorama cameras are attached to the canon (`panorama_camera.cpp`): column = gun-relative bearing.

- **Root cause**: under the policy, $Q^\pi(s, a)$ is flat in the yaw action whenever the nearest enemy is outside
  the field: reaching the field takes $(|\theta| - 22.5°)/18°$ coordinated decisions and no one-decision deviation
  changes any later event (M25: null at every horizon; M35–M36: only a jump that lands the enemy in the field is worth
  anything; M39: no baseline changes this). Hence $\partial J/\partial \mu_{yaw} = \mathbb{E}[(Q^\pi - V^\pi)\,\partial \log\pi/\partial\mu] = 0$
  there: « ignore the off-field enemy » is a stationary point of the per-decision policy gradient. The turning front
  stalls at the field edge from s10 (formed by 280 k, never advanced), and the only input that sees the 58 % of
  enemies beyond 40° — the panorama — never receives a gradient (M24) and is not wired to the head (M40). The
  undoing of gestures (M25, M32) is a consequence. Global improvement exists: a held turn +1.7 return (M26).
- **Correction of M36**: the 45° arm tested a fixed partial jump, not the estimator of option B (a Gaussian offset
  of sd $180°\,\sigma_o$ whose samples that land the enemy in the field carry the +0.073 of M35). The M6 verdict on B
  rests on the wrong evaluator; B is undecided, not discarded.

## M42 — option B explored as in training: Gaussian jumps (2026-12-12 15:58–16:24)

Launch authorised (G7, « Lancer »): probe option `--jump_sd` (new; signed jump ~ N(0, sd), toward the nearest > 0,
capped 180°), `--jump_every 30 --jump_sd 60`, side 500, 10 / 2 / 30, sampled, 32 tanks, 64 episodes, export
`save_48_side500_sto_jumpsd60`; `final-check` green first. Known answer (1 episode): toward −34° (−6.3 se), away +37°
(+3.5 se, n 9), then on the full run −34° / +33° (≥ 44 se). Script `jump_credit.py --visible` (replays M34's +1.9 se
on `save_48_side500_sto_jump0`).

Rule written before the launch: on jumps with a visible nearest, slope of $G_{0.998}$ on the signed jump > 2 se ⟹ B has
a policy gradient at that exploration width; within ± 2 se ⟹ none.

| visible-nearest jumps (n 2 395) | value |
|---|---|
| slope of $G_{0.998}$ on the signed jump | **+0.032 per 100° (+1.4 se)** |
| jumps that land the enemy within 22.5° | 277 (0.12): $G$ +0.236 vs +0.103 for the others |
| toward − away, $G_{0.998}$ / hits in 10 s | +0.041 (+1.1 se) / +0.29 (+1.8 se) |

- Verdict by the rule: **not met** — no policy gradient of B detected at sd 60° on 64 episodes: 12 % of the sampled
  jumps land the enemy in the field and carry the value, the rest dilute it.
- Outside the rule: per-sample correlation of the credit ≈ 1.4 / √2 395 ≈ 0.029 for a B jump against ≈ 0.002 for a
  per-decision yaw gesture (M39: +0.6 se on 92 130 rows) — ≈ 15 × the signal per sample. Not a verdict.

## M43 — is the turning front the edge of the main view? Zoom forced off (2026-12-12 16:31–16:37)

Launch authorised (G7, « Lancer »): `--zoom off`, side 500, 10 / 2 / 30, sampled, 32 tanks, 16 episodes (export
`save_48_side500_sto_zoomoff`); reference `save_48_side500_sto_feat` (policy zoom, on 100 % of decisions). Mean yaw
command toward the nearest (< 150 m, °/decision, ± se over episodes) by |yaw| band:

| band | 0–5 | 5–10 | 10–15 | 15–20 | 20–25 | 25–30 | **30–40** | 40–60 | 60–90 | 90–150 |
|---|---|---|---|---|---|---|---|---|---|---|
| zoomed (policy) | 0.55 | 2.72 | 2.22 | 1.00 | 0.74 | 0.89 | **0.24 ± 0.11** | 0.15 | 0.10 | 0.11 |
| zoom off (± 39.6°) | 0.38 | 1.03 | 1.16 | 1.04 | 0.75 | 0.38 | **0.49 ± 0.08** | 0.28 | 0.14 | 0.02 |

Rule written before: 30–40° ≥ 0.8 ⟹ the front is the view edge; ≤ 0.4 ⟹ not; between ⟹ undecided.

- Verdict: **undecided** (0.49). The front moves out by ≈ 0.25°/decision at 30–60° once those bearings are in the main
  view, but the unzoomed view is out of the policy's training distribution (zoom on 100 % since s10): in-view turning
  halves (5–15°: 1.0–1.2 vs 2.2–2.7), kills per episode fall to 4–5 (15–20 zoomed). An inference-time test cannot
  separate « view edge » from « unfamiliar image »; only a training with a wider view could.

## M44 — the circle: every credit verdict was underpowered by construction (2026-12-12, existing exports, < 10 s each)

The developer: « on a toujours tourné en rond sur résoudre le premier pb du plan, c'est qu'on a pas trouvé la root cause ».
Scratch readings (`edge_credit.py`, `worth_by_bearing.py`, `worth_los.py`, `conversion.py`, `arrival.py`, session
scratchpad) on `save_{0,10,19,24,32}` exports and `save_48_side500_sto_feat`; nearest < 150 m, armed.

1. **Field-edge credit** (|yaw| 22.5–30°, where one σ can bring the enemy into the zoomed field): $\hat A$ and $G_{0.998}$
   slopes on $z$ within 1.6 se at every save s0–s48 (n 325–3 972); same at 30–40 / 40–60 / 60–150°.
2. **Observed value by bearing** ($G_{0.998}$, σ_R): s48 0–2° 1.03, 2–5° 0.91, 5–10° 0.66, then 0.50 / 0.47 / 0.47 /
   0.48 / 0.36 / 0.46 from 10° to 150° (± 0.05); s10 alike (1.3–1.5 under 10°, 0.2–0.7 beyond). The step is at
   5–10°, inside the field, not at the 22.5° edge; unchanged on clear line of sight only (s48 clear share 0.81–0.98).
   Observational: P(laid < 2° within 30 decisions) is 0.51 from 10–22.5° vs 0.11 from 90–180° at s48, and a gun
   arriving laid after a turn is worth $G$ 0.88 vs 0.53 for all armed rows, yet $G$ differs by 0.07 between the
   two bands ⟹ selection (why the enemy sits at that bearing under π), not causal worth; M26 / M35 interventions
   measure the causal worth (> 0).
3. **Power of the instrument**: M38 gives the worth of a 1σ gesture ≈ 0.001 σ_R against an advantage of unit sd,
   i.e. a per-sample correlation $\rho \approx 10^{-3}$; a slope test on n rows expects $\rho\sqrt n$ se. Per-decision
   tests (M25 n 92 130: 0.3 se; M32 and reading 1 at n ≤ 10⁴: ≤ 0.1 se) could not detect the predicted credit;
   2 se needs n ≈ 4 × 10⁶. Option B jumps (M42: $\rho \approx 0.029$, n 2 395) predicted 1.4 se, measured +1.4 se —
   consistent with B carrying its predicted gradient, not with « no gradient ».

- **Verdict on the circle**: M25, M32 (credit part), M37, M39, M42 and reading 1 are not evidence of a missing credit;
  they are the expected nulls of an instrument whose power at the predicted effect is 0.1–1.4 se. The established
  facts are M26 / M35 (a held turn / a landed jump pays) and M38 (worth per gesture ≈ 10⁻³ of the advantage's sd).
- Root-cause candidate (not yet measured as a chain): the worth of a turn is shared among the $T$ decisions that make
  it (rate action at 10 Hz, 1–1.6° per σ); per-gesture worth ∝ $1/T$ ⟹ the gradient a training integrates for the
  off-field turn is ∝ $1/T$ while its noise is not. Open: whether the training's sample budget at that SNR could
  have learned the turn, against the drift of the other heads.
- Correction of the previous session reply: « undoing learned s19→s24 » is not the origin; M32 already showed the
  credit was absent before the undoing formed.

## M45 — training budget for the turn credit (2026-12-12, existing exports, < 10 s)

Trainer at `b38d906d` (`liquid_ppo_hyperparams.h`): 32 tanks, rollout 300 decisions ⟹ 9 600 samples per rollout =
899 index units (3 physics frames per decision); actor batch 2 400, 4 epochs, lr 1e-4, grad norm 0.5, target KL 0.05,
advantage normalised per rollout. Samples seen: $N = I \cdot 32/3$ = 3.0 M at s10, 13.8 M at s48. Budget of a band
$b$: $\rho_b \sqrt{N f_b}$ ($f_b$ = share of rows in the band, $\rho_b$ = per-sample corr($z$, $\hat A$)); a
stationary signal is integrated to ≈ that many se over the run (epochs reuse samples, add no information).

Pooled s48 policy-only sampled exports (sides 300 / 500 ×2 / 687 ×2 / 1000, armed, < 200 m, n 274 224 off-field):
$\rho$ off-field (30–150°) **+0.0020 ± 0.0019** (adv), $G_{0.998}$ −0.0009 ± 0.0019; f_off 0.14–0.23 by save.
By band, s48: 0–2° −0.004, 2–5° −0.001, 5–10° +0.007, 10–22.5° +0.011 (± 0.006), 22.5–30° +0.004, 30–40° −0.005,
40–60° +0.010 (± 0.005), 60–90° +0.004, 90–150° −0.001 (± 0.003); s10 (8 episodes): every band within 1.8 se (± 0.02–0.05).

- **In view (0–10°), where the turn is learned, $\rho$ is as null as off-field**: at a policy whose mean is already
  optimal under its own continuation the per-decision gradient is zero by construction. A late save cannot tell
  « no credit reachable » (SNR) from « at its optimum »: $\rho$ must be read where the in-view turn was being learned,
  s1–s9 (s0 random, s10 already turning 2.7°/decision at 5–10°).
- Budget at the s48 central $\rho$: off-field $\rho\sqrt{N f}$ ≈ 3 se over the whole run (upper 95 % 9) — not decisive.
- Probe binary `build/arenai_agent/arenai_agent_probe` (15:57, `3bf6c106` + jump options): inference diff vs
  `b38d906d` = probe options only (γ default change is training-only) ⟹ usable for 571.
- Prepared, not launched (G7): sampled exports of s2 / s4 / s6 / s8 at side 300 (≈ 70 episodes each, ≈ 300 steps
  per episode, ≈ 40 steps/s ⟹ ≈ 9 min per save); rule below, written before.

Rule (pooled s2–s8, armed, < 200 m): $\rho_{in}$ on 2–22.5°, $\rho_{off}$ on 30–150°.
- $\rho_{in}$ > 3 se and $\rho_{off}$ within ± 2 se with its upper bound < $\rho_{in}/3$ ⟹ **SNR supported**: the in-view
  turn was learned on a credit the off-field turn never had.
- $\rho_{off}$ > 2 se ⟹ **SNR refuted**: off-field credit existed while the in-view turn was learned and was not
  turned into behaviour ⟹ the cause is downstream of the credit (panorama → head path, M40).
- otherwise undecided.

## M46 — the turn credit during learning, s2–s8 (2026-12-12 17:12–17:43)

Launches authorised (G7, « Lancer » ×3): sampled probe, side 300, economy 10 / 2 / 30, 32 tanks, 70 episodes per save,
saves 8 then 2 / 4 / 6 (`save_{2,4,6,8}_side300`; run view in the scratchpad from 570's `config.json`, binary
`3bf6c106` + probe options, `--force`: inference diff = probe options only), ≈ 8 min per save. Known answer: a
1-episode s8 run gave −1.2 se (n 239: the test was undersized, reported and re-asked), then on every full export in
view armed $\Delta|\text{yaw}|_1$ −0.75 / −1.25 / −1.23 / −0.94°/σ (−7.6 / −13.9 / −11.6 / −10.5 se) at s2 / s4 / s6 / s8.
Script: scratch `rho_rule.py` (M45 populations: armed, < 200 m; in = 2–22.5°, off = 30–150°).

| save (index) | $\rho_{in}$ (n) | $\rho_{off}$ (n) |
|---|---|---|
| s2 (≈ 54 k) | +0.037 ± 0.011, +3.3 se (8 377) | −0.001 ± 0.005 (34 455) |
| s4 (≈ 108 k) | +0.016 ± 0.008, +2.0 se (15 629) | **+0.020 ± 0.005, +4.2 se** (46 089) |
| s6 (≈ 162 k) | +0.016 ± 0.008, +1.9 se (14 657) | +0.009 ± 0.004, +2.1 se (55 020) |
| s8 (216 k) | +0.010 ± 0.007, +1.6 se (24 005) | +0.007 ± 0.004, +1.8 se (64 342) |
| pooled s2–s8 | +0.018 ± 0.004, +4.4 se (62 668) | **+0.0088 ± 0.0022, +4.0 se** (199 906) |

- Verdict by the M45 rule: **SNR refuted** — $\rho_{off}$ > 2 se: while the in-view turn was being learned the
  off-field turn had a per-sample credit half of the in-view one (s4: larger), ≈ 4–9 × its s48 value. Budget over
  s0–s8: $\rho_{off}\sqrt{N f_{off}}$ ≈ 0.0088 × √(2.3 M × 0.13) ≈ 4.8 se reached the trainer.
- Consequence: the credit for turning toward the off-field nearest existed early and was not turned into behaviour
  (mean yaw toward it stays 0.10–0.36°/decision beyond 40°, M41) ⟹ the cause is downstream of the advantage, on the
  path from that credit to $\mu_{yaw}$: the gradient must reach input features that carry the enemy's side off-field
  — the panorama (M40: side present in the panorama columns, absent from the head inputs; M24: 0.3–0.7 % of an
  oracle's gradient on the panorama encoder at s48). The s48 null of M41 is the late state, not the origin.
- « Root cause C1 = stationary point / SNR » (M38, M41) withdrawn as origin: the stationary point is reached later.
- Limits: z signed by the nearest's side (the trainer's gradient direction needs an input that separates sides);
  one seed, side 300, train rules, observational credit (corr with $\hat A$, not an intervention).

## M47 — is the off-field side readable by the head at s4? (2026-12-12 17:50–17:54)

Launch on the developer's « okay go » (① of the proposal, ≈ 4 min announced): sampled probe s4, side 300, 32 episodes,
`--features` + `--panorama_features` (export `save_4_side300_feat`, run view and binary as M46). Rule written before
the reading: head-input AUC for the side of the off-field nearest ≤ chance + 2 se ⟹ the credit cancels at the head
(representation); ≥ 0.60 ⟹ readable, the loss is in optimisation. Controls: shuffled labels at chance, panorama
encoding above chance. `panorama_bearing_decoding.py` (side = left / right, |yaw| 30–150°; AUC, CV by tank-episode)
and scratch `side_head.py` (< 100 m, + AUC of `mu_canon_x` alone).

| side AUC, off-field nearest | panorama enc. (256) | head inputs (128) | main view (256) | $\mu_{yaw}$ alone | shuffled |
|---|---|---|---|---|---|
| s4, 0–60 m (n 98 675) | 0.755 | **0.723** | 0.575 | | 0.503 |
| s4, 60–100 m (n 11 977) | 0.771 | **0.718** | 0.587 | | 0.501 |
| s4, < 100 m (n 110 652) | | **0.733** | | 0.552 | |
| s48, < 100 m (n 154 577, side 500) | | 0.623 | | 0.507 | |

- Controls met (shuffled 0.50; panorama 0.76–0.77). Verdict by the rule: **side readable at s4** (0.72–0.73): a
  linear readout of the head inputs separates the sides, the μ head reads 0.55 of it ⟹ the credit (M46, s4 +4.2 se)
  met an input that carried the side and $\mu_{yaw}$ did not follow ⟹ **the loss is in optimisation of the head /
  liquid path, not in the representation** at s4. By s48 the head inputs carry less (0.62) and μ none (0.51).
- Correction of M40: its « head inputs = majority » was an accuracy reading; by AUC the s48 head inputs carry the
  side at 0.62, not at chance.
- Next link: the Adam step of the run advantage on the $\mu_{yaw}$ head (and the liquid input layer) at s4 projected on
  « turn toward the off-field side », vs an oracle advantage (M24's instrument moved from the panorama encoder to the
  head); then what the other terms of the same step (in-view rows, other heads, entropy, KL stop) do to that direction.

## M48 — the head's step at s4: how much does one update turn toward the off-field side? (2026-12-12 18:11–18:38)

Launch authorised (G7, « Lancer », announced as the last on P1 with its stopping point): s4, side 300, sampled,
256 episodes, `--features` (export `save_4_side300_feat256`, 1.9 M rows). Instrument (offline, 15 s, scratch
`head_step.py`): the μ head is linear, $\mu_{yaw} = w^\top h + b$ ($h$ = 128 head inputs; known answer: $R^2$ = 1.00000);
only the canon-yaw policy term touches its row of $w$: $g = \tfrac{1}{n}\sum_i \hat A_i\,\tfrac{u_i-\mu_i}{\sigma_i^2}\,h_i$
(SGD, epoch 1; $u$ pre-tanh action). Effect on « μ toward the nearest » for a target population $T$:
$\Delta = g^\top e_T$, $e_T = \mathbb{E}_T[s_i h_i]$ ($s_i$ = +1 when +μ turns toward). se over 32 episode blocks.
Oracle advantage = yaw noise toward the target, on the target rows.

| target | oracle step | run step (all rows) | run / oracle | $\lVert e_T\rVert$ |
|---|---|---|---|---|
| off-field nearest (30–150°, < 100 m) | 291 ± 18 (×10⁻³) | **+4.1 ± 8.2 (+0.5 se)** | 1.4 % (≤ 7 % at +2 se) | 0.43 |
| in-view nearest (2–22.5°, < 100 m) | 1 022 ± 32 | **+158 ± 33 (+4.8 se)** | 15 % | 1.28 |

$\cos(e_{off}, e_{in})$ = +0.02. Of the in-view push, off-field rows give +95 (+4.7 se), in-view rows +64 (+3.3 se).

- Rule written before (≥ 3× with both > 2 se ⟹ named; off-field > 2 se and comparable ⟹ trunk; else undecided):
  **by its letter undecided** (off-field push not resolved), but the « comparable ⟹ trunk undoes it » branch is
  excluded (off ≤ 20 vs in ≥ 92 at 2 se): one update turns μ toward an in-view enemy ≥ 4.5× (point 39×) more than
  toward an off-field one.
- Mechanism consistent with the numbers (lead, not a measured chain): $\Delta_T \approx \rho_T\,\lVert e_T\rVert^2$ up to
  the oracle scale — the head's push toward a target is the credit times the squared amplitude of that target's
  side in $h$; $\lVert e_{in}\rVert^2 / \lVert e_{off}\rVert^2$ = 9.0, $\rho_{in}/\rho_{off}$ ≈ 2 (M46) ⟹ ≈ 18× predicted.
  The off-field side is readable in $h$ (AUC 0.73, M47) but with a mean amplitude 3× smaller and orthogonal to the
  in-view one; the trunk's gradient to amplify it passes through the head weight on it, itself small — a slow
  two-factor (saddle) growth. Not measured: the trunk's side of that product.
- Stopping point reached: no further launch on P1 without a new request.

## M49 — removal test of a whitened (natural-gradient) head step (2026-12-12, existing export, 15 s)

The developer: « donc comment on corrige ça ? ». Candidate removing the amplitude² factor of M48: precondition the
linear head's step by $(\Sigma_h + \lambda I)^{-1}$ ($\Sigma_h$ = covariance of the head inputs; $\lambda \to \infty$ = the
run's step, $\lambda \to 0$ = full whitening, the limit value). Same export and estimator as M48.

| $\lambda$ | off-field push (% of oracle) | in-view push (% of oracle) |
|---|---|---|
| ∞ (run) | +1.4 % (+0.5 se) | +15.5 % (+4.8 se) |
| 1 | −3.4 % (−1.2 se) | +18.8 % (+3.0 se) |
| 0.1 | −13.9 % (−2.1 se) | +24.6 % (+2.3 se) |
| 0.01 / 0.001 (limit) | −31 / −39 % (−2.2 se) | +28 % (+2.2 se) |

- **Discarded lever (M6)**: at the limit the off-field push does not appear — it turns negative; the amplitude² of
  M48 is not the cause. What remains: the run's credit, read through the side features of $h$, does not point toward
  the off-field side, although $\rho_{off}$ > 0 on the scalar noise (M46). Rows binned by the whitened side readout:
  $\rho$ +0.011 / −0.001 / +0.006 / +0.007 / +0.017 by quintile (n 33.7 k each), readout spread tiny ⟹ no bin
  where the credit flips; the negative whitened push likely rides on low-variance directions of $h$ (noise).
- No remedy passes its removal test on P1 at this point. Stopping point of the investigation kept.

## M50 — why the head learns the off-field turn slowly: the push is the credit (2026-12-12, algebra on M46 / M48)

The developer: « pourquoi l'apprentissage est lent entre l'entrée et μ_yaw ? ». With $\hat A = \rho\,z\,s + \varepsilon$
($\varepsilon$ uncorrelated with $z\,h$), the run's head step projected on « toward the off-field side » is
$\rho$ times the oracle's (oracle = $z\,s$, unit sd): the M48 ratio is $\rho$ measured another way. Check: M48
1.4 % (≤ 7 %) vs $\rho_{off}$ at s4 0.020 ± 0.005 (M46) — consistent.

- **Correction of M46's reading**: M46 refuted « no off-field credit at all »; it did not refute the signal-to-noise
  account of the slowness. The head moves toward the off-field side at the rate the credit allows: ≈ 1–2 % of a clean
  « turn toward » step, ≈ 98 % of each update on that direction being noise from the other causes of $\hat A$
  (M39: 66 % of Var($\hat A$) on the 9 % of rows with an own event within 10 decisions).
- In view the push is 15 % of its oracle with $\rho_{in}$ ≈ 0.016: it does not come from its own credit (in-view rows
  +6 %) but from every population pushing the in-view direction (off-field rows +9 %, M48) — the in-view turn is
  learned on shared signal, the off-field one only on its own.
- Open, the next link: why off-field rows' credit moves μ toward the *in-view* side direction (cos($e_{off}, e_{in}$)
  0.02, so not by overlap of the two directions).

## M51 — removal test of the aim shaping divided by its sd (developer's proposal, 2026-12-12, existing export, 17 s)

The developer: « il faut normaliser le potential reward (qui est hors GAE) pour que ça soit équilibré avec le bruit […]
au moins le diviser par son écart type ». Replay on `save_4_side300_feat256` (M48 estimator, advantage re-normalised
over armed live rows): $\hat A = \mathrm{norm}(\mathrm{GAE} + k F_1)$, $F_1 = (\gamma P' - P)/\sigma_R$; sd($F_1$) 0.0071,
sd(GAE) 0.58 ⟹ proposal $k = 1/\mathrm{sd}(F_1)$ = 140 (≡ shaping scale $c$ 140).

| $k$ | shaping share of Var($\hat A$) | off-field push (% oracle) | in-view push (% oracle) |
|---|---|---|---|
| 1 (run) | 0.00 | 0.6 % (+0.5 se) | 8.4 % (+5.0 se) |
| 30 | 0.12 | 2.6 % (+1.9 se) | 15.6 % (+8.2 se) |
| 140 (proposal) | 0.73 | 5.4 % (+3.6 se) | 24.1 % (+10.4 se) |
| ∞ (shaping alone, limit) | 1.00 | 6.0 % (+3.8 se) | 23.6 % (+10.2 se) |

- **Discarded lever (M6)**: at the limit the off-field push reaches 6 % of an ideal step and stays 4× below the in-view
  one — the shaping pays the one-step alignment, mostly where the target is already in view (M25); the symptom (in-view
  turn learned, off-field not) is not removed. Proposal ≡ $c$ 140, beyond $c$ 100 which dumped the reserve (568,
  `docs/decisions.md` 2026-12-06), shaping 73 % of Var($\hat A$) (M37: aligned-fire credit 0.143 → 0.064 at $c$ 100).

## M52 — option B credited by the trainer's own advantage, aim potential included (2026-12-12, existing exports, 5 s each)

The developer: « ouai fais la mesure » (B with the potential, M51 follow-up: a potential only pays lasting changes;
B makes a turn one lasting decision). Scratch `b_with_potential.py` on the M33 / M42 exports: per jump, the jump as one
B decision, credit $A_B = \mathrm{gae}_t + c\,(\gamma\phi(s_{end}) - \phi(s_t))/\sigma_R$ at the run's $c$ = 1
(gae = event GAE with the critic, as the trainer); slope on the signed jump per 100°, se by episode.

| export (jumps, visible) | $G$ event, critic-free (M33 / M42) | gae$_t$ | $F_B$ alone | **gae$_t$ + $F_B$** |
|---|---|---|---|---|
| Gaussian sd 60° — proposed value (3 670, 2 373) | +1.4 se | +2.1 se | +12.1 se | **+3.6 se** (visible +3.7) |
| exact bearing — limit (1 774, 1 178) | +1.6 se | +4.0 se | +12.5 se | **+5.5 se** (visible +7.0) |
| exact bearing, second set (3 006, 2 073) | +3.3 se | +6.9 se | +20.8 se | **+9.7 se** (visible +9.6) |

- **Removal test on the credit: passed** at the limit (+5.5 / +9.7 se) and at the proposed value (+3.6 se): with the
  estimator the trainer uses, a B decision toward the off-field nearest is credited; per-sample correlation ≈ 3.6/√3 670
  ≈ 0.06 vs ≈ 0.002–0.02 for a per-decision yaw gesture (M44–M46). The aim potential, unchanged ($c$ = 1), doubles the
  slope because a B decision is a lasting change of $\phi$ (no telescoping to 0).
- **Correction of M33 (« discarded ») and M42 (« not met »)**: both read the critic-free return $G$, noisier than the
  trainer's critic-based GAE; with gae$_t$ alone B is already credited (+2.0 to +6.9 se). B is a live candidate.
- Scope: the probe's jump is an imposed held turn of $\lceil \text{deg}/18 \rceil$ decisions, not a trained B action;
  policy not retrained; s48, side 500, train rules. Whether a policy learns B is a formulation (G3) then training (G4)
  question.

## M53 — E2: option B credited under its own exploration at init (2026-12-12, plan `option-b-heading-offset`)

Code: working tree on `424005bc` + the B implementation (`HeadingLead`, $o$ every decision, lead wrapped, uncommitted
at measure time). Disposable smoke run `ppo_liquid` defaults (`initial_sigma` 0.3, $\gamma$ 0.9995, $c$ 1), `save_0`
= initial networks ($\sigma_R$ = 1, untrained critic); sampled probe, side 300, 32 episodes × 101 decisions (every
episode ends when no tank is armed), 32 tanks. Rows: nearest at $30° \le |\text{yaw}| \le 150°$, step ≥ 10: 59 024.
Scratch `e2_credit.py` (trainer credit $A = \mathrm{gae}_t + c\,F_t$, `turn_credit_decomposition.load`), $x = 180°\,o$
signed toward the nearest (sign from the data: toward $= -o\,\mathrm{sign}(\text{yaw})$, corr 0.23 with the next
$\Delta|\text{yaw}|$); slope on $x$, se by episode.

| quantity | slope per 100° | se | corr |
|---|---|---|---|
| next-decision $\Delta|\text{yaw}|$ (deg) | −7.37 | −76.8 | −0.233 |
| gae$_t$ | +0.0030 | +1.2 | +0.005 |
| $c\,F_t$ | +0.0047 | +54.3 | +0.197 |
| **gae$_t$ + $c\,F_t$** | **+0.0077** | **+3.2** | +0.013 |

- **E2 decision rule met** (> 2 se): under its own exploration ($\mathrm{sd}(180°\,o)$ = 50°, every decision) a B decision
  toward the off-field nearest is credited by the trainer's estimator. The credit comes from the aim potential
  ($F$ +54 se: a B decision is a lasting change of $\phi$); the event GAE alone is not significant at init (+1.2 se).
- Per-sample corr 0.013 < 0.06 of M52 (sparse imposed held turns): the every-decision exploration dilutes it
  (B1's recorded risk, partially realised). Scope: initial networks, untrained critic and return scaler, train rules;
  says nothing on learning (G4) or the game (M7).

## B6 — tactical training of option B, protocol validated (2026-12-12, G4, « Valider ce protocole »)

- Hypothesis: with $o$ the gun turns toward the nearest enemy outside the zoomed field (± 22.5°).
- Variable: the fifth action alone; reference 571 (`b38d906d`). The unvalidated default $\gamma$ 0.9995 (`d05df503`,
  run 572) is reverted to 0.998 before the launch, so the command passes no option and 571 differs by B only.
- Decision rule (game match, M7, at the save count of 571 save_48): share of nearest enemies < 150 m beyond 40°
  (571: 58 %, M41) down by ≥ 10 points AND hit per shell not degraded ⟹ B kept; otherwise ⟹ B discarded.
- Stop: save_48, or divergence (NaN, entropy collapse). Cost: the duration of 571. The developer launches it.

## M54 — P4 recomposition: the emptied reserve over shot classes (2026-12-12, existing exports, < 1 s each)

Plan `2026-12-12_agent-problems-root-causes.md` step 4. Script
`/tmp/claude-1000/-home-samuel-CLionProjects-ArenAI/5b1fa6a4-8304-4cd6-a5e4-84ae06573ff1/scratchpad/p4_recompose.py`.
Shell accounting per tank-episode, policy unchanged: reserve 10, −1 at `fire_step`, +2 × `group_hits / group_size` at
`land_step`, cap 30, emptied = reserve ≤ 0. Players: **W** off-axis shots (best target ≥ 5°, P3); **M** mid aligned
shots (< 2° beyond 150 m, 2–5° beyond 100 m: C4, fired at break-even); **Gm** the missed part of good aligned shots
(shell kept, hit kept: P2 precision / terrain M18). Counterfactual = remove a player's shells and their refunds; Shapley
value over the 8 subsets per tank, se over episodes. Known answer: reconstructed vs exported emptied (min `shells` ≤ 0)
agree on 0.964–0.996 of tank-episodes (reconstruction 0.004–0.036 low). Rule written before: a player with Shapley share
≥ 0.5 = dominant; W and M both in [0.3, 0.7] ⟹ composite P3 + C4; Gm ≥ 0.3 ⟹ precision carries a share.

| export | emptied | without W | without M | without W + M | share W / M / Gm |
|---|---|---|---|---|---|
| side 300, sampled | 0.39 ± 0.02 | 0.06 | 0.17 | 0.03 | **0.40** / 0.22 / 0.38 |
| side 500, sampled (feat, 32 ep.) | 0.60 ± 0.01 | 0.11 | 0.13 | 0.01 | **0.38** / 0.34 / 0.27 |
| side 500, deterministic | 0.52 ± 0.03 | 0.20 | 0.15 | 0.04 | 0.31 / **0.36** / 0.33 |
| side 687, sampled (b, 24 ep.) | 0.73 ± 0.02 | 0.12 | 0.15 | 0.01 | **0.43** / 0.37 / 0.20 |
| side 1000, sampled | 0.90 ± 0.02 | 0.09 | 0.20 | 0.00 | **0.52** / 0.38 / 0.10 |
| side 500, laid gun tanks (M27, 2 × 128) | 0.35–0.38 | 0.01–0.03 | 0.13–0.17 | 0.00–0.02 | **0.46–0.58** / 0.20–0.25 / 0.22–0.29 |

Shots per tank-episode (side 500 feat / 687 b): W 5.2 / 5.4 (of which `p_fire` < 0.2: 2.3 / 2.7), M 6.7 / 6.7, good
8.9 / 6.2 with 3.3 / 2.3 missed shells.

- Verdict by the rule: **composite P3 + C4** under the policy (W 0.31–0.43, M 0.34–0.38 at sides 500–687), with a
  precision share Gm 0.20–0.33 (≥ 0.3 at side 300 and deterministic). W dominant at side 1000 (0.52) and for laid
  tanks (0.46–0.58).
- Structure: **two keys** — W and M are each nearly sufficient: removing either alone takes the emptied share from
  0.52–0.90 to 0.06–0.20, removing both to ≤ 0.04. Neither class alone drains a reserve; together they exceed
  the refunds of the good hits.
- Oracle ladder reproduced: a laid gun (M27) cuts M (fewer mid shots relative to good) and Gm, not W ⟹ emptied 0.36,
  and without W 0.01–0.03 ⟹ the dump left under laying is P3; with an oracle trigger as well (M20b) it is 0.
- Consequence: P4 has no cause of its own: it is P3 (W, ≈ 0.4) plus C4 (M, ≈ 0.35, downstream of P1 / P2 through the
  low shell worth) plus P2 precision (Gm, 0.2–0.3). Accounting only: a policy that keeps W or M shells would fire them
  later (not modelled); one checkpoint, one seed, train rules; game exports sample `best_angle` once per second
  (M30a) ⟹ not reproducible under game rules shot by shot.

## M55 — fine laying: what the laid gun buys, and whether precision under 2° is paid (2026-12-12, existing exports, < 5 s each)

Developer's choice (2026-12-12): attack the laying first. Scratch `fine_worth.py`, `laid_split.py` (session scratchpad
`5b1fa6a4…/scratchpad/`); `.claude/skills/rl-hypothesis/scripts/fine_correction_credit.py` on `save_48_side500_sto_feat`,
`save_8_side300` (s4 crashes: no 100–150 m rows).

(a) The M27 laid gun against the policy tanks of the same episodes (`save_48_side500_sto_laid_o{0,1}`, 256 / 768
tank-episodes):

| target < 150 m | laid | policy |
|---|---|---|
| share of decisions with gun < 1° / < 2° / < 5° | **0.43 / 0.61 / 0.76** | 0.10 / 0.28 / 0.56 |
| decisions per tank-episode with gun < 2° | **89.7** | 41.8 |
| hit / shell of shots < 1° / 1–2° / 2–5° | 0.79 / 0.67 / 0.35 | 0.62 / 0.54 / 0.32 |
| hits per tank-episode from shots < 1° / 1–2° / 2–5° / ≥ 5° | 12.7 / 6.6 / 1.9 / 0.5 | 1.3 / 2.0 / 1.7 / 0.2 |
| fire rate per armed decision < 1° / 1–2° | 0.49 / 0.48 | 0.73 / 0.67 |

⟹ the laid gain (+16.5 hits) is shots fired with the gun < 2° (+16.0 hits): ×2.1 time held within 2° and life +22 s,
×1.2–1.3 hit / shell per shot. Holding the gun on the target, not sub-degree precision per shot, carries it.

(b) Hit / shell by |yaw| at fire on the nearest (s48 side 500, other axis < 5°): 0–60 m 0.79 / 0.77 / 0.77 / 0.72 /
0.74 at 0–0.5 / 0.5–1 / 1–2 / 2–3 / 3–5°; 60–100 m 0.71 / 0.70 / 0.60 / 0.57 / 0.46; 100–150 m 0.53 / 0.47 / 0.40 /
0.18 / 0.19 (side 687 alike) ⟹ under 60 m precision below 5° is not paid, at 60–100 m ≈ 0.05 per degree, at 100–150 m
the step is at 2°. Pitch + drop is steeper (60–100 m 0.71 / 0.68 / 0.55 / 0.23 / 0.10).

(c) A fine correction's credit, s48 (window: nearest within 5° in yaw and pitch): one σ of yaw noise toward the
target moves |yaw| by −0.01…−0.23° at t+1 under 5° (−0.5…−0.6° at 5–15°); corr(noise toward, GAE + F) within
± 1.3 se in every band × error cell (se 0.009–0.032); worth of the position (events E per degree / sd of GAE) −0.08 /
−0.20 / −0.13 at 0–60 / 60–100 / 100–150 m. Upper bound of a held correction's credit = slope × gesture ≈ 0.2 × 0.15
≈ 0.03 per σ; measured ≈ 0 ± 0.01 on all rows ⟹ the gesture is transient (as for the turn, M25 / M28), its share of
the worth ≪ 0.03. s8 (side 300, laying being learned): same nulls (±1.9 se), gestures −0.3…−0.7° per σ.

- Reframing: the laying deficit is **holding** the gun within ≈ 2° of a visible target (0.28 vs 0.61 of target time),
  a many-decision behaviour; sub-degree precision per shot is a secondary term (+0.17 hit / shell at < 1°). Same
  structure as the off-field turn: worth exists when held, the per-decision gesture is small and undone.
- Not separated: how much of the 0.28 → 0.61 is bringing the gun from 2–15° into 2° (acquisition near the target)
  vs keeping it there (tracking). Discriminating evaluator prepared, not launched (G7): a fine-only oracle that
  servoes yaw and pitch only once the nearest clear-view enemy is within 5° (policy elsewhere, trigger and drive the
  policy's), one tank in four, side 500, 2 × 16 episodes as M27.

## M56 — fine-only oracle: holding the gun once within 5° (2026-12-12 21:17–21:33)

« Diagnostic jetable, pas un remède. » Launch authorised (G7, « Lancer »). M26 throw-away binary (worktree
`wt_tg_b38d906d`, session scratchpad `ad6369ff…`) + new option `--oracle_engage_below 5`: the oracle servoes yaw and pitch
only while max(|yaw|, |pitch + drop|) to the nearest clear-view enemy < 5°; elsewhere the policy keeps the gun; trigger and
drive always the policy's. `--oracle --oracle_clear_view --oracle_policy_fire --oracle_engage_below 5 --oracle_every 4
--oracle_offset {0,1}`, side 500, 10 / 2 / 30, sampled, 32 tanks, 16 episodes per offset (7.5 min each); exports
`save_48_side500_sto_fine5_o{0,1}`. Analysis scratch `oracle_effect.py` (session `5b1fa6a4…`), validated on the M27
exports (reproduces +16.46 hits, +23.6 se; emptied −0.077).

Known answer (1 episode, every tank fine-oracled): gun < 2° on 0.68 of the decisions with a target < 5° and < 150 m (< 1°:
0.43) — rule « ≥ 0.5 » met, but miscalibrated: the policy alone scores 0.43–0.55 there (< 1°: 0.12–0.21), the full laid
oracle 0.79–0.80 (same lesson as M27: calibrate on the validated instrument first).

Rule written before: gain ≥ 8.3 hits per tank (half of M27's +16.5) ⟹ the deficit is holding; ≤ 3.3 (M26's turn) ⟹
mostly bringing the gun under 5°; between ⟹ both.

| per tank | fine oracle (256) | policy, same episodes (768) | effect (se) |
|---|---|---|---|
| hits | **10.40** | 6.87 | **+3.53 (0.85, +4.1 se)** |
| hits from shots < 2° | 8.79 | 4.44 | +4.35 (+6.2 se) |
| shots | 24.6 | 19.3 | +5.4 (+3.1 se) |
| return | 3.10 | 1.70 | +1.40 (+3.1 se) |
| emptied | 0.52 | 0.57 | −0.06 (−1.5 se) |
| life (s) | 60.8 | 60.9 | 0.0 |
| decisions with target < 150 m and gun < 5° | 168.6 | 162.8 | +5.7 (+0.3 se) |
| share of target < 150 m time with gun < 2° | 0.457 | 0.279 | +0.18 (+8.5 se) |

- Verdict by the rule: **both, mostly acquisition** — +3.5 hits (+4.1 se), just above the lower bound: holding the gun
  once within 5° is worth 0.21 of the laid gain (M27 +16.5); the time within 5° is unchanged by construction (+0.3 se),
  so the rest (≈ 13 hits, and M27's +22 s of life) comes from bringing the gun from beyond 5° onto the target. With
  M26 (off-field turn held to 15°: +3.3), ≈ 9–10 hits per tank are unaccounted by either piece alone — in-view
  acquisition 5–22.5° and the interplay of the pieces (life, kills) — not separated.
- Reading of M55 corrected: « holding » (time within 2°) improves only to 0.46 when the gun is held once within 5°; the
  laid 0.62 needs the gun brought within 5° more often.
- Scope: one checkpoint, one seed, side 500, train rules, sampled; oracle on true positions with a clear line.

## M57 — where the rest of the laid gain is: two free readings (2026-12-12, existing exports, < 1 s each)

(a) Attribution of hits by the gun's |yaw| to the nearest 1 s before the shot (scratch `hit_origin.py`, session
`5b1fa6a4…`). Known answer written before: the fine-only oracle's gain (M56) falls in « held < 5° », the turn oracle's
(M26) in « off field ≥ 22.5° ». Read: fine-only +1.74 held / +0.52 off field / +1.18 other target; turn +2.31 held /
+1.13 in view / +0.46 off field ⟹ **instrument fails its known answer** (a turn ends long before the shot; the oracles
aim at the nearest clear-view enemy, the column at the nearest living one) — no attribution drawn from it. Laid oracle,
for the record: +6.4 held, +2.3 in view, +2.0 off field, +5.4 on another target than the nearest living one.

(b) In-view acquisition speed, M27 exports: from |yaw| 5–22.5° to the nearest < 150 m, share reaching < 5° within 10
decisions: laid oracle 0.61 / 0.68, policy tanks 0.57 / 0.58 (offsets 0 / 1, n 2.9–3.8 k / 11–13 k) ⟹ the policy brings
a visible near target under 5° almost as fast as the oracle; in-view acquisition is unlikely to carry the ≈ 9–10 hits
left after M26 + M56 (prediction for a 5–22.5° band oracle: ≤ +2 hits; not launched).
- Leads for the rest, not measured: the oracle's target choice (nearest with a clear line; the policy aims at blocked
  nearest enemies, M18 / M34) — « other target » +5.4 hits; and survival (+22 s of life under the laid oracle, 0 under
  the fine-only one).

## M58 — target choice: does the policy aim at enemies hidden by terrain? (2026-12-12, existing exports, < 1 s each)

Lead of M57 (the laid oracle aims at the nearest *clear-view* enemy). Scratch `target_choice.py` (session `5b1fa6a4…`):
every 5th step, enemies < 150 m = other living tanks, bearing to the gun world yaw (`turret_yaw + chassis_heading`), eye
to eye line of sight (6 m) against heightmap6. Validation: computed |bearing| of the nearest vs exported |yaw| median
error 0.70–0.85°, within 5° on 0.95–0.96 (adequate for a 5° window). Known answer written before: laid oracle tanks
aim (gun < 5°) at a hidden enemy on ≤ 0.05 of their aim time.

| decisions with an enemy < 150 m | laid oracle (M27, o0 / o1) | policy, same episodes (o0 / o1) | policy, `save_48_side500_sto_feat` |
|---|---|---|---|
| gun < 5° of an enemy | 0.369 / 0.366 | 0.309 / 0.393 | 0.387 |
| of which on a hidden enemy (↓ better) | 0.017 / 0.031 | **0.026 / 0.019** | **0.033** |
| nearest hidden while another enemy < 150 m is visible | 0.052 / 0.066 | 0.060 / 0.058 | 0.054 |

- Known answer met (0.017 / 0.031). **Target choice refuted** as the rest of the laid gain: the policy aims at a hidden
  enemy on 0.02–0.03 of its aim time, as the oracle does; the « nearest hidden, another visible » case is 0.05–0.06 of
  decisions. Per decision with an enemy < 150 m the gun is within 5° about as often (0.31–0.39 vs 0.37): what differs is
  within 2° (0.28 vs 0.62, M55) and survival.
- Pitch does not block the fine-only oracle of M56: with |yaw| < 5° the pitch + drop error is ≥ 5° on 0.10 of the policy
  tanks' decisions.
- Reading of the ladder: fine holding (M56, +3.5) and off-field turn (M26, +3.3) are the two measured pieces; the rest of
  M27's +16.5 comes with +22 s of life (0 under the fine-only oracle) — a laid tank kills faster and survives, which
  multiplies its opportunities: an interaction of the pieces, not a third defect found. Not measured further.

## M59 — linear heading-jump noise of option B against holding (2026-12-12 21:59–22:14)

« Diagnostic jetable, pas un remède. » Launch authorised (G7, « Lancer »). M56 throw-away binary + `--jitter_sd <deg>
--jitter_every 4 --jitter_offset {0,1}`: one tank in four gets, every decision, a Gaussian heading jump of sd 9° / 16°
(= $180°\,\sigma_o$ of option B's linear jump at $\sigma_o$ 0.05 / 0.09) carried as a lead executed at the turret's top
rate, as `HeadingLead` does; policy otherwise. Side 500, 10 / 2 / 30, sampled, 32 tanks, 8 episodes per offset and level;
exports `save_48_side500_sto_jitter{9,16}_o{0,1}`; analysis `oracle_effect.py` (M56). Known answer (1 episode, 9°): added
gun motion sd 8.1° per decision (expected ≈ 9°): met.

Rule written before: share of target < 150 m time with gun < 2° (policy 0.28) below 0.15 at 9° and below 0.10 at 16° ⟹
the cubic jump is justified; a fall < 0.05 ⟹ keep B linear.

| per tank | 9° noise | 16° noise | policy, same episodes |
|---|---|---|---|
| share of target < 150 m time with gun < 2° (↑ better) | **0.104** (−0.18, −8.9 se) | **0.069** (−0.22, −17 se) | 0.28–0.29 |
| hits (↑ better) | 4.7 (−3.6, −3.5 se) | 1.9 (−6.1, −11.8 se) | 8.1–8.3 |
| return (↑ better) | 0.47 (−2.0) | −0.80 (−3.4) | 2.5–2.6 |

- Verdict by the rule: **cubic jump justified** — both levels under their bound; linear B's exploration noise at its
  trained scale removes 0.43–0.76 of a tank's hits under train rules.
- Scope: policy not retrained (a B agent could learn a smaller $\sigma_o$ near targets, at an entropy cost elsewhere);
  game play is deterministic (no such noise), the effect is on the training data and its credit. One checkpoint, side 500.

## M60 — E2 for the cubic heading jump $180°\,o^3$ (2026-12-12 22:19–22:26, plan `cubic-heading-jump`)

Launch authorised (G7, « Lancer »). Working tree `577a92d8` + `HeadingLead` cubic jump (uncommitted at measure time,
`final-check` green). Disposable smoke `ppo_liquid` defaults ($\gamma$ 0.998, $c$ 1, `initial_sigma` 0.3), `save_0` =
initial networks; sampled probe side 300, 32 tanks, 32 episodes (a first launch wrote nothing: output folder absent,
rerun identical). Scratch `e2_credit_cubic.py` = M53's `e2_credit.py` with $x = 180°\,o^3$. Rows: nearest at 30–150°,
step ≥ 10: 138 478.

Known answer: realised sd of $180°\,o^3$ 11.5° (predicted 11.6°); next-decision $\Delta|\text{yaw}|$ slope −28.0° per 100°
(−123 se): met.

| quantity, slope per 100° of signed jump | cubic (this) | linear (M53, $\gamma$ 0.9995) |
|---|---|---|
| next $\Delta|\text{yaw}|$ (deg) | −28.0 (−123 se) | −7.4 (−77 se) |
| gae$_t$ | +0.0085 (+0.9 se) | +0.0030 (+1.2 se) |
| $c\,F_t$ | +0.0179 (+77 se) | +0.0047 (+54 se) |
| **gae$_t$ + $c\,F_t$** | **+0.026 (+2.9 se)** | +0.0077 (+3.2 se) |

- **E2 rule met** (> 2 se): the off-field turn stays credited under the cubic jump at its own exploration. The
  prediction (0.75 se, from scaling M53 by the jump spread at a constant credit per degree) is **refuted**: per degree
  the cubic jump moves the gun 3.8× more at the next decision (small jumps are executed within one decision, a linear
  50° jump takes three) and its credit per degree is 3.4× larger; rows ×2.3 (139 k vs 59 k).
- Differences with M53 besides the response: $\gamma$ 0.998 vs 0.9995 (default reverted in `4e049d75`), rows.
- Scope: initial networks, untrained critic, train rules; says nothing on learning (G4) or the game (M7).
- B6 protocol amended (2026-12-12, G4, « Oui, B cubique »): the variable is option B with the cubic jump $180°\,o^3$
  (`208829f2` + the cubic response commit); reference 571, decision rule and stopping point unchanged.
