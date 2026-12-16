# Plan — the shot judged at the muzzle, added to the event reward

## Goal

The developer's remedy for the unpriced shell is validated by a game match against 570 save_36,
or recorded as refuted, with its row in `docs/decisions.md`.

The remedy, in the developer's words (2026-12-16): « il faut tenir compte du relief, et des
reward de hit, kill, degat et death car ils sont l'objectifs principal du jeu ». Whole reward,
per tank and per decision:

$$r = 3\,d_{out} + k - d_{in} - m + w\,f\,(2q - 1)$$

- $d_{out}$: health fraction removed from an enemy by a landed shell; $k$: 1 when that shell
  kills; $d_{in}$: health fraction lost; $m$: 1 at the tank's death (the event reward of
  `b32c5a84`).
- $f$: 1 when a shell leaves the gun at this decision.
- $q$: probability that this shell hits an enemy — ballistic arc from the gun, target continued
  at its velocity, arc tested against the terrain.
- $w$: weight of the muzzle term, in reward units (a hit pays $H \approx 0.50$ on 570 at
  900–985 k).

Base and reference: `b32c5a84`, 570 save_36 (plan `2026-12-15_run-575-game-roots.md`).
`K570` = `.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`.

## What is known

- The root addressed is the unpriced shell: the event reward credits the good shot and does not
  charge the bad one (`K570/probes/save_36_reward_batch.md`). The muzzle term reaches the trigger
  alone (opening burst, off-axis and far shots, dry tanks); neither the turn toward a flank enemy
  nor the fine lay is credited by it at saves 0 / 2 / 19 / 36
  (`K570/probes/save_36_reward_ideas.md`).
- Expected pay of one shell: $qH + w(2q - 1)$; break-even $q^\ast = w / (H + 2w)$, under 0.5 for
  every $w$. The mean shell of an untrained policy (hit / shell 0.108, 570 at 0–20 k, side 292)
  is paid 0 or more iff $w \le 0.069$, where $q^\ast = 0.108$: one constant $w$ does not both
  keep the first shots paid and price a shot near one chance in two.
- Relatives trained: runs 487–490, event reward + a cost $C(1 - \varphi)$ at the fire decision
  ($C$ 0.03–0.09, $\varphi$ on a static target): trigger out at 27 k (487) and 162 k (488), flat
  at 0.41–0.54 (489, 490); removed 2026-11-07, « the level follows the sign of the mean shot ».
  Conditions since changed: gun laying, image lag, panorama, game shell rule.
- $q$ computed offline on 570 save_36 (true poses) from the passing distance of the arc and the
  terrain: held-out AUC 0.828 on the real shells, calibrated within 0.01; a clear arc passing
  under 2 m hits 0.74–0.75, a blocked one 0.06–0.18.

## Decided

- The event terms stay: hit, kill, received damage, death (developer, 2026-12-16, in chat).
- $q$ accounts for the terrain (same).

## Open

| piece | gate | options |
|---|---|---|
| O1 — re-opening the price on the shot | the developer's typed imposition (`docs/decisions.md`, rows 2026-11-07, 2026-11-09, 2026-12-13); it also sets aside, for this piece, the frame of 2026-12-15 « sans biais d'aditivité »: the reward is the base's plus a term | typed · not typed (the plan is deleted) |
| O2 — the weight $w$ | formulation, after T1 | a constant at 0.07 or under (first shots stay paid, break-even 0.11 or under) · a larger constant (break-even 0.25 / 0.33 / 0.40 at $w$ 0.25 / 0.5 / 1, untrained mean shell paid under 0) · the developer's |
| O3 — the form of $q$ | formulation, after T1 | a step: 1 when the arc is clear and passes within a radius of the target, else 0 · a fixed curve of the passing distance · the developer's; the target is the enemy the arc passes closest to |
| O4 — where the code lives | skill `design-gate`: the exact signatures | the arc and its passing distance (`FiringSolution` left with `b32c5a84`), the terrain test (`BaseTanksEnvironment::ground_height`, `AbstractPhysicEngine::ray_cast`), the term in `TrainTankEnvironment::step` |
| O5 — a CSV column for the term | behaviour (training metric) | a column beside `r_hit` and `r_rcv` · none |
| O6 — the tactical training | training | T2 |

## Steps left

1. **→ T1, the removal test offline**: a script in `.claude/skills/rl-hypothesis/scripts/`
   (`pytest -q .claude/skills` green), on the existing exports of 570. No launch. Its method is
   written in `K570/probes/save_36_reward_ideas.md`: §3 the cells and the credit, §4 the offline
   $q$ and its two known answers (exported angles are in degrees), §5 the learning-phase saves.
2. O1, then O2 and O3 through the formulation gate, T1's figures first, one question per piece.
3. O4 and O5 through their gates. Code in `arenai_agent/src/core/`: the arc, the lead, the
   terrain test, the term; unit tests on known cases (clear flat shot, hill on the arc, target
   crossing at constant speed); `docs/ARCHITECTURE.md` and the decision row in the same commit;
   skill `final-check`.
4. The product's $q$ checked on 570 save_36 against the real shells with the probe (launch
   gate, minutes): AUC not under the offline 0.83.
5. O6: `git diff b32c5a84 -- arenai_agent arenai_model arenai_core` shows the term only; the
   developer launches.
6. Readings at the indices of T2 (skills `analyze-run`, `probe-checkpoint`, `game-match`); the
   verdict, refutation included, in the run's folder and in `docs/decisions.md`.

## Tests

Written before any code.

- **T1 — removal test, no training** (seconds). Exports of 570: saves 0 / 2 / 19 at side 500,
  save_36 on true poses. For $w$ in 0 / 0.05 / 0.07 / 0.25 / 0.5 / 1 / $\infty$: the mean pay of
  a shell, and the credit of the trigger's noise by level of $q$ (se inside a tank life, both
  parities of episodes). A value passes iff shots under $q$ 0.3 are charged beyond −2 se at
  saves 2 / 19 / 36, shots above $q$ 0.5 stay paid beyond +2 se at save_36, and the mean shell of
  saves 0 and 2 is paid 0 or more. Failing the last is the configuration of run 487. Scope:
  recorded policies.
- **T2 — tactical training**, single variable against 570 at equal index (rule to put through
  the training gate; durations from 570's save times, 27 k per save):
  - 60 k (≈ 2 h 15): `fire` at 0.3 /s or more (570: 0.84–1.06 at 20–120 k); under it the trigger
    is going out: stop.
  - save_9, ≈ 250 k (≈ 8 h): game match against 570 save_9, 16 tanks, sides 500 and 1000 — living
    tanks dry at 10 s under 570's 0.20 / 0.37 beyond both match-to-match sds, kills / tank not
    under it.
  - save_36, 985 k (≈ 27 h 20): game match against 570 save_36 led by side 1000 — tanks without a
    hit under 0.82 ± 0.08, kills / tank above 0.07 ± 0.07, living tanks dry at 30 s under
    0.40 ± 0.10.
- **Label check**: every reading ranks 570 save_36 (« que de près ») as the developer did.
