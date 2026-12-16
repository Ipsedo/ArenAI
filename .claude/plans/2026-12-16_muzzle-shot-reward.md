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
- $w$: weight of the muzzle term, in reward units (a hit pays $H$ 0.42–0.49 on 570's probe
  exports).

Base and reference: `b32c5a84`, 570 save_36 (plan `2026-12-15_run-575-game-roots.md`).
`K570` = `.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`.

## What is known

- The root addressed is the unpriced shell: the event reward credits the good shot and does not
  charge the bad one (`K570/probes/save_36_reward_batch.md`). The muzzle term reaches the trigger
  alone (opening burst, off-axis and far shots, dry tanks); neither the turn toward a flank enemy
  nor the fine lay is credited by it at saves 0 / 2 / 19 / 36
  (`K570/probes/save_36_reward_ideas.md`).
- The removal test of the weight, on 570's exports at side 500
  (`K570/probes/save_36_muzzle_weight.md`, script `muzzle_shot_removal.py`): no constant $w$
  among 0 / 0.05 / 0.07 / 0.25 / 0.5 / 1 / $\infty$ passes. The shot under $q$ 0.3 is charged
  beyond −2 se at saves 2 / 19 / 36 from $w$ 0.25 (all episodes) or 0.5 (each parity), at save_36
  alone at 0.05 / 0.07; the mean shell is paid 0 or more up to $w$ 0.007 at save_0, 0.079 at
  save_2, 0.069 at the training's own start (CSV 0–20 k, side 292); the shot above $q$ 0.5 stays
  paid at every weight. Saves 2 and 19 hold 4 episodes.
- Relatives trained: runs 487–490, event reward + a cost $C(1 - \varphi)$ at the fire decision
  ($C$ 0.03–0.09, $\varphi$ on a static target): trigger out at 27 k (487) and 162 k (488), flat
  at 0.41–0.54 (489, 490); removed 2026-11-07, « the level follows the sign of the mean shot ».
  Conditions since changed: gun laying, image lag, panorama, game shell rule.
- $q$ computed offline on 570 save_36 (true poses) from the passing distance of the arc and the
  terrain: held-out AUC 0.828 on the real shells, calibrated within 0.01. Hit / shell of a clear
  arc by passing distance: 0.75 / 0.74 / 0.70 / 0.55 / 0.42 / 0.24 / 0.12 at 0–1 / 1–2 / 2–3 /
  3–4 / 4–6 / 6–8 / 8–12 m, 0.03–0.08 beyond; a blocked arc 0.08 (0.23 of the shells).

## Decided

- The event terms stay: hit, kill, received damage, death (developer, 2026-12-16, in chat).
- $q$ accounts for the terrain (same).

## Open

| piece | gate | options |
|---|---|---|
| O1 — re-opening the price on the shot | the developer's typed imposition (`docs/decisions.md`, rows 2026-11-07, 2026-11-09, 2026-12-13); it also sets aside, for this piece, the frame of 2026-12-15 « sans biais d'aditivité »: the reward is the base's plus a term | typed · not typed (the plan is deleted) |
| O2 — the weight $w$ | formulation | a constant at 0.07 or under (charges the shot under $q$ 0.3 at save_36 alone; the mean shell of save_0 is paid under 0 from 0.007) · a constant from 0.25 (charges it at saves 2 / 19 / 36; the mean shell of saves 0 and 2 is paid under 0, the configuration of run 487) · the developer's · the remedy recorded as refuted on its removal test (the plan is deleted) |
| O3 — the form of $q$ | formulation | a step: 1 when the arc is clear and passes within a radius of the target, else 0 · a fixed curve of the passing distance · the developer's; the target is the enemy the arc passes closest to |
| O4 — where the code lives | skill `design-gate`: the exact signatures | the arc and its passing distance (`FiringSolution` left with `b32c5a84`), the terrain test (`BaseTanksEnvironment::ground_height`, `AbstractPhysicEngine::ray_cast`), the term in `TrainTankEnvironment::step` |
| O5 — a CSV column for the term | behaviour (training metric) | a column beside `r_hit` and `r_rcv` · none |
| O6 — the tactical training | training | T2 |

## Steps left

1. **→ O1**, then O2 and O3 through the formulation gate, the removal test's figures first, one
   question per piece. A weight or a form outside the tested ones is replayed with
   `muzzle_shot_removal.py` before its gate.
2. O4 and O5 through their gates. Code in `arenai_agent/src/core/`: the arc, the lead, the
   terrain test, the term; unit tests on the known cases of
   `.claude/skills/rl-hypothesis/tests/test_muzzle_shot_removal.py` (clear flat shot, hill on the
   arc, target crossing at constant speed); `docs/ARCHITECTURE.md` and the decision row in the
   same commit; skill `final-check`.
3. The product's $q$ checked on 570 save_36 against the real shells with the probe (launch
   gate, minutes): AUC not under the offline 0.83.
4. O6: `git diff b32c5a84 -- arenai_agent arenai_model arenai_core` shows the term only; the
   developer launches.
5. Readings at the indices of T2 (skills `analyze-run`, `probe-checkpoint`, `game-match`); the
   verdict, refutation included, in the run's folder and in `docs/decisions.md`.

## Tests

Written before any code.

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
