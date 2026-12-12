# Plan — trace the agent's problems to their root causes (run 571 save_48)

## Status

`in progress`, 2026-12-12 (step 1 done, M28). Handoff without a Feature: an investigation plan, no product code.

- Decided by the developer (2026-12-12, verbatim): « donc quels sont les différents problèmes et leur
  root causes ? on va créer un plan pour ça et les tracer ».
- Not decided: every remedy (each one is a
  formulation change, G3, with its removal test, `docs/rl_method.md` M6).

## Why

Run 571 (`ppo_liquid`, commit `b38d906d`, $\gamma$ 0.998, $\lambda$ 0.95, aim shaping $c$ 1), save_48
(1297 k). Knowledge base: `.claude/knowledge/runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/`
(`run.md`, `matches/save_48_dump_root_cause.md` sections M1–M27, `matches/save_48_reserve_origin.md`,
`probes/save_48_panorama_gradients.md`). Game match s48 (`matches/save_48.md`): dry within 10 s 0.24 / 0.30
at sides 500 / 1000, kills / tank 0.16 / 0.48, predicted not better than 570 s36.

Upper bound measured by interventions at inference (side 500 / 687, sampled, 32 tanks, one tank in four,
policy not retrained; effect vs policy tanks of the same episodes):

| intervention | hits / tank | return / tank | emptied | source |
|---|---|---|---|---|
| none (policy) | 5.2–6.7 | 0.5–1.7 | 0.44–0.59 | M26, M27 |
| yaw turned toward the off-field nearest until 15°, policy below | +3.3 (+4.2 se) | +1.7 (+3.8 se) | −0.03 | M26 |
| yaw + pitch laid, policy trigger | +16.5 (+23.6 se) | +7.9 (+21.9 se) | −0.08 (−1.8 se) | M27 |
| yaw + pitch laid, oracle trigger < 1° (side 687) | +15.1 (+28 se) | +7.5 (+24 se) | 0.00 vs 0.61 | M20b |

## Design — problems and causes

```mermaid
flowchart TD
  P1["P1 acquisition: off-field enemy not turned to<br/>nearest within 15°: 0.26 of decisions"]
  P2["P2 laying: in-view target not laid / held<br/>gun < 1° of a target < 150 m: 0.04"]
  C2b["C2 perception: fine yaw error not in the encoder<br/>read at 1.6–1.8° ≈ gun error (M28)"]
  P3["P3 trigger waste: off-axis shots<br/>0.23–0.26 of shots at 0.055 hit / shell"]
  P4["P4 dump: reserve emptied<br/>0.44–0.59 per tank-episode (train rules)"]
  C1["C1 loop: one decision's yaw noise undone in 1–3 s<br/>⟹ no credit at any horizon ⟹ no bearing gradient"]
  C3["C3 ? candidates: Bernoulli leak of a closed trigger,<br/>confident off-axis fire (unexplained)"]
  C4["C4 shell worth: kept shell buys ≈ 0.3 later hit<br/>⟹ break-even h* 0.09–0.20 ⟹ mid shots pay"]
  C1 --> P1
  C1 --> C2b
  C2b --> P2
  P1 --> C4
  P2 --> C4
  C4 --> P4
  C3 --> P3
  P3 --> P4
  classDef measured fill:#E1F5EE,stroke:#0F6E56
  classDef open fill:#FAEEDA,stroke:#854F0B,stroke-dasharray:4 3
  classDef symptom fill:#FAECE7,stroke:#993C1D
  class C1,C2b,C4 measured
  class C3 open
  class P1,P2,P3,P4 symptom
```

Legend: green = cause with every link measured; amber dashed = cause open (candidates); coral = symptom.
Arrows = causal link, measured (M15–M27) unless the node is amber.

- **P1 acquisition — root cause C1, measured (M22–M26).** Pixels carry the side (supervised 0.92 / 0.93 /
  0.81 at < 60 / 60–100 / 100–200 m, M22); resolution (M22), height fold (M23), camera placement (M21)
  ruled out. One σ of yaw noise turns the gun 0.9–1.7° toward the off-field nearest, undone within 1–3 s
  (`turn_credit_decomposition.py`, M25); $\hat A$, event GAE, event return to life end at $\gamma$ 0.998
  and 1 all within 2 se of 0 (M25); the panorama encoder's policy gradient toward the enemy is 0.3–0.7 %
  of an oracle's (`arenai_agent_panorama_gradients`, M24); a held turn pays (M26). Self-sustaining:
  encoder blind ⟹ mean blind ⟹ gesture undone ⟹ no credit ⟹ encoder blind. Not known: when the loop
  formed.
- **P2 laying — root cause C1 at fine scale, measured (M28).** Fine yaw error read at 1.59–1.82° from the head
  inputs, 1.59–1.71° from the main-view encoding (rule ≥ 1.2° ⟹ perception), ≈ the gun's median error 1.73–1.80°;
  the command follows what is read. Over-correcting servo ruled out (gain through the cube 0.67–0.87); reading at
  the head ruled out (encoding not better). One decision's yaw noise at 0–5° moves the gun 0.3–0.9° toward the
  target, gone by +10 decisions, credit within 1.8 se of 0 (sides 500 / 687) ⟹ no fine-bearing signal reaches the
  encoder; 570 §9: the same encoder reads 0.88° when trained supervised. Lead, unexplained: the pitch command
  ignores the error (gain 0.01–0.05 vs 570 0.95–0.99).
- **P3 trigger waste — root cause open.** Off-axis shots (≥ 5° or no target) 0.23 of a laid tank's shots
  vs 0.26 for the policy (M27): independent of the gun. Present in game (deterministic): 2.85 waste shots
  per tank at side 500 (M9; 570 s36 1.91); deterministic play halves the waste shots only (« Ruled out »
  table of the note). M16–M18: waste shots are 0.46–0.49 leak of a closed trigger over
  ≈ 100 decisions at 10 Hz (`p_fire` < 0.2), 0.33 confident and unexplained; `alpha_fire` at floor all run.
  The critic prices a wasted shell (0.054 ± 0.008 raw at 1 s, M16).
- **P4 dump — composite, downstream.** C4 measured (M15–M20b): the trigger follows the signal; a kept
  shell is worth little because P1 and P2 make few good shots. Laying at inference does not lower the
  emptied share beyond noise (−1.8 se, M27) because P3 persists and the trigger is not retrained.

Discarded levers (not re-proposed, M6): longer horizon for the turn credit ($\gamma = 1$ limit, M25); panorama
resolution / extra convolution under 100 m (M22); height fold (M23); camera placement (M21). Refused:
panorama mask supervision (`docs/decisions.md` 2026-12-01); training under oracle aim (2026-11-16); separate
aim credit (2026-11-24). Aim shaping $c$ 100 dumped the reserve (568, 2026-12-06).

## Validated pieces

- Order of attack (2026-12-12, « P2, P3, P1-histoire »): P2 laying, then P3 trigger waste, then P1 history,
  then P4 recomposition. Executed in a new session (« Nouvelle session »).

## Open pieces

- Each remedy, once its problem's cause is measured: G3, technical detail then one question per piece,
  removal test first.

## Steps

Every launch ⟹ G7 (duration, end time, prediction); known-answer run first, threshold calibrated on the
validated instrument before it is written (M27 lesson). Results go to the 571 knowledge notes (new M-section
in `save_48_dump_root_cause.md` + a `run.md` line); this plan's tables are updated with the verdict.

1. ~~P2 laying cause~~ — done 2026-12-12, M28 (`laying_signed_credit.py`, `servo_near_target.py --cubic`,
   `fine_error_readout.py` on `save_48_side500_sto_feat`).
2. **P3 trigger waste cause.** (a) Free: in the s48 game-match exports (`outputs/train_571_ppo_liquid/matches/
   save_48_side{500,1000}_tanks.csv`, deterministic), off-axis fire share by second; compare with the sampled
   probe ⟹ share due to sampling (leak) vs confident. (b) For confident off-axis fires (`p_fire` ≥ 0.5,
   best angle ≥ 5°): what is in view at those decisions (wreck angle, target just leaving alignment, nearest
   behind terrain) from existing probe columns (`wreck_angle`, `best_angle` history, `aim_p`). Rule written
   before reading (b), once (a) is known.
3. **P1 history (free, existing exports).** `turn_credit_decomposition.py` on 571 saves with sampled exports
   (`save_10_side300`, `save_24_side300`, `save_19_side500_truegeom`, `save_32_side500_truegeom`,
   `save_48_side300_sto`). Rule: off-field gesture persistence at +10 decisions and turn credit > 2 se at an
   early save, gone later ⟹ the loop formed during training (when); null at every save ⟹ present from the
   start of training. Then the same on `save_0` (random reference) if an export exists, else G7.
4. **P4 recomposition.** Once P2 and P3 have causes: state the dump as the composition, with the share of the
   emptying explained by each (waste shots vs mid shots at break-even), from the M3 / M9 shot classes.

## Evaluators

- Each step's rule above, written before its reading or launch.
- Global check of the cause map: the oracle ladder of **Why** (turn +3.3, laid +16.5, laid + oracle trigger
  never empties) must be reproduced by the causes: a cause that explains none of these gaps is not a root
  cause of the game symptom.
- Only the game judges a remedy (M7): a remedy's verdict is a game match, never these indicators.

## Out of scope

- Any remedy or training run (G3 / G4, after the causes).
- Runs other than 571 (570 is the reference only for laying instruments).
- The even / odd tank-index bias (M14 of the root-cause note), unless a step needs within-episode subsets
  (then alternate the subset, as M26 / M27 did).
