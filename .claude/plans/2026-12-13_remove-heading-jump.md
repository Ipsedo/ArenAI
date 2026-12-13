# Plan — remove the turret heading jump (back to the run 571 action space)

## Status

`validated`, 2026-12-13 (« Commiter le plan », execution « Dans cette session »).

- Decided by the developer (2026-12-13). Their message: « les actions en cap ça sent corriger vite
  fait les pb mais encore être un des tes coups de pansement […] on va devoir backtrack je sens ».
  Question put: « Jusqu'où revenir en arrière dans le code avant le prochain entraînement ? » —
  options: remove the heading jump alone / remove the heading jump and the cubic aim command /
  remove nothing now — answer: « Retirer le saut de cap seul (Recommended) ».
- Decided (2026-12-13), question put: « Quel préréglage livrer à la place ? » (options: 571 easy
  save_25 + medium save_36 / 571 save_48 alone / 572 save_15 alone) — answer, typed: « on vire les
  preset ».
- Not decided: the next tactical training (out of scope, G4).

## Why

- The heading jump (`canon_o`, fifth continuous action, `208829f2`; cubic response `60b3885b`) was
  a lever under test in run 573 (rule: save_48 game match, never read). G4: a default changed to
  test a lever is provisional until the game validates its run; a new tactical run starts from the
  last validated code.
- Run 573 save_16 (432 k), knowledge base
  `.claude/knowledge/runs/2026-12-12-22-31-38_ElMatador_train_573_ppo_liquid/probes/save_16.md`:
  - on target (best target < 5°, < 150 m, armed, n 25 032) the jump exceeds 5° on 0.311 of sampled
    decisions and 0.278 of mean (game) decisions ⟹ the gun holds ≈ 0.3 s; gun leaves an on-target
    enemy at 2.16°/decision (571: 1.02 / 0.73);
  - beyond 39.6° neither $\mu_o$ nor $\mu_x$ depends on the enemy's side (|corr| ≤ 0.07): the jump is
    a side-blind random walk;
  - game match s16 side 500: armed within 5° of a target 0.15 vs 0.20–0.33 (571 s48, 570 s19 / s36),
    tanks without a hit 0.52 vs 0.34–0.47.
- Environment audit of 2026-12-13 (same note, last section): the measured chain of the three
  symptoms (reserve emptied, poor far aim, panorama unused) runs through the shell rule and the
  reward (shots beyond 100 m hit 0.23–0.39 < 0.5, paid by the reward from ≈ 0.09; 0.69 of training
  decisions dry); the heading jump acts on none of its links.
- The cubic aim command $j = a^3$ on `canon_x` / `canon_y` (`b38d906d`, run 571) stays: its written
  aim criterion was met (yaw motion 0.34°/decision, within 1° 0.32 at 60–150 m at s32), no game
  gain measured; the developer chose to keep it.

## Design

Target state of the product code = the tree at `4e049d75^` restricted to what `208829f2` and
`60b3885b` changed, i.e. the action space of run 571 (`b38d906d`) with the default $\gamma$ 0.998:

- 4 continuous actions `dir_x, dir_y, canon_x, canon_y` (`ENEMY_NB_CONTINUOUS_ACTION = 2 + 2`), 2
  discrete `fire, zoom`;
- joystick of the canon $j = a^3$ on both canon axes, computed in `TorchAction::to_actions()`
  (restored), $a$ the tanh-Gaussian action; $\log\pi$, entropy and losses on $a$;
- `HeadingLead`, `HeadingLeadAgent` and their tests removed; `TorchAgent`, the four agents, the
  factory, `train.cpp` and the probes back to their pre-`208829f2` text.

```mermaid
flowchart LR
    net["actor: 4 continuous + 2 discrete"]
    conv["TorchAction::to_actions(): j = a^3 on canon_x, canon_y"]
    env["user_input: joysticks, fire, zoom"]
    lead["HeadingLead / HeadingLeadAgent (canon_o, 180 deg * o^3 per decision)"]
    net --> conv --> env
    net -.-> lead -.-> env
    classDef kept fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef gone fill:#FAECE7,stroke:#993C1D,color:#712B13
    class net,conv,env kept
    class lead gone
```

Legend: green = kept or restored (state of run 571); coral, dashed = removed by this plan.

Shared surfaces (G1): every signature returns to its exact pre-`208829f2` form — nothing new is
designed. Restored: `TorchAction::to_actions()` (`torch_types.h`), the `act` signatures of
`ppo`, `ppg`, `ppo_liquid`, `sac` agents and `torch_agent.h`, `tests_torch_types`. Removed:
`heading_lead.{h,cpp}`, `heading_lead_agent.{h,cpp}`, `tests_heading_lead.{h,cpp}`.

Mechanics: `git revert --no-commit 60b3885b 208829f2`, then restore `.claude/` to HEAD
(`git checkout HEAD -- .claude` and remove the two re-created plan files): the reverts must not
resurrect the deleted plans nor drop the knowledge-base text those commits added. No commit after
`208829f2` touched the code files concerned (checked: only `60b3885b`, `4e049d75` on
`*_hyperparams`, and the two preset commits on `docs/USAGE.md` / `agent_presets.cpp`).

## Validated pieces

- **P1 — remove the heading jump, keep the cubic aim command** (G3, 2026-12-13, « Retirer le saut
  de cap seul (Recommended) »). Scope stated in the option: back to the code of run 571; the 573
  saves stop loading.

- **P2 — no trained preset shipped** (G2, 2026-12-13, « on vire les preset »). `agent_presets()`
  (`arenai_desktop/src/core/agent_presets.cpp`) returns an empty list and
  `resources/trained_models/ppo_liquid/` is removed from the repository. Read as: the shipped
  presets go, the preset mechanism (`AgentPreset`, AI menu page, `load_preferences`) stays — removing
  it was not asked.

## Open pieces

- **P3 — behaviour of the game with no preset** (G2, cannot be asked before the code is read at
  execution): readers of the list are `arenai_desktop/src/game.cpp:62`,
  `gui/rml/pages/ai_page.cpp`, `core/user_preferences.cpp:214` (a saved preference naming a preset
  that no longer exists). If an empty list needs any visible change (empty selector, hidden block,
  default AI choice), put the options to the developer before coding it; a menu styling change needs
  the HTML mockup (CLAUDE.md, `arenai_desktop`).

## Steps

Ordered.

1. Revert as in **Design**; resolve `docs/USAGE.md` by hand if the preset lines conflict.
2. `docs/decisions.md`: status of the two 2026-12-12 rows (heading jump, cubic response of the
   jump) ⟹ `reverted`, plus one row dated 2026-12-13: heading jump removed, reason (holding
   broken, side-blind, off the measured causal chain), evidence tag
   `ev=60b3885b on=action,reward,episode,probe,match`.
3. Presets per P2 / P3: `agent_presets.cpp` (empty list), `git rm -r
   resources/trained_models/ppo_liquid`, `docs/USAGE.md` (preset lines), packaging scripts or CMake
   install rules naming `trained_models` if any (`grep -rn trained_models`).
4. Docs restored by the revert, re-read against the tree: `docs/ARCHITECTURE.md`,
   `docs/USAGE.md`, `docs/neural_architecture.md` (5 → 4 continuous outputs, no heading lead).
5. Knowledge base: `INDEX.md` line of run 573 — its checkpoints need a binary at `60b3885b`
   (5 continuous outputs); `game_labels.md` untouched.
6. Skill `final-check`.
7. Evaluators below.

## Evaluators

Written before the code (M1). Launches go through G7.

- **E1 — build and tests**: `final-check` green, `tests_torch_types` (cubic response of
  `to_actions`) back and passing.
- **E2 — code identity**: `git diff b38d906d -- arenai_agent/src arenai_agent/include arenai_model
  arenai_core` empty after the change (the $\gamma$ default went 0.998 → 0.9995 → 0.998 in between).
  Non-empty ⟹ list every hunk; anything that is not a comment is a deviation to report.
- **E3 — a 571 checkpoint behaves as recorded** (known answer, G7 question at execution: one
  deterministic probe, 571 save_48, side 500, 8 episodes, ≈ 7 min): hit / shell 0.42 ± 0.03 and
  tank-episodes that empty 0.53 ± 0.07 as in
  `outputs/train_571_ppo_liquid/probes/save_48_side500_det*` (probe note
  `runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/probes/save_48_sto_det.md`). Outside
  ⟹ the restored inference path differs from run 571's: stop.
- **E5 — game without preset** (manual, the developer): the desktop game starts, the AI menu opens
  and a match can be launched with no preset; a preference file naming « PPO Liquid (easy) » loads
  without error.
- **E4 — smoke** (free): a few minutes of `arenai_agent_train … ppo_liquid` into the scratchpad,
  no NaN, a save written, the probe reads it.

## Out of scope

- The cause named by the environment audit (reward pays far shots that drain the reserve; dry
  dead-end): no remedy here; the two environment levers on it (price of a missed shot in the
  reward, recharge rule) are refused in `docs/decisions.md` and only the developer re-opens them.
- The next tactical training (G4): the developer launches it; reference and decision rule to be put
  then.
- The cubic aim command, the spawn (all guns pointing north at the first decision), the
  one-frame lag plan (`.claude/plans/2026-12-08_model-matrix-fixed-step-lag.md`), the
  third-person collision camera lead.
