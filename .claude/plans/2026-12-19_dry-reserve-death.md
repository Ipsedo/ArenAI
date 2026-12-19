# Dry-reserve death in training

## Goal

Under train rules (`TrainTankEnvironment`, probes included), an enemy tank with no shell left and
no shell of its own in flight dies at once: death reward −1, counted as a suicide, removed from the
arena. The all-dry episode end is gone. A training of it is ready for the developer to launch,
with its decision rule written.

Origin: run 584 (stopped at save_6, 2026-12-19 18:19) fires its 10 starting shells by 2.3 s
(deaths censored), flat over s1–s5; the critic prices a kept shell at −0.002 (side 290) and 0.017
(side 425). Archive: `.claude/knowledge/runs/2026-12-19-11-05-12_ElMatador_train_584_ppo_liquid/probes/save_5.md`.

## Decided

| piece | gate | answer |
|---|---|---|
| remedy: death at empty reserve | formulation | yes (developer's choice among shell-cost candidates) |
| moment | formulation | when the tank has 0 shells and its shells in flight have landed (a last hit refunds 2 and saves it) |
| reward | formulation | −1, the death penalty, counted as suicide (no kill credited to anyone) |
| scope | behaviour | training only; in the game a dry tank stays alive |
| all-dry episode end | behaviour | removed; episodes end when every tank is dead or at `max_episode_steps` |
| `EnemyTank` surface | design-gate | `leave_arena()` → `retire()` (out of the fight, suicide); new `bool is_disarmed() const` (no shell, none in flight); `has_shells_in_flight()`, `can_still_hit()`, `may_be_hit_by()` leave the interface (the first private in `JoltEnemyTank`, the two others deleted); train env per frame: `if (tank->is_disarmed()) tank->retire();`; `BaseTanksEnvironment` out of arena → `retire()`; `probe/match.cpp` → `is_disarmed()` |
| CSV `dry` | behaviour | replaced by the share of the episode's deaths that are empty-reserve deaths (column `starved`) |

Formula: $r_t \mathrel{+}= -1 \cdot \mathbb{1}[n_t = 0 \wedge \neg \text{in\_flight}_t]$, done, next
value 0. Nothing else changes (hit reward, +2 shells per hit, cap 30, reserve input n/30).

## Open

1. **Training gate** — hypothesis, single variable vs reference 584, decision rule, stop, cost.
   Draft in Tests below; put to the developer once the code is checked.

## Steps left

1. ▶ Model (`arenai_model`): the validated `EnemyTank` surface; delete `can_still_hit()` and
   `may_be_hit_by()` (their only caller is the all-dry end) and their tests; tests for
   `is_disarmed()` (shell in flight that hits → not disarmed after landing).
2. Agent (`arenai_agent/src/core/train_environment.{h,cpp}`): kill the disarmed tanks each frame
   before `tick_frame` reads the reward; delete `are_all_dry()` and the truncation it sets; the
   validated metric change. `probe/match.cpp` follows the surface.
3. Docs: `docs/ARCHITECTURE.md` (episode end, death causes), `docs/USAGE.md` if a CSV column
   changes; the decision row in `docs/decisions.md` (D:60 and D:88 superseded on this point).
4. Skill `final-check`; a disposable smoke run in the scratchpad (a dry tank dies on the frame
   its last shell lands; episodes no longer end all-dry).
5. Training gate, then hand the binary and the command to the developer.

## Tests

- Unit: a tank at 0 shells with a shell in flight is not disarmed; after the shell lands without
  a hit it is; after a hit it holds 2 shells and is not.
- Smoke (scratchpad, never a result): per episode, every tank death at empty reserve has reward
  −1 on that step and no later step.
- Training decision rule (draft, to validate at the training gate): reference 584 at equal index,
  side 290 probes, 4 episodes. Restraint learned if at two consecutive saves the 10th shell is
  fired after 3 s (deaths censored) and armed off-axis p_fire < 0.5; trigger lost if armed aligned
  p_fire < 0.5 at save_2 or later. Random floor: firing breaks even at hit/shell ≈ 0.145, aligned
  random 0.15.
