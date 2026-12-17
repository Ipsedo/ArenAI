# Plan — end the training episode when no shell in flight can still reach a tank

## Goal

A training episode ends when no living tank is armed and no shell in flight can still reach a tank, by the ballistic
criterion below; `docs/decisions.md` carries the rule; the probe on 578 s2 shows the dry tail gone without a lost hit.

## Decided

- 2026-12-17, formulation gate (episode), principle: the episode ends when no tank is armed and no shell in flight can
  still reach a tank; replaces the 2026-12-01 rule's wait for every shell in flight (`docs/decisions.md` row
  2026-12-01). Evidence: 578 s2, 62 % of living decisions after the last armed tank, last hit always before
  (`comparisons/2026-12-17_code-audit-leads.md`).
- 2026-12-17, formulation gate (episode), criterion: ballistic prediction. A shell (position $p$, velocity $v$, no
  damping, gravity $g$) can still reach a tank when $\exists i, \tau \in [0, \tau_{end}]$:
  $\lVert p_{xz}(\tau) - c_{i,xz} \rVert \le r + s\tau$, $p(\tau) = p + v\tau - \frac12 g\tau^2 \hat y$, $c_i$ a living
  tank, $r$ its radius; the disc grows with $s$, the tanks' top speed; $\tau_{end}$ = the shell's remaining life or its
  fall below the lowest terrain height, whichever comes first (no terrain ray cast).
- 2026-12-17, behaviour gate (value of $s$): read from the tank's physics, no hand-set figure.

## Open (each with its gate)

| piece | facts in the code | gate |
|---|---|---|
| $s$ from the physics | wheel motor target `WHEEL_RADIAL_VELOCITY` = 5π rad/s (`constants.h`), torque limit 2e4 (`wheel.cpp:49`), wheel scale `scale × (1.3, 1.1, 1.1)` on `obj` geometry (`jolt_tank.cpp:51`); observed 578 s2: max 9.4 m/s, p99 5.4 m/s (0.94 / 0.54 m per decision at 10 decisions/s) | formulation: $s = \omega_{max} \cdot$ wheel radius, the radius read where |
| $r$ | the tank's horizontal extent | formulation: chassis bounding radius or all parts' |
| lowest terrain height | `arena_terrain_` AABB: `position.y ∓ scale.y / 2` (`environment.cpp:183`) | formulation: AABB bottom (conservative) or the height map's minimum |
| where the criterion lives | `are_all_dry` (`train_environment.cpp:449`) asks `has_shells_in_flight()` of each tank (`jolt_enemy_tank.cpp:303`); shells tracked by the tank | design gate (skill `design-gate`): the exact signatures |
| `arenai_agent_match` end `all_dry` (`match.cpp:456`) | ends when no enemy is armed, shells in flight ignored | behaviour: unchanged (game rule) or the same criterion |

## Steps left

1. ▶ Put the Open pieces to the developer, one question per piece.
2. Code the criterion and its unit tests (`arenai_*/tests`): a shell flying out of every disc is not counted, a shell
   falling on a tank is, a shell below the lowest terrain is not. Skill `final-check`.
3. Row in `docs/decisions.md` replacing the 2026-12-01 end rule; `docs/ARCHITECTURE.md` if a shared surface moves.
4. Test below, then the developer launches the next training.

## Tests

- Probe 578 s2, side 500, same episodes count as `save_2_side500` (4), binary at the new commit (launch gate):
  rows after the last armed tank ≤ 5 % of living rows (now 61.8 %); hits per episode within noise of the old export
  (no hit cut). Fails ⟹ back to the developer, criterion redrawn.
