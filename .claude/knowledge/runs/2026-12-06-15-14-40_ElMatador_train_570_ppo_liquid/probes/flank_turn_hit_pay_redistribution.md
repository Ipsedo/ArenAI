# Hit pay handed back to the decisions that closed the angle, replayed on 570 (2026-12-16)

Removal test T1 of plan `2026-12-16_dense-reward`, correction A of the flank turn as stated by the developer:
« A avec tourelle et canon et selon la vraie trajectoire de l'obus qui tient compte du relief ». Instrument
`.claude/skills/rl-hypothesis/scripts/hit_pay_redistribution_replay.py` (8 s, no launch), exports side 500 saves
9 / 19 / 36 / 56, cells of `dense_candidates_replay.md` (turn, fire) and `judge_positive_control.md` (corrected lay).
Known answers met: run's reward aligned < 100 m +2.8 se, 20° off +0.5 se; oracle passes turn and corrected lay one step
at save_19.

**A fails all three cells of the rule: the turn is not credited above the run's reward, the fine lay is not credited,
and the aligned shot under 100 m loses its credit (save_36 +3.8 → +1.5 se, save_19 +0.7 → −1.4 se).**

$$r_s \leftarrow r_s + 3\delta_k \frac{\max(0, e_s - e_{s+1})}{\sum_{u \in W_k} \max(0, e_u - e_{u+1})},\ s \in W_k$$

$k$ a shell landing on an enemy, $\delta_k$ its landing decision's hit pay split between the hitting shells landing
there, $W_k$ the 30 decisions of the tank life before its firing decision $f$, $e_s$ the 3D angle between the gun axis
(turret and gun, rebuilt from the chassis attitude) at $s$ and at $f$ (the trajectory that hit: relief, gravity, lead),
$e_f = 0$; the pay leaves the landing decision; kept there when no decision closed the angle (6–22 shells per save).

## Credit, λ-return (turn, fire) and one step (lay*), all / even / odd episodes, se

| cell | save_9 run → A | save_19 run → A | save_36 run → A | save_56 run → A |
|---|---|---|---|---|
| turn 0–60 | +0.6 → +0.2 | −1.3 → −0.2 | −0.6 → −1.3 | +2.0 → +1.9 |
| turn 60–100 | −0.8 → −0.7 | +0.2 → +0.4 | +2.1 → +1.7 | +0.2 → +1.1 |
| turn 60–100 held | +0.2 → −0.0 | +0.3 → +0.5 | +2.5 → +2.6 | −0.2 → +0.5 |
| turn 100–150 | +0.1 → +0.1 | −1.2 → +0.1 | +0.2 → +1.3 | −0.2 → +0.8 |
| lay* 0–60 | +2.8 → +2.5 | −2.1 → −0.2 | +0.4 → +1.3 | +0.4 → +1.3 |
| lay* 60–100 | −0.0 → +0.2 | +0.5 → +2.4 (+3.0 / +0.2) | −0.1 → −0.4 | −0.4 → +1.4 |
| fire aligned < 100 m | +2.8 → −1.7 | +0.7 → −1.4 | +3.8 → +1.5 | +0.3 → −1.8 |

Oracle income on the same cells: turn +1.9 to +8.4 se, lay* one step +3.5 / +5.8 at save_19.

## Why

- Half the hits follow a gun turn of 30° or more inside their window (0.51 / 0.51 / 0.44 at saves 9 / 19 / 36): the
  flank turns are paid by A, yet the turn's noise gains no credit — on the λ-return the pay moves only a few decisions
  earlier inside the horizon the return already spans (γλ = 0.948 per decision).
- The closing is the turret's: median turret share of the 3D closing 1.02 at every save.
- The firing decision receives no share and the pay now precedes it: the trigger's return no longer contains the hit,
  hence the aligned shot's lost credit.

## First form (flag `--flat`, 43 s): flat heading toward the enemy hit, window up to the landing

$e_s$ the flat angle between the gun's heading and the bearing of the enemy hit (the living enemy whose bearing at the
firing decision is nearest the gun's heading), $W_k$ the 30 decisions up to the landing. **Fails the same three cells**:
turn 0–60 / 60–100 at save_36 −1.2 / +2.1 se (even +1.1), fire aligned < 100 m +3.8 → +1.5 (save_36), +0.7 → −1.3
(save_19); lay* 60–100 one step passes at save_19 (+4.7 / +4.0 / +2.5) and not at save_9 (+1.0 / +2.3 / −1.2). The
firing decision and the flight decisions close no angle: the pay still leaves the trigger's return.
