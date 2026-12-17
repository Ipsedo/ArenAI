# Plan — measure the leads of the code audit before any fix

## Goal

Every open lead of `.claude/knowledge/comparisons/2026-12-17_code-audit-leads.md` has a verdict (established / within
noise / refuted) written in that note, and the remedies of the established ones are put to the developer through their
gates. No product change is made by this plan.

## Decided

- 2026-12-17, answer « Mesurer d'abord » to « Par quoi on commence ? »: every lead is measured before any fix,
  bugs included.

## Already settled (in the note)

Deterministic trigger threshold as the game-dump cause (refuted on trained saves), shell-on-shell hits (33 / 62 380),
under-terrain shells (0.6 % of shots), the pitch part of the « 2° off » (≈ ballistic superelevation), the critic's
value step after a shot (hit and miss not separated on 570 s36 below 8 decisions of flight).

## Steps left

Measurement code goes in `arenai_agent/probe/` (free); builds and runs over 1 min pass the launch gate, one question
for the batch. References: 570 save_36 (game reference) and 578 save_2 (current code, early), side 500.

1. ▶ **Yaw offset: lead on a moving target, or image gain of the chase camera.** Probe shots CSV gains, at fire:
   the aimed enemy's velocity across the gun axis, the camera's current distance to the canon pivot. Script: signed yaw
   at fire against the lead angle $v_\perp d / 250$ and against the camera factor $d/(d+20)$, by distance band.
   Area: `probe.cpp`, `.claude/skills/probe-checkpoint/scripts/`.
2. **Liquid state across an episode start inside a training chunk.** Tool `chunk_reset_check`: one rollout collected
   by `LiquidPpoCollector` from a checkpoint, then the trainer's chunked actor and critic forward before any optimiser
   step; per row $|\log\pi_{new} - \log\pi_{old}|$ and $|V_{new} - V_{old}|$, split « after a mid-chunk episode start,
   rank in the episode » / « other rows », fire rows apart. Area: `arenai_agent/probe/`, `CMakeLists.txt`.
3. **Clearance ray blocked by shells.** Unit test first: two tanks on flat ground, gun on the low arc, fire; aim
   potential before and after the shot, blocker named. Then probe columns at each fire: Φ at t and t+1..t+4, and whether
   the clearance blocker is a shell; on 578 save_2 (its reward carries the potential, c = 1). Area: `arenai_core/tests`,
   `probe.cpp`.
4. **Zoom wandering.** Probe CSV gains the FOV per decision. 578 save_2 sampled with `--zoom policy`, `on`, `off`;
   570 save_36 the same. Read |yaw| at fire, hit per shell, swing per decision.
5. Write each verdict in the note and its INDEX line; then the remedy gates (Open).

## Tests (decision rules, written before the code)

| step | known answer first (stop if not met) | established if | refuted if |
|---|---|---|---|
| 1 | a target at rest: lead angle 0 | signed yaw vs lead slope in [0.5, 1.5], ≥ 3 se, at 50–150 m | slope within ±2 se of 0 |
| 2 | rows with no episode start in their chunk: $\lvert\log$ ratio$\rvert$ < 1e-4 | median $\lvert\log$ ratio$\rvert$ > 0.2 (the clip) on the first 5 decisions after a mid-chunk start | median < 0.05 on those rows |
| 3 | unit test: Φ falls to the high-arc value after the shot, returns when the shell is excluded | ≥ 5 % of aligned shots (< 2°, < 100 m) with Φ(t+1) − Φ(t) ≤ −0.3 by a shell blocker | < 1 % |
| 4 | `--zoom on` FOV constant at the zoomed value | 578 s2: hit per shell `on` − `policy` > 2 points (noise ±1) and \|yaw\| lower | difference within noise |

Noise floors: hit/shell ±1 point; a probe ratio unreliable under ~300 decisions in its cell.

## Open (after the measurements, each with its gate)

| lead | gate | options |
|---|---|---|
| chunk reset (if step 2 established) | behaviour (loss) | reset the state at episode starts in the chunk forward · chunks cut at episode starts |
| shell-blocked clearance (if step 3 established) | formulation (reward) | exclude shells from the ray · exclude the shooter's own shells only |
| dry tail, 83 % dry decisions | formulation (episode) | shell lifetime bound to the arena · cut when no tank is armed and no shell can still land on a tank · unchanged |
| credit through flight time | formulation (credit) | landing pay credited to the fire step · shells in flight in the critic's input · unchanged |
| random palette per item | formulation (input production) | one colour per class (terrain, tanks, decor) · random per class · unchanged |
| zoom (if step 4 established) | action domain | zoom as a held state · zoom observed in the proprioception · zoom removed |
| light space, zero-depth contacts, shell-on-shell, under-terrain spawn | behaviour | fix as one batch · leave |
