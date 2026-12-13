# 571 save_48 — why the gun does not close the last 3° (2026-12-13, existing exports, nothing launched)

Question (developer, « Oui, mesure »): after the miss-cost removal test (573 `probes/save_16.md`) a gun 2–5° off its target is
still ≈ 3° off 1 s and 3 s later. Budget written first: no launch, readings < 1 min, stop at a named link or after three
readings. Exports `outputs/train_571_ppo_liquid/probes/save_48_side500_{det,sto}` (8 episodes each, side 500, 32 tanks) and
`save_48_side500_sto_feat`. Scratch `lay2.py`, `lay3.py`; committed `fine_error_readout.py` (31 s).

Population: armed, step ≥ 10, nearest = best-aligned living enemy (so the tracked target is unambiguous), same target at the
next decision (distance change < 1.5 m), 60–250 m, |pitch| < 8°. Command step = $18°\,a^3$ ($a$ = `act_canon_x`), « toward » =
its sign closes the yaw error. Shell path = low ballistic arc against the height map (`fire_line_clearance.py` geometry).

Ruled out, deterministic export:
- **Target and chassis drift**: median 0.07–0.14° per decision in the gun frame (≈ 1°/s).
- **Actuation**: realised gun turn = 0.88 × commanded step, corr 0.98 (sampled 0.92).
- **Turret speed**: 18° per decision available, 1.8–5° needed.

Terrain (environment fact, same order as 570 §6): the shell path to that target is blocked on 0.18 of decisions at 60–100 m
and 0.40 at 100–250 m (sampled 0.16 / 0.48); on blocked targets the command is toward on 0.48–0.58 = chance — the policy
does not lay on a target it cannot reach. Far-aim counts on « the nearest » mix reachable and unreachable targets.

Reachable targets only (clearance > 1 m), deterministic (sampled in brackets):

| distance | yaw error | n | command toward | closing commanded, median °/dec | needed ° | error 1 s later, median | within 1° 1 s later |
|---|---|---|---|---|---|---|---|
| 60–100 m | 1–3° | 867 | 0.54 (0.61) | +0.00 (+0.02) | 1.9 | 2.7° | 0.17 |
| 60–100 m | 3–10° | 683 | 0.73 (0.73) | +0.63 (+1.54) | 4.6 | 3.2° | 0.14 |
| 100–250 m | 1–3° | 292 | 0.60 (0.56) | +0.01 (+0.01) | 1.8 | 2.3° | 0.27 |
| 100–250 m | 3–10° | 290 | 0.80 (0.68) | +2.29 (+1.90) | 5.0 | 3.3° | 0.18 |

- **Named link**: beyond 3° the command turns toward the target and closes; under 3° it is null in the median and blind to the
  side (0.54–0.60, chance 0.50). The gun stops ≈ 3° short; from 0–1° it is back at 1.5° a second later (all targets).
- Where 3° sits: hit / shell by gun-to-target angle at the shot, deterministic, 60–100 m: 0.80 / 0.69 / 0.60 / 0.38 at 0–1 /
  1–2 / 2–3 / 3–5° — a shot 2–3° off still clears the reserve's 0.5; 100–150 m: 0.61 / 0.59 / 0.26 / 0.09; 150–250 m:
  0.66 / 0.51 / 0.28 / 0.11. The stop is where the 60–100 m shot stays sustaining (reading, not an established cause).
- **What the aim head receives** (`fine_error_readout.py`, sampled feat export, rule written in the script: head-input yaw
  RMSE ≥ 1.2° at 100–150 m ⟹ the error is not there; controls met: shuffled R² 0.00, μ from head inputs R² 1.000): yaw RMSE
  1.59 / 1.62 / 1.82 / 2.13° at 0–60 / 60–100 / 100–150 / 150–250 m for a target sd of 2.03–2.17° (R² 0.39 / 0.42 / 0.30 /
  0.03); pitch 1.49 / 1.04 / 1.20 / 1.39°. **Rule met: not there** — beyond 150 m the head inputs carry nothing of the side
  within 5°. The command follows what they carry (corr(μ, decoded) −0.49 to −0.65). Same level as 570 s36 before the cubic
  command (1.5°, R² 0.45–0.47): the cubic command quietened the gun, not the reading.
- With 570 §11 (the same frames train a from-scratch encoder to 0.88°): the image carries the fine error, the vision trained
  by the reward does not extract it. The remaining link is on the learning side; no environment link survives
  (drift, actuation, speed, terrain measured).
- Scope: one run, one save, train rules; exported errors carry the one-frame gun lag (≈ 0.1° for this gun's 0.3°/dec motion).

## Leads outside the network (2026-12-13 late; the developer: « on ne touche plus au réseau de neurones […] Cherche d'autres trucs »)

Prior chain reused, not re-measured: 570 `probes/save_36_far_cause.md` §17–§19 — under 100 m the event reward is flat inside
± 2° of yaw (hit 0.75 / 0.72 / 0.73 / 0.75 at 0–0.5 / … / 1.5–2° at 60–100 m), so nothing in the signal asks for a finer
yaw at the trained distances; §18: opening the far sides does not tighten it (s56 / s72); §20 lead L2 (shot dispersion
with gun speed) is moot since the cubic command (gun motion 0.3°/dec).

Candidate tested: **hit paid by its precision** — hit reward × $w(\rho)$, $\rho = d\,\sin(\text{gun-to-target angle at the
shot})/3.75\,\text{m}$ (aim-line offset at the target over the tank half-size; proxy: the exported `group_miss` of a hit is
3–7 m whatever the aim, it measures the hull surface to the chassis origin), $w$ normalised to mean 1 over hits (mean hit
reward unchanged). Scratch `graded_hit.py` on `save_48_side500_sto_feat` (32 ep., sampled), 1.3 s. Rule written before the
reading: signal present iff the credit of a fine correction toward the target is ≥ +2 se at 60–100 m and above today's.

Reward of a shot by gun error at the shot, target < 100 m (0–1 / 1–2 / 2–3 / 3–5°): today 0.379 / 0.359 / 0.313 / 0.241;
graded ($w = 1-\rho$) 0.867 / 0.534 / 0.230 / 0.068; limit (inner quarter only) 2.149 / 0.073 / 0.012 / 0.005. Target
100–250 m: today 0.264 / 0.222 / 0.120 / 0.065; graded 0.445 / 0.091 / 0 / 0.

Credit of a fine correction (slope of the 3 s critic-free return on the turret exploration noise signed toward the target,
per sd; armed, nearest = best-aligned, same target; mean of per-episode slopes):

| cell | n | today | graded | limit |
|---|---|---|---|---|
| 60–100 m, error 1–3° | 4 065 | +0.069 (+2.4 se) | +0.124 (+3.4 se) | +0.226 (+3.9 se) |
| 60–100 m, error 3–6° | 2 093 | −0.077 (−2.0 se) | −0.080 (−1.5 se) | −0.085 (−1.1 se) |
| 100–250 m, error 1–3° | 1 725 | −0.031 (−1.5 se) | −0.037 (−1.5 se) | −0.066 (−1.6 se) |
| < 60 m, error 1–3° | 1 787 | +0.004 (+0.1 se) | −0.024 (−0.4 se) | +0.028 (+0.2 se) |

- Rule met at 60–100 m (× 1.8, limit × 3.3). **No effect at 100–250 m nor under 60 m** ⟹ partial: by M6 the lever does not
  pass on every population of the symptom; reported as a lead, not put as an option. Whether a yaw reading sharpened at
  60–100 m carries to far targets is a learning claim no replay decides.
- The negative credit at 3–6° (turning toward the tracked target is credited against, today and graded) is not explained.
- Not re-opened: curriculum toward far sides (570 §18), miss cost (573 note), resolution / zoom (570 §10–§11: not the bound).
