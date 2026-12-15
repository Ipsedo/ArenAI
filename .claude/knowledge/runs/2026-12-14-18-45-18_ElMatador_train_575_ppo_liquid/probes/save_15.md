# Run 575, save_15 — the bell's shape read across saves 0 / 2 / 9 / 11 / 15 (side 500)

| | |
|---|---|
| save | save_15, index ≈ 405 k, frontier bin 1 (sides 290–370 trained; side 500 never seen) |
| binary | `build/arenai_agent/arenai_agent_probe` built 2026-12-14 18:28 (dated `7ce5c712`, pays the run's reward, see `save_2.md`); `--force` |
| setup | side 500, 32 episodes (saves 0 and 2: 8), 32 tanks, sampled actions, economy 10 / 2 / 30, CUDA, GPU shared with training 575; save_15 08:12–08:23 (2026-12-15) |
| asked | by the developer: « conclure s'il faut changer le shape de la cloche » |

Summary line of save_15: hit / shell 0.265, first empty reserve 7.9 s, emptied 0.773 (by 10 s 0.478, by 30 s
0.727), disarmed 0.538, turret < 5° 0.390, armed p_fire ≥ 20° off axis 0.104, σ canon x / y 0.224 / 0.135, mean μ
canon x / y +0.143 / +0.018; hit / shell 0.66 / 0.43 / 0.13 / 0.11 / 0.12 at 0–60 / 60–100 / 100–150 / 150–250 /
≥ 250 m.

## Instrument and predictions

`.claude/skills/probe-checkpoint/scripts/bell_shape_reading.py`: the miss $m$ of the virtual shell at the start of a
decision, recovered from $w R(m)$ of the previous one; bands top 0–1 m, shoulder 1–3 m, foot 3–6 m, well 6–32 m,
floor (≥ 32 m or nobody in sight); rows step ≥ 10, landing decisions left out; per-episode mean ± se. $R$ =
0.88 / 0.61 / 0.32 / 0.003 / −0.09 at 1 / 2 / 3 / 6 / 32 m; its slope is 0.22 / 0.29 / 0.30 per metre at 1 / 1.6 /
2 m (maximum at 2 m) and 0.12 at 0.5 m.

Written before the readings of saves 11 and 15 (chat, 2026-12-15 07:20):

| shape piece | prediction if it limits |
|---|---|
| top too flat | on the target the gun stays on the shoulder, 1–3 m, without tightening from save to save |
| peak too narrow | decisions pile up at 6–32 m without leaving inward faster than untrained |
| negative well too strong | the trigger closes even on the target; the idle player is never hit |
| flat far floor | the gun turns toward an off-field enemy on the slope only (`save_9.md`) |

## Where the gun sits, and whether it climbs

| | save_0 | save_2 | save_9 | save_11 | save_15 |
|---|---|---|---|---|---|
| decisions under 3 m (top + shoulder) ↑ | 0.011 | 0.064 | 0.190 | 0.185 | 0.187 |
| of which under 1 m ↑ | 0.142 ± 0.033 | 0.146 ± 0.016 | 0.216 ± 0.012 | **0.245** ± 0.012 | 0.240 ± 0.012 |
| median miss under 3 m (m) ↓ | 2.08 ± 0.07 | 2.01 ± 0.06 | 1.66 ± 0.04 | **1.58** ± 0.04 | 1.62 ± 0.04 |
| top ⟹ outside the top 1 s later ↓ | 0.93 | 0.84 | 0.62 | 0.55 | **0.50** ± 0.02 |
| well 6–32 m: share of decisions | 0.423 | 0.454 | 0.266 | 0.191 | 0.209 |
| well ⟹ a closer band 1 s later ↑ | 0.041 ± 0.006 | 0.131 | **0.212** ± 0.006 | 0.210 ± 0.008 | 0.199 ± 0.008 |
| floor: share of decisions ↓ | 0.538 | **0.384** | 0.437 | 0.541 | 0.498 |
| floor ⟹ off the floor 1 s later ↑ | 0.056 ± 0.003 | 0.123 | **0.149** ± 0.005 | 0.094 ± 0.004 | 0.126 ± 0.006 |

## Does the trigger follow the bell (armed decisions)

| band | p_fire s9 | p_fire s11 | p_fire s15 | share with p > 0.5, s15 | shots share / hit per shell, s15 |
|---|---|---|---|---|---|
| top 0–1 m | 0.795 | 0.879 | 0.822 | 0.859 | 0.05 / 0.70 |
| shoulder 1–3 m | 0.700 | 0.805 | 0.708 | 0.729 | 0.18 / 0.61 |
| foot 3–6 m | 0.498 | 0.594 | 0.477 | 0.468 | 0.15 / 0.33 |
| well 6–32 m | 0.239 | 0.256 | 0.157 | 0.085 | 0.26 / 0.12 |
| floor | 0.185 | 0.170 | 0.100 | 0.033 | 0.36 / 0.03 |

- Missed shells fired from the well or the floor: 0.88 / 0.78 / 0.79 / 0.76 of the misses at saves 2 / 9 / 11 / 15
  (shots with a bell state at fire, 0.65–0.67 of all shots; the rest leave before step 10 or on a landing decision).
- Landed shell bell: mean pay per shot −0.068 / −0.042 / +0.046 / +0.058 / +0.066 at saves 0 / 2 / 9 / 11 / 15;
  landing decisions paid below zero 0.96 / 0.89 / 0.70 / 0.68 / 0.64.

## Off-field turn, floor against slope (nearest beyond 22.5°, °/decision toward it)

| | save_9 | save_11 | save_15 |
|---|---|---|---|
| floor | 0.126 ± 0.021 | 0.096 ± 0.024 | 0.103 ± 0.022 |
| slope | 0.117 ± 0.039 | 0.223 ± 0.029 | 0.175 ± 0.037 |
| floor − slope, paired | +0.009 ± 0.039 | −0.127 ± 0.039 | −0.072 ± 0.053 |
| floor − slope, gun above −5° only | +0.056 ± 0.059 | −0.005 ± 0.062 | −0.038 ± 0.064 |
| floor, gun below −20° | +0.045 ± 0.065 | −0.036 ± 0.033 | −0.125 ± 0.246 |

Low gun across saves (relative elevation under −20°): 0.012 / 0.122 / 0.313 / 0.077 of decisions at saves 2 / 9 /
11 / 15; still below 5 s later 0.41 / 0.71 / 0.77 / 0.76; mean command there +0.01 / +2.63 / +2.95 / +3.98 °/decision
downward (`save_11.md`).

## Verdict per shape piece

- Top too flat: **refuted**. The share under 1 m and the median miss stop moving from save_9 to save_15
  (0.216 → 0.240, 1.66 → 1.62 m over 162 k), but the gun stalls at 1.6 m, where the bell's slope is 0.29 per metre,
  97 % of its maximum: the place it stays on is the steepest of the bell, not a flat one.
- Peak too narrow: **refuted**. The well empties (0.42 → 0.19–0.27 of decisions) and is left inward five times as
  often as untrained (0.20–0.21 vs 0.041).
- Negative well too strong: **refuted**. The trigger is ordered by the bell at every save (0.82–0.88 at the top,
  0.10–0.17 on the floor) and the idle player is hit in game (`../matches/save_15.md`).
- Flat far floor against the yaw turn: **refuted** on the decisions with the gun above −5° at saves 9, 11 and 15.
  The contrast of save_11 (−0.127 ± 0.039) is carried by the low-gun decisions, which sit on the floor and do
  not turn.
- Left standing, cause not established: the low gun. It is absorbing, sits where the bell is flat, is not paid,
  and its entry rate moves from save to save (0.01 → 0.31 → 0.08).
- Left standing, outside the shape: three quarters of the wasted shells leave from the well or the floor, where
  the bell already pays them below zero and the trigger is at 0.10–0.26.
- Scope: train rules, sampled actions, side 500 never trained, one seed; the three changes of 575 are confounded
  (G5 imposed), so nothing here is attributed to the virtual shell alone.

## Lay by target distance, and the sampling noise

`.claude/skills/probe-checkpoint/scripts/lay_by_distance.py`: enemy closest to the gun axis within the zoomed field
(22.5°), gun above −20°; median straight-line angle off the axis, mean over episodes (probe, sampled) or matches
(game, deterministic), side 500. The geometry readers are one physics frame late (≈ 1° on a moving gun) in every
column alike.

Rivals written before the reading for the unfinished lay: the bell sets it (error constant in metres, so shrinking
in degrees with the distance); the sampling noise sets it (smaller in the deterministic game); an angular limit
(constant in degrees, miss growing with the distance).

| enemy at | 575 s15 probe | 575 s15 game | 574 s11 probe | 574 s11 game | 575 s0 probe (untrained) | hull half-width seen |
|---|---|---|---|---|---|---|
| 0–60 m | 2.5° | 2.6° | **1.4°** | 3.3° | 10.1° | 4.5° |
| 60–100 m | 2.2° | 2.6° | **1.3°** | 2.0° | 10.5° | 2.7° |
| 100–150 m | 4.8° | 4.9° | **2.2°** | 3.8° | 9.9° | 1.8° |
| 150–250 m | 7.2° | 8.4° | 6.4° | **5.1°** | 7.1° | 1.1° |
| ≥ 250 m | 5.5° | 8.8° | 4.9° | 8.3° | 4.8° | 0.6° |

- Median miss (distance × angle) of 575 s15, probe: 1.6 / 2.9 / 8.7 / 24.4 / 32.7 m by band.
- Sampled minus mean turret rotation, rows under 5° (°/decision): 575 s15 0.55 / 0.74 / 1.44 / 2.17 / 2.26; 574 s11
  0.29 / 0.39 / 0.61 / 0.86 / 0.99.
- In the deterministic game, rows under 5°: turret command under 0.05 (a rotation under 0.003°) on 0.87 / 0.75 /
  0.73 / 0.69 / 0.57 of 575 s15's decisions by band.
- Across saves, 575 probe under 100 m: 2.75° / 2.50° at save_9, 2.86° / 2.05° at save_11, 2.51° / 2.18° at save_15.

- « The bell sets the lay »: **refuted**. The error is constant in degrees under 100 m (2.2–2.6°) and its miss
  grows with the distance (1.6 → 2.9 → 8.7 m); beyond 150 m the gun is at the untrained save's angle.
- « The sampling noise sets the lay »: **refuted**. The deterministic game shows the same angles as the sampled
  probe (2.6° / 2.6° / 4.9° vs 2.5° / 2.2° / 4.8°).
- Established: an angular limit of ≈ 2.2–2.6° under 100 m, not moving from 243 k to 405 k, with the turret
  command null on 0.73–0.87 of the decisions within 5° of a target; it meets the hull's half-width at 60–100 m
  (2.7°) and exceeds it beyond 100 m (1.8° at 100–150 m, 1.1° at 150–250 m).
- Established: 574 save_11 holds 1.3–1.4° under 100 m and 2.2° at 100–150 m on the same reading (one export, 8
  episodes), with half the sampling noise.
- Not read here: whether the limit is the reading of the image (571: 1.6–2.1° read against 0.88° readable) or the
  credit of a small correction.
