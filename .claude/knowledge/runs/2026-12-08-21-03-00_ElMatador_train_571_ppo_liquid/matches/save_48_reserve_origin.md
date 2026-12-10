# 571 save_48 — where the reserve goes in the first 10 s (free readings, 2026-12-10)

Trigger: developer, 2026-12-10, « pourquoi il vide sa reserve aussi vite ? Je pensais qu'on avait
resolu ce pb... […] c'est une regression ». Existing exports only (game matches of 568 / 570 /
571, sides 500 / 1000, 8 matches, 128 tank-matches each; save_48 probes of
`probes/save_48_sto_det.md`; 570 s36 probe `save_36_side500_ep8_feat`). `tanks.csv` columns
`fired` / `hits` are per-row counts (a first reading that took them as cumulative was wrong and
is not recorded).

## History of the early emptying (tank-matches dry within 10 s, ± sd over matches)

| checkpoint | side 500 | side 1000 | shells / tank in 0–10 s (500 / 1000) | hit / shell in 0–10 s (500 / 1000) |
|---|---|---|---|---|
| 568 s13 (shaping scale 100) | 0.73 ± 0.09 | 0.80 ± 0.10 | 17.8 / 10.1 | 0.30 / 0.07 |
| 570 s9 | 0.39 ± 0.14 | 0.20 ± 0.09 | 9.6 / 4.6 | 0.26 / 0.08 |
| 570 s19 | 0.31 ± 0.07 | 0.24 ± 0.08 | 11.8 / 5.4 | 0.35 / 0.09 |
| 570 s36 | **0.19 ± 0.12** | **0.12 ± 0.09** | 10.4 / 3.6 | 0.42 / 0.12 |
| 570 s56 | 0.28 ± 0.07 | 0.14 ± 0.06 | 11.1 / 4.8 | 0.34 / 0.12 |
| 571 s32 | 0.36 ± 0.09 | 0.38 ± 0.09 | 11.5 / 5.8 | 0.35 / 0.11 |
| 571 s48 | 0.27 ± 0.09 | 0.23 ± 0.12 | 9.7 / 4.1 | 0.42 / 0.08 |

- The 568 dump (0.73 / 0.80) is not back: 571 s48 sits inside the range of 570's own saves
  (0.19–0.39 / 0.12–0.24), above 570 s36 — the lowest save of 570 — by 0.08 / 0.11, i.e. about
  one match-to-match sd. 571 s32 was above that range at side 1000.
- A residual never removed, in every save of 570 and 571: at side 500 a tank fires ≈ 10 shells —
  its whole starting reserve — in the first 10 s; at side 1000 ≈ 4–6.

## Who runs dry (shots until the first empty reserve, tanks dry within 10 s)

Shell balance per shot under the game economy: $\Delta = -1 + 2h$ ($h$ = hit / shell, +2 shells
per hit) ⟹ the reserve holds iff $h \ge 0.5$.

| tanks dry ≤ 10 s | share of tanks | hit / shell | gun ≥ 5° off every target | ≥ 20° off | target > 100 m |
|---|---|---|---|---|---|
| 570 s36, side 500 | 0.19 | 0.25 | 0.26 | 0.03 | 0.56 |
| 571 s48, side 500 | 0.27 | 0.12 | 0.48 | 0.23 | 0.75 |
| 570 s36, side 1000 | 0.12 | 0.06 | 0.61 | 0.21 | 0.99 |
| 571 s48, side 1000 | 0.23 | 0.05 | 0.73 | 0.32 | 0.98 |

Other tanks, shots of 0–10 s: hit / shell 0.51 (570 s36) / 0.58 (571 s48) at side 500 — they
hold; 0.15 / 0.12 at side 1000 with 2.0–2.5 shells fired.

- Established: the tanks dry within 10 s are those whose opening shots do not hit — far targets
  (> 100 m: 0.56–0.99 of their shots) and a gun off axis; 571 s48 fires more of them ≥ 20° off
  any target than 570 s36 (0.23 vs 0.03 at side 500).
- Trigger (probes, armed decisions, share with $p_{fire} > 0.5$): aligned < 5° at 2–10 s of the
  episode 0.36–0.39 (571 s48 deterministic) vs 0.35–0.40 (570 s36), and 0.07 / 0.06 after 30 s;
  aligned with a full starting reserve (8–10 shells) at < 60 / 60–100 / > 100 m: 0.60 / 0.49 /
  0.12 vs 0.65 / 0.46 / 0.13 ⟹ the aligned trigger is the same in both runs. Off axis ≥ 20° at
  2–5 s: 0.05 vs 0.01 (mean $p_{fire}$ 0.10 vs 0.05) — the off-axis trigger is what differs
  (already ×2 at s19 and s32). 571 s32: aligned trigger wider open at 2–10 s (0.48–0.61), back
  to 570's level at s48.
- Lead, not a cause (571 s48 probes, 256 tank-episodes per probe): the number of fire decisions
  on a far (> 100 m) or off-axis (≥ 5°) target in the first 10 s does not go with a lower
  episode return — correlation +0.03 to +0.12 (discounted +0.12 to +0.18), by tercile of the
  nearest enemy at spawn the gap « many − few » is +3.5 ± 1.4 / +2.1 ± 1.0 / −1.0 ± 1.3 (side
  500 sampled) and +2.6 ± 0.6 / −0.9 ± 0.8 / −0.4 ± 0.4 (side 1000 sampled) — while those tanks
  are dry within 10 s 0.32–0.85 of the time against 0.00–0.16. Confounded by the situation
  (tanks with targets fire more and earn more).
- Open: why the off-axis trigger is higher under the cubic aim response; whether the reward
  prices the opening salvo at all (candidate: it does not) or prices it and the policy has not
  followed. No remedy proposed (M6).

## Fire-gate diagnostic (disposable, not a remedy) — 2026-12-10 10:11–10:27

Launch authorised (G7, « Oui, écrire et lancer »). Separates two named causes of the opening
salvo: C1 the reward gives it no price; C2 the reward penalises it and the policy has not
followed. Instrument: probe option added in the throw-away worktree `b38d906d` only (15 lines of
`probe.cpp`, build 16 s): `--fire_gate_angle 5 --fire_gate_distance 100` forces fire = 0 when
the gun is ≥ 5° off every target or the best target is beyond 100 m (or none). Train rules, 32
tanks, sampled actions, 8 episodes, every tank gated; reference = the ungated sampled probes of
`probes/save_48_sto_det.md`. Check: fire decisions outside the gate 0.000 (policy: 0.62 / 0.69
of its fire decisions). ± = sd over 8 episodes, gap in standard errors (se).
Exports: `outputs/train_571_ppo_liquid/probes/save_48_side{500,1000}_sto_gate5_100*`.

| save_48, sampled | side 500 policy | side 500 gated | gap | side 1000 policy | side 1000 gated | gap |
|---|---|---|---|---|---|---|
| return / tank, whole episode | +2.07 ± 0.25 | +1.99 ± 0.24 | −0.6 se | +0.59 ± 0.19 | **+0.94 ± 0.27** | +3.1 se |
| return / tank, discounted $\gamma = 0.998$ from step 0 | **+1.70 ± 0.21** | +1.45 ± 0.15 | −2.8 se | +0.40 ± 0.10 | +0.31 ± 0.16 | −1.5 se |
| return / tank, first 30 s | **+1.90 ± 0.25** | +1.51 ± 0.14 | −3.9 se | **+0.43 ± 0.12** | +0.18 ± 0.16 | −3.5 se |
| return / tank, first 60 s | +2.05 ± 0.27 | +1.83 ± 0.26 | −1.6 se | +0.51 ± 0.14 | +0.43 ± 0.31 | −0.7 se |
| tank-episodes that empty | 0.60 | **0.13** | | 0.90 | **0.08** | |
| dry within 10 s | 0.28 | **0.04** | | 0.36 | **0.00** | |
| shells / tank, hit / shell | 22.7, 0.35 | 12.4, **0.62** | | 14.7, 0.16 | 6.0, **0.61** | |
| hits / tank | 8.0 | 7.6 | | 2.4 | **3.6** | |
| kill reward, sum of 8 episodes | 140 | 154 | | 39 | **76** | |
| episode length (s) | 151 | 180 | | 98 | 180 | |

- Side 500: C2 refuted, C1 supported — removing the far / off-axis shots keeps the reserve
  (0.60 → 0.13 emptied) and does not raise the return: equal over the episode, lower when
  discounted (−2.8 se) and over the first 30 s (−3.9 se). Those shots earn reward early (the
  0–10 s hit / shell is 0.36–0.42 in the matches).
- Side 1000: restraint pays late only — hits / tank +50 % and kill reward ×1.9 over 180 s, whole
  episode return +3.1 se, but the first 30 s lose (−3.5 se) and the discounted return from the
  first decision is not higher (−1.5 se). Policy episodes end at 98 s on average (every tank
  dry ⟹ truncation), gated ones run to the 180 s limit.
- Reading: under the training objective (event reward, $\gamma = 0.998$, effective horizon
  $1/(1-\gamma) = 500$ decisions = 50 s, episode cut when every tank is dry) firing the starting
  reserve at once is not a loss for the agent; a held reserve is a game property the return does
  not pay within its horizon. Scope: one checkpoint, one seed, 8 episodes, a crude gate that also
  removes aligned shots beyond 100 m; every tank gated at once (the opponents keep their
  reserve too).
- Still open: why the off-axis trigger is higher under the cubic response than in 570.

## Discount factor reading (same exports, 2026-12-10)

Developer: « donc il faudrait diminuer gamma ? ». Gap « gated − policy » of the return per tank
discounted from the first decision, recomputed for several $\gamma$ (effective horizon
$0.1/(1-\gamma)$ s), in standard errors over 8 episodes:

| $\gamma$ (horizon) | 0.99 (10 s) | 0.995 (20 s) | 0.998 (50 s, run) | 0.999 (100 s) | 0.9995 (200 s) | 0.9998 (500 s) | 1 |
|---|---|---|---|---|---|---|---|
| side 500 | −0.230 (−4.1 se) | −0.276 (−3.9) | −0.257 (−2.8) | −0.207 (−2.0) | −0.158 (−1.4) | −0.116 (−1.0) | −0.080 (−0.6) |
| side 1000 | −0.151 (−4.9 se) | −0.173 (−3.9) | −0.095 (−1.5) | +0.031 (+0.4) | +0.154 (+1.7) | +0.263 (+2.5) | +0.357 (+3.1) |

- A smaller $\gamma$ widens the advantage of the opening salvo at both sides.
- A larger $\gamma$ makes restraint pay at side 1000 only, from a horizon ≥ 200 s; at side 500 the
  gap stays ≤ 0 up to $\gamma = 1$ ⟹ the discount is not the whole cause there: within a 180 s
  episode the event reward itself does not pay a held reserve.
- Scope: value of one crude alternative under the save_48 policy, not the outcome of a training
  at another $\gamma$.

## Readings behind the proposals (same exports, 2026-12-10)

- Density equivalence (spaced spawn, $d_{min} = 0.6\,\text{side}/\sqrt{N}$): the game match at
  side 500 with 17 tanks has $d_{min}$ 73 m = training side 687 with 32 tanks (bin 3, 595–794,
  open since 885 k, sampled 0.18–0.25); the match at side 1000 has 146 m = training side 1373
  (bin 5, never open; bin 4 still closed at 1297 k). The 32-tank probes at sides 500 / 1000 sit
  in bin 2 (open since 583 k) / bin 4 (never trained). ⟹ the side-1000 readings are out of the
  training distribution of 571; the gate pays there (undiscounted) where the policy never
  trained, and is return-neutral in bin 2 where it did.
- Future reward by reserve held (policy, sampled, alive tanks at 10 s, side 500): dry −0.83 ±
  0.16, 1–5 shells −0.89 ± 0.35, 6–10 +1.79 ± 0.83, > 10 +3.81 ± 0.92 (side 1000: −0.24 / +0.09 /
  +1.12 / +1.93) — observational, confounded by the situation.
- Critic (`value` column): mean $V$ by reserve at 5–10 s, side 500: dry −0.18, 1–3 −0.12, 4–7
  +0.07, 8–10 +0.22, > 10 +0.28 (sd of $V$ 0.24) ⟹ the critic reads the reserve. Response of $V$
  to one isolated off-axis shot (no other shot from 0.5 s before to 4 s after; shot − matched
  hold): side 1000 −0.004 ± 0.002 at 0.2 s, −0.007 ± 0.004 at 0.5 s, −0.009 ± 0.006 at 2 s
  (n 175 / 1410); side 500 −0.006 ± 0.006 at 0.2 s, within noise at every lag (n 130 / 1513)
  ⟹ one wasted shell is priced ≈ 0.005, 2–4 % of sd($V$), 3–10 × below the cross-sectional
  slope per shell (0.013–0.05).
