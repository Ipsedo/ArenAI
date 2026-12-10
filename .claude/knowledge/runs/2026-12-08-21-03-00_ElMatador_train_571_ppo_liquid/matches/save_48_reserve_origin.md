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

## Evaluators of leads A and B (2026-12-10 13:44–14:35)

Launch authorised (G7, « B : rareté, 1 obus par touche », « A : distance d'entraînement »). Same
instrument as the fire-gate diagnostic (throw-away build `b38d906d`, sampled, 32 tanks, 8
episodes, gate = no shot ≥ 5° off axis or beyond 100 m). Gap « gated − policy » of the return per
tank discounted from the first decision, in standard errors over episodes. Exports:
`save_48_side{500,1000}_sto_sph1[_gate5_100]`, `save_48_side{300,687}_sto[_gate5_100]`.

| setup (bin of the side at 32 tanks) | $\gamma$ 0.998 (run) | $\gamma$ 0.9995 | $\gamma$ 1 | first 30 s | emptied, policy / gated | hits / tank, policy / gated |
|---|---|---|---|---|---|---|
| side 300 (bin 0), 2 shells per hit | −0.23 (−1.8 se) | −0.18 (−1.3) | −0.13 (−0.9) | −1.7 se | 0.40 / 0.11 | 9.9 / 9.2 |
| side 500 (bin 2), 2 per hit | −0.26 (−2.8) | −0.16 (−1.4) | −0.08 (−0.6) | −3.9 se | 0.60 / 0.13 | 8.0 / 7.6 |
| side 687 (bin 3 = game side 500), 2 per hit | −0.11 (−0.9) | +0.10 (+0.6) | +0.26 (+1.5) | −1.9 se | 0.78 / 0.15 | 5.4 / 6.4 |
| side 1000 (bin 4, never trained), 2 per hit | −0.10 (−1.5) | +0.15 (+1.7) | +0.36 (+3.1) | −3.5 se | 0.90 / 0.08 | 2.4 / 3.6 |
| side 500, **1 shell per hit** | −0.02 (−0.2) | +0.21 (+1.6) | +0.38 (+2.6) | −0.7 se | 0.71 / 0.24 | 6.0 / 7.4 |
| side 1000, **1 shell per hit** | −0.16 (−1.8) | +0.11 (+0.9) | +0.32 (+2.1) | −3.3 se | 0.90 / 0.12 | 2.3 / 3.5 |

- Lead A (training distance): where the policy trained (bins 0, 2, 3) the gate does not raise the
  return at the run's $\gamma$ (−1.8 / −2.8 / −0.9 se) ⟹ at the game's side-500 density (bin 3) the
  opening salvo is what the objective pays, not a lack of training; more training at that
  distance is not expected to remove it. Undiscounted, the gap grows with the distance (−0.9 /
  −0.6 / +1.5 / +3.1 se from side 300 to 1000).
- Lead B (one shell per hit, policy not retrained): at the run's $\gamma$ the gate still does not
  pay (−0.2 se at side 500, −1.8 se at side 1000) ⟹ B alone not confirmed by its stated rule; it
  removes the salvo's advantage at side 500 (−2.8 → −0.2 se) and makes restraint pay there with a
  long horizon ($\gamma$ 1: +2.6 se against −0.6); nothing changes at side 1000. Under this
  economy the policy's episodes end all-dry at 41 s (side 500), hits / tank 6.0 against 7.4 gated.
- At $\gamma$ 0.998 the gap is ≤ 0 in the six setups: within the run's horizon restraint never
  pays, trained distance or not, either economy. The horizon is the common factor; the economy
  moves the short-range case only together with a longer horizon.
- Scope: one checkpoint, one seed, 8 episodes per cell, crude gate on every tank, returns of the
  save_48 policy (not of a policy retrained under another $\gamma$ or economy).

## Tactical training validated (G4, 2026-12-10, « Oui, gamma 0,9995 »)

- Hypothesis: with an effective horizon of 200 s the return pays a held reserve, so the policy
  learns to keep it. Variable: `--gamma 0.9995` (default 0.998), same binary and config as 571
  (`b38d906d`; `git diff b38d906d -- arenai_*` empty on 2026-12-10). Reference: run 571 at equal
  saves. Launched by the developer as `train_572_ppo_liquid`.
- Decision rule, game matches at save_32 and save_48 (sides 500 / 1000, 8 matches, seeds 0–7),
  metric = tank-matches dry within 10 s (571: 0.36 ± 0.09 / 0.38 ± 0.09 at s32, 0.27 ± 0.09 /
  0.23 ± 0.12 at s48): **confirmed** if lower than 571 beyond both sds without kills / tank lower
  beyond sds; **refuted** if equal or higher at both saves; **undecided** otherwise.
- Early stop at save_19 if bin 1 is not open (571: 261 k, seed spread 84 k) or the train hit is
  under 0.2 (571: 0.36 at 520–560 k).
- Cost: ≈ 23 h to save_32, ≈ 34 h to save_48 on 571's throughput, more while the GPU is shared.
- Known risk, not a criterion: longer horizon ⟹ higher return variance for the critic.

## Invalid instrument, no verdict (2026-12-10)

Per-decision credit of a far / off-axis shot from the sampled probes (return-to-go of fire minus
hold within strata of $p_{fire}$ decile × reserve × time, per episode, $\gamma$ 0.998 / 0.9995 /
1): its positive control — aligned < 5° and < 100 m, where firing must pay — comes out negative
(−0.1 to −0.9, side 687 −0.39 at −6.7 se) ⟹ the strata do not remove the situation confound;
not used. `arenai_agent_train` has no option to resume from a save: a short fine-tune of save_48
under another $\gamma$ is not available without a new feature.

Early read of the tactical training (developer, 2026-12-10, « Run complet, lecture à 7 h »): at
save_10 of `train_572` (≈ 7 h), ask (G7) to probe save_10 of 572 and save_10 of 571 at side 300
(bin 0; sampled, 32 tanks, 8 episodes, ≈ 8 min each): share of tank-episodes that empty, first
empty reserve, hit / shell. No change at equal hit / shell ⟹ the developer may stop the run
there. Indicator under train rules only; the game verdict stays at save_32 / save_48.
