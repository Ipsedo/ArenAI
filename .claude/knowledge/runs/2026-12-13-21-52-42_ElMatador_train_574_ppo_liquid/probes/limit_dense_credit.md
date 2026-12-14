# Limit test of the « sparse event reward » lead (2026-12-14)

Lead tested (developer: one reward-side root for every symptom): the reward pays only landed shells, so a single decision is credited only if it alone changes an impact; multi-decision gestures (turn to an off-field enemy, finish the lay, hold a shell) are never paid, one-decision firing is.

Instrument `.claude/skills/rl-hypothesis/scripts/limit_dense_credit.py` (≈ 2 s, existing sampled exports, no launch). Limit reward in hits, every decision: $r_t = \gamma\Phi_{t+1}(1-e_t) - \Phi_t + f_t\,[h_t(1+2H) - H]$, $\Phi_t = n_t H(d_t)\,\gamma^{\max(|\psi_t|-1,0)/\omega}$; $h(d,|\psi|)$ = the export's own hit / shell table on the nearest enemy, $H(d) = h(d, 0\text{–}1°)$, $n_t$ shells, $\omega$ turret rate (p95 of $|\Delta\psi|$ per decision), $f_t$ fired; break-even $h^\ast = H/(1+2H)$. Credit = slope of the gesture's noise on the reward (yaw noise toward the nearest; fire sample − p_fire), se. Known answer met on both exports (in-view noise moves the gun toward the enemy: −4.5 / −17.8 se). Exports: 574 save_11 side 500 (76 k rows), 571 save_48 side 500 `sto_feat` (566 k rows). Nearest-enemy yaw carries the one-frame lag (≈ 1° on a moving gun).

| gesture (armed) | 571 s48: limit, λ-return | 571 s48: real reward, λ-return | 574 s11: limit | 574 s11: real |
|---|---|---|---|---|
| turn off-field 0–60 / 60–100 / 100–150 m | +1.5 / +1.9 / +0.1 se | +1.6 / −0.0 / +0.4 se | −1.7 / +0.4 / −0.9 | −1.5 / +0.5 / +2.2 |
| fine lay < 5°, 0–60 / 60–100 / 100–150 / 150–250 m | +0.1 / +0.9 / +1.3 / −0.6 se | +0.5 / +0.8 / +0.2 / −0.9 | −0.2 / −0.2 / +0.7 / +0.4 (n 137–846) | −0.2 / −0.1 / +2.7 / +1.1 |
| fire at $h < h^\ast$ | **−12.7 se** | +1.6 se | −9.8 | +0.9 |
| fire at $h^\ast \le h < 0.5$ | +2.8 | +2.2 | +0.2 (n 401) | −0.8 |
| fire at $h \ge 0.5$ | +7.6 | +2.7 | +2.5 | +0.8 |

Verdict (decision rule stated before the reading: every gesture paid beyond 2 se at the limit, else the lead falls): **lead refuted as the common root.** Even a perfect per-decision reward does not pay one decision of turning or of fine laying (≤ 1.9 se on 12–36 k rows; one-step effect 1e-4 hit per σ): one decision's noise moves the gun 0.4–0.6° and, the turret being fast (2.7–11.5° per decision), a degree gained is worth almost nothing in discounted hits. The trigger part holds: the real reward does not punish a shot below break-even (+1.6 / +0.9 se), the limit reward does (−12.7 / −9.8 se). Scope: one limit form of $\Phi$ (time-to-lay at γ 0.998), 574 fine-lay cells small; idle-player symptom not reached by this instrument.

## Batch of reward-side candidates (same day, `reward_root_batch.py`, 5 s / 34 s, no launch)

Exports 574 save_11 side 500 and 571 save_48 side 500 `sto_feat`. Credit = slope of the gesture's noise on the critic-free λ-return (se).

| candidate | symptoms it would reach | reading 571 s48 / 574 s11 | verdict |
|---|---|---|---|
| sparse landing-only reward (section above) | all | perfect per-decision reward: turn ≤ 1.9 se, fine lay ≤ 1.3 se; bad shots −12.7 / −9.8 se | refuted for turn and lay, holds for the trigger |
| others' events (received, death, kill) drown the own-aim credit | turn, lay, trigger | others' share of return variance 0.25 / 0.23; own-only return: turn ≤ 1.2 / ≤ 1.1 se, fine lay ≤ 1.0 / ≤ 0.3 se (100–150 m on 574: +2.9, n 152) | refuted |
| a kept shell dies with its tank (short life) | dump, trigger | shells held at death 0.21 / 0.16, none with ≥ 3 (n 597 / 111); remaining life at armed decisions median 66 / 29 s | refuted |
| immobile targets ignored | idle player | armed within 5° of an immobile (< 0.5 m/s) nearest vs moving, < 100 m: 0.14–0.15 vs 0.13–0.19 / 0.04–0.08 vs 0.08–0.11; p_fire 0.42–0.43 vs 0.51–0.59 / 0.47–0.64 vs 0.47–0.60 | same mild gap in both runs: does not explain 574's 0 impacts vs 571's 15.9 per match |
| the reward pays any shot by its outcome (no price for a shell) | dump, trigger waste, far shots | firing with the nearest ≥ 20° off: **+3.4 / +1.2 se** (own-only +3.3 / +2.8); firing aligned < 2°, < 100 m: +1.6 / +0.8 se | holds: an off-axis shot is credited as much as an aligned one |
| reward flat inside 2–3° (hit box) | fine lay | 574 pays the passing distance (bell 2 m): fine-lay credit still −0.1 to −0.3 se < 100 m | refuted as the lay's cause |
| horizon too short (prior, 571 M25) | turn, dump | γ = 1: turn credit within 2 se | refuted (prior) |

Reading: one reward-side mechanism survives, the unpriced shell, and it reaches the trigger side only (dump, waste, far shots); prior removal test of the miss cost (573 note): a kept shell is re-fired 1–2 s later at no better hit rate because the gun stays ≈ 3° off — the lay bounds what a shell price can buy. Turn and fine lay are paid by no reward variant tested, the perfect one included: their cause is outside the reward's definition (one decision's noise moves the gun 0.4–0.6° and is undone). Idle player: unexplained.

## Reward redesign terms replayed (same day, `reward_redesign_replay.py`, 2–5 s per run, no launch)

Terms per living decision: `armed` $= \mathbb 1[n_t > 0]$; `lay` $= \mathbb 1[n_t>0]\,e^{-(d_t\tan|\psi_t|)^2/2\cdot 2^2}$ (nearest enemy, yaw only); `mix` = weighted sum of real / armed / lay at unit return sd. Credit = noise slope on the critic-free λ-return (se). Exports 571 save_0 / 2 / 4 / 8 side 300 (learning phase), save_48 side 500, 574 save_11 side 500.

| gesture | 571 s4: real / armed / lay / mix 3,1,1 | 571 s8 | 571 s48 |
|---|---|---|---|
| turn off-field 0–60 m | +3.0 / +2.4 / **+5.4** / +3.6 | +1.2 / −0.1 / **+4.5** / +1.6 | +0.4 / +0.9 / +0.1 / +0.4 |
| turn off-field 60–100 m | +2.2 / +1.0 / +1.3 / +2.2 | +0.9 / −1.3 / +0.4 / +0.5 | −0.9 / +0.9 / +1.2 / −0.6 |
| fine lay < 5°, 0–60 m | +1.0 / +1.5 / **+3.4** / +1.9 | −0.2 / +1.0 / +0.6 / +0.1 | +0.3 / +1.1 / +0.4 / +0.5 |
| fire, nearest ≥ 20° off | +1.9 / **−12.0** / −1.6 / −0.6 | +2.1 / **−10.6** / −1.4 / −0.1 | +2.8 / **−10.7** / 0.0 / +1.4 |
| fire aligned < 2°, < 100 m | **+4.7** / −0.8 / −3.3 / +2.4 | +2.6 / −1.1 / −1.8 / +1.4 | +1.8 / −0.5 / −1.1 / +1.2 |

s2: lay term fine lay 0–60 m +2.5 (angular 1° bell +4.0) vs real +0.2. Reading: `armed` prices an off-axis shot at every save (−10.6 to −12.4 se, real pays it +1.6 to +2.8) and alone does not pay an aligned one; `lay` pays the turn and the lay under 60 m in the learning phase (s2–s8), not beyond 60 m, not at s48, and charges a shot (the gun moves off after firing); no weighting tested pays every gesture. Scope: replays under the recorded policies, not retrained; yaw only. Prior decisions touched: fire / miss cost (11-07, 11-09, 12-13), dense non-potential aim reward (2026-07, 11-11).

Removal test of the two redesign terms (same table): `armed` passes for the dump / off-axis shots only, fails turn, lay, far; `lay` passes turn and lay under 60 m at s2–s8 only, fails 60–100 m, s48, far; neither measured on the idle player ⟹ both **discarded levers (patches)**, never options. What remains at the limit: no reward form tested credits a one-decision gesture at a trained save, while a held turn pays (+1.7 return, 571 M26) and a settled gun earns ×2 kill reward (570 FC §19) — the sustained gesture is what the policy never samples.

## Durable-gesture candidates (same day, `held_gesture_credit.py`, 3–35 s, no launch)

Candidates listed: (1) reward window (developer's idea: decision credited by the reward over its next W decisions); (2) gesture held over W decisions (block decision / temporal commitment); (3) correlated exploration noise — recorded « never propose again » (`comparisons/2026-11-18_coloured-ar1-exploration-noise.md`: the policy cancels it, KL regime); (4) state-dependent exploration with noise weights resampled every W decisions (gSDE), set aside 11-18, never trained; (5) aim-only decision period > 0.1 s; (6) heading jump (removed 12-13). Free readings: (1) = `winR`, credit of $z_t$ on $\frac1W\sum_{i<W}L_{t+i}$; (2)/(5) lower bound = `sumZ`, credit of $Z = \sum_{i<W} z_{t+i}$ (the policy's own independent noises, which it cannot undo inside the window) on $L_t$.

| cell (armed) | 571 s4 sumZ W1 / W10 / W30 | 571 s8 | 571 s48 | 574 s11 | winR W30 (s4 / s8 / s48 / 574) |
|---|---|---|---|---|---|
| turn off-field 0–60 m | +2.9 / +6.4 / +5.2 | +1.4 / +5.4 / **+10.1** | +0.2 / −0.5 / −1.0 | −0.8 / −1.5 / −0.6 | +2.7 / +1.6 / +0.6 / 0.0 |
| turn off-field 60–100 m | +2.2 / +4.7 / +3.8 | +0.9 / +3.1 / +3.4 | −0.9 / **−5.0 / −7.9** | −0.5 / −3.9 / **−10.2** | +1.6 / −0.1 / 0.0 / −0.5 |
| fine lay < 5°, 0–60 m | +1.0 / +3.5 / +11.0 | −0.1 / −1.3 / +1.1 | +0.3 / +0.5 / +2.7 | +0.2 / −1.2 / −0.4 | +0.3 / −0.3 / −0.7 / −0.1 |
| fire aligned < 2°, < 100 m | +4.7 / +12.0 / +10.0 | +2.5 / +4.7 / +6.5 | +1.8 / +3.6 / +4.9 | +1.9 / +0.9 / −0.6 | −1.3 / −2.1 / −0.9 / −1.3 |
| fire ≥ 20° off | +1.9 / +2.4 / +2.4 | +2.1 / +8.1 / +10.4 | +3.0 / +5.2 / +11.5 | +1.7 / +6.5 / +6.9 | −1.7 / −1.8 / +0.2 / +1.1 |

Verdicts: (1) reward window **fails** — no cell gains, and the aligned shot loses its credit (s4 +4.7 → −1.3). (2) durable gesture: turn under 100 m paid in the learning phase (s4 / s8 up to +6.4 / +10.1 se), but **punished** at 60–100 m on trained saves (571 s48 −7.9, 574 s11 −10.2 at W30) and fine lay inconsistent (the |yaw| reading crosses zero near the axis: unreliable < 5°) ⟹ fails the removal test as it stands; a longer burst of fire is paid off-axis as much as aligned (the unpriced shot again). Not readable here: (4) gSDE, (5) aim period — need a probe or a training.

## Exploration modes at inference (2026-12-14 08:35–08:48, G7 authorised « Compiler et lancer »)

Probe options added in `arenai_agent/probe/probe.cpp` (probe-local): `--aim_period K` (canon_x / canon_y sampled every K decisions, held between), `--sde_every K` (canon noise $\varepsilon_t = \phi_t^\top W / \lVert\phi_t\rVert$, $\phi$ the actor features, $W \sim \mathcal N(0, I)$ per tank redrawn every K decisions; same σ). Build 17 s. Run view of 571 in the scratchpad: config = 572's with `gamma` 0.998 (571's config.json is missing). Known answer (1 episode, save_8 side 300): aim 5 ⟹ one canon command per 5-step block 1.00; sde 10 ⟹ noise sd 1.02, lag-1 autocorrelation 0.71. Then 8 episodes each, sampled, GPU shared with training 574. Reader `.claude/skills/probe-checkpoint/scripts/gesture_visits.py` (known answer: reference vs itself = 0.0).

| metric (mean ± sd over 8 episodes; (se)) | s8 side 300: today / aim 0.5 s / view noise 1 s | s48 side 500: today / aim 0.5 s / view noise 1 s |
|---|---|---|
| settled on target ↑ | 0.025 / 0.006 (−11.9) / 0.031 (+1.8) | 0.034 / 0.003 (−7.1) / 0.054 (+2.3) |
| off-field turned within 3 s ↑ | 0.161 / 0.189 (+2.1) / 0.190 (+1.2) | 0.118 / 0.128 (+1.3) / 0.125 (+0.9) |
| armed within 5° ↑ | 0.178 / 0.081 (−11.0) / 0.176 (−0.2) | 0.113 / 0.046 (−10.3) / 0.147 (+3.6) |
| hits per tank ↑ | 7.12 / 2.37 (−19.3) / 6.60 (−0.9) | 7.62 / 2.52 (−12.6) / 6.93 (−1.4) |
| emptied ↓ | 0.757 / 0.980 / 0.750 | 0.598 / 0.938 / 0.645 |

Verdict (rule stated before: settled and turned up beyond 2 se without fewer hits): **aim period fails** — a held rate command keeps the turret moving, so holding the decision makes the gun overshoot (settled ÷ 4–10, hits ÷ 3); **view-dependent held noise does not meet it** — settled +1.8 / +2.3 se, turned +1.2 / +0.9 se, hits −0.9 / −1.4 se. Reading: a durable gesture in *command* space (the canon command is a rate) is not a durable gun position; the gun at rest on a target is command 0 held, a turn is the integral of the command. Scope: policies not retrained (inference only).

## Whole replacement rewards (2026-12-14 11:33–11:37, G7 « Lancer »; `replacement_reward_replay.py`)

Probe `_rewards.csv` now carries `hit; kill; received; death; fired; hits`. Exports `571 save_4_side300_comp` (8 episodes, 47 k rows, run view config) and `574 save_11_side500_comp` (65 k rows). Candidates replace the reward (no addition): kill + death; hit + received; 0.1 × armed; hit; hits − fired / 2 (close to the refused fire cost). Rule written before: retained iff turn, fine lay < 100 m and aligned fire > +2 se and off-axis fire < −2 se. Credit (se), 571 s4 / 574 s11:

| cell | today | kill − death | exchange | armed time | dealt | economy |
|---|---|---|---|---|---|---|
| turn off-field < 100 m | +0.1 / −0.9 | −0.3 / −1.3 | +0.1 / −0.3 | +0.8 / −1.0 | +1.2 / −0.8 | +1.1 / −0.1 |
| turn held 1 s < 100 m | +0.2 / −2.6 | −2.3 / −3.6 | −1.1 / −0.2 | −0.1 / −4.0 | +1.5 / −3.3 | +2.3 / −0.3 |
| fine lay < 5°, < 100 m | +1.4 / +1.4 | +1.0 / +1.3 | +1.0 / +1.0 | +1.5 / +0.6 | +1.1 / +0.8 | +0.4 / +1.0 |
| fine lay held 1 s | +3.1 / +5.9 | +1.3 / +2.4 | +1.2 / +4.8 | +3.8 / +2.2 | +2.1 / +5.4 | +3.5 / +6.9 |
| fire aligned < 2°, < 100 m | +1.6 / +2.4 | +1.5 / +2.2 | +0.4 / +1.8 | +1.0 / +1.0 | +1.0 / +1.5 | −0.1 / −0.1 |
| fire ≥ 20° off | −1.2 / +1.4 | −0.7 / +0.4 | −0.2 / +1.9 | −4.9 / −7.9 | −1.0 / +2.4 | −4.7 / −9.8 |

Verdict: **no replacement passes.** The one-decision turn and fine lay are unpaid under every reward form (≤ 1.5 se); a held fine lay is paid under every form; only the rewards that price the shell (armed time, economy) punish the off-axis shot, and they stop paying the aligned one. The credit pattern of the aim gestures is invariant to the reward's form across 5 replacements and the earlier additive variants: what moves it is the gesture's duration (heading command, held gesture), not the reward. 571 s4 here is 47 k rows (the earlier s4 export, 431 k rows, had more power).

## Correction (2026-12-14 12:05): held-gesture credits were overstated; 8-episode credits do not replicate

1. **Held windows.** `sumZ` / « held » credits used a row-independent se while the W-decision windows overlap inside a tank life. With an se robust inside a life (`cluster_t`, now in `held_gesture_credit.py`, `replacement_reward_replay.py`, `reward_redesign_replay.py`): 571 s4 turn off-field 0–60 m W10 / W30 **+2.2 / +1.2** (reported +6.4 / +5.2), s8 W30 **+2.3** (reported +10.1); fine lay held 1 s under the replacement rewards on 574 s11 **+0.6 to +2.3** (reported +2.2 to +6.9). The « durable-gesture » and « held fine lay paid by every reward » readings above are **withdrawn**. One-decision credits are unchanged by the robust se (same to ±0.3).
2. **Replication.** Two exports of 573 save_16 side 500 (heading-jump noise, real reward) disagree beyond their se: turn off-field 0–60 m +2.7 vs −1.5, fine lay 0–60 m +2.5 vs −0.6 (`save_16_side500` 285 k rows vs `save_16_side500_comp` 125 k rows). Between-export spread ≈ 4 se ⟹ the per-row se understates episode-level noise; single-export readings near ±3 se are not evidence.
3. **Replacement rewards with the heading jump** (573 s4 side 300 / s16 side 500 `_comp`, se robust): turn one decision today +2.8 / −1.5, exchange +2.8 / −0.9, dealt +2.3 / −1.8; fine lay ≤ +0.5 / ≤ −0.5 everywhere; aligned fire −0.9 / +3.2 (today); off-axis fire punished only by armed time (−5.6 / −6.9) and economy (−6.5 / −15.4). No candidate passes; the s4 / s16 signs disagree.
Next reading needed before any conclusion: the same credits on ≥ 32 episodes per save, two independent seeds of episodes.

## Replicated reading on 32 episodes (2026-12-14 12:02–12:32, G7 « Refaire en 32 épisodes »)

Exports `571 save_4_side300_comp32` (yaw-rate command, run view), `573 save_4_side300_comp32`, `573 save_16_side500_comp32` (heading jump; probe at `60b3885b` + component export, scratch worktree removed). `replacement_reward_replay.py --episodes even|odd`: two independent halves of 16 episodes, se robust inside a tank life. Credit (se), even / odd:

| cell | reward | 571 s4 (rate) | 573 s4 (heading) | 573 s16 (heading) |
|---|---|---|---|---|
| turn off-field < 100 m | every candidate | −0.9 … +0.6 | −0.3 … +0.7 | −1.7 … +1.8 |
| fine lay < 5°, < 100 m | every candidate | −1.0 … +1.7 | −0.7 … +2.4 (kill − death even only) | −2.0 … +0.5 |
| fire aligned < 2°, < 100 m | today | +1.8 / 0.0 | +2.7 / +1.0 | +1.0 / +2.1 |
| fire ≥ 20° off | armed time | −4.5 / −6.9 | −6.7 / −4.3 | −8.7 / −9.3 |
| fire ≥ 20° off | economy | −6.3 / −6.3 | −6.3 / −7.0 | −20.3 / −21.5 |
| fire ≥ 20° off | today | +0.6 / −0.7 | +0.5 / +1.3 | +1.4 / +0.9 |

Verdict (replicated in both halves): under every reward form tested and with either gun command, a one-decision turn or fine lay gets **no detectable credit** at 16 episodes per half (all |t| < 2.5, signs disagree between halves); the earlier single-export « heading jump pays the turn » readings (8 episodes) do not replicate. The only replicated reward effect: a reward that prices the shell (armed time, hits − fired / 2) punishes the off-axis shot (−4 to −22 se) and stops paying the aligned one (−1.9 to +1.4). Not re-read on 32 episodes: the additive `lay` term.
