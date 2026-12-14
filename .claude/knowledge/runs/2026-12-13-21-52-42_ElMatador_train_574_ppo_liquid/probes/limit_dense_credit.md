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
