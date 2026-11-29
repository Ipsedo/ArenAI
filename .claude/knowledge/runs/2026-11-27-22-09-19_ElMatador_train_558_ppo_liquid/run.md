# train_558_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| user | samuel |
| launch | 2026-11-27 22:09:19 |
| commit at launch | `5f3a41fe` — feat(agent): supervise the main-view vision with an aim mask read by a spatial softmax |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_558_ppo_liquid` on ElMatador |

## Established facts

- Tests the aim-mask Feature (plan `2026-11-27_view-aim-mask.md`): 557 twin, vision CNN cut to 4 blocks + 1×1 mask head, trunk reads only $s=(\bar x,\bar y,\tanh(\max\ell/4))$. Single change vs 557 (config diff = the 4-block cut, part of the Feature).
- Curriculum D milestones identical to 556/557 (index-driven): equal index = equal D.
- s11 (~300 k, D 700-750) probe side 1000: stage 1 passes (AUC 0.98 at 100-200 m), aligned share 100-200 m 0.36 vs 557 s14 0.15. See `probes/save_11.md`, `analysis.md`.
- Curriculum stall (CSV, 2026-11-28 17:40, 1.31 M, save_48): D 900 at 404 k (as 557) but never 950; back to 700-800 from 700 k, 800 from 1.03 M. 557 reached D 1000 at 461 k. From 430 k: kill 23 → 15-16 (557 22-24 at D 950-1000), fire 1.4 → 0.2-0.6, Hd 0.33 → 0.07, Hc −1.27, skip 0.10; train hit 0.24-0.26 (≥ 557 0.25). Game not measured.
- Game match s11/s14/s21 vs 557 s11/s14 (`matches/save_21.md`): gun level (< −5° ≤ 0.08 vs 0.65-0.81), armed on target ×3-5; s21 holds reserve best (dry@10 s 0.05/0.12) but fires 5.4/12.9 shells/tank and kills 0.19 vs 0.38-0.39 at side 500; s11 dumps its reserve.
- Trigger collapse s14 → s21 (`probes/save_21.md`): p_fire aligned < 5° & < 40 m 0.63/0.56 → 0.19/0.18, deterministic aligned 0.42/0.17 → 0.08/0.025; aim improves (turret < 5° 0.23/0.17 → 0.29/0.25). The game passivity of s21 is the trigger, not the aim. Cause open.
- Trigger collapse lives in the trunk features, not the fire head (`probes/trigger_collapse_cause.md`): s14 trunk + s21 fire row p_al 0.75, s21 trunk + s14 fire row 0.21; fire bias flat; probe-critic PG on the fire logit positive at s14 and s21.
- Collapse located in the liquid cell weights (`probes/trigger_collapse_cause.md` cut 2): s21 + s14 cell p_al 0.80, s14 + s21 cell 0.10; vision encoder (aim mask) exonerated.
- Gradient attribution on the liquid cell (`probes/trigger_collapse_cause.md` cut 3): continuous entropy refuted as the growing cause; at s21 the drive policy gradient pushes the fire logit down through the cell (−1787 ± 476, 16/18 rollouts) while the fire PG pushes up; s14/s17 show no significant downward term, onset (s15-s16) unexplained.
- Timeline s14-s21 of the cell gradient attribution (cut 3b): drive PG does not precede the collapse; the only downward term before it is the fire PG through the cell at s14-s15 (−1.7 / −2.5 se) as D reaches 900; moderate evidence, bucket split pending.
- Fire-PG bucket split s14/s15 (cut 3c): only ≥ 200 m buckets push the trigger down, close aligned up — direction of the developer's far-shot hypothesis, but ≤ 2 se and the cut-3b total not reproduced at s14: undecided.
- Cut 3d (72 rollouts/save): far-shot hypothesis confirmed — fire samples with target ≥ 200 m pull the aligned trigger down through the cell (−3.8/−4.3 se at s14/s15), close aligned pull up (+3.4/+3.0); fire PG total not significant, drive PG also down at s15 (−2.6 se).
- Cut 4 (counterfactual dense impact reward c·exp(−miss/10 m)): lifts the aligned trigger push monotonically (paired +2.8 to +4.6 se) but lifts the off-axis far trigger as much (+4.9 se at s14): restores level, not selectivity; total still < 2 se at c = 1. Not a remedy alone.
- Cut 5 (range decoding): cell output decodes target ≥ 200 m vs < 100 m on aligned rows at AUC 0.94 / 0.90 (s14 / s21), $s$ alone 0.88 / 0.79: range-aliasing hypothesis refuted.
- Cut 6 (557 twin, same gradient probe ported): same far-shot leak at 557 s14 (−3.3 se), gone at s15; far leak not specific to 558. Distinctive: 558 drive PG through the cell has ≈ 2× 557's per-rollout RMS share (corrected from a ≈ 10× ratio of means).
- Cut 7 (piste 2 timeline, 557 s11-s21 vs 558): drive PG share of the cell push ≈ 1.5-2× 557 at s14-s16, ×8 at s17, below 557 at s18/s21, sign swinging: drive interference undecided (weak), counterfactual replay needed.
- Cut 8: throttle collapse — `dir_y` μ ≈ 0, σ 0.094 → 0.025 (s11 → s17), entropy −0.98 → −2.27 below target −1 though α_y rises ×18; 557 σ_y 0.17-0.27, μ_y +0.17-0.40. 558 tanks stop driving.
- Cut 9 (counterfactual replay s16 → s17, drive gradient cut from trunk): replay does not reproduce the collapse (full copy trigger rises 0.085 → 0.19, sprays off-axis): piste 2 undecided. With the drive gradient out of the trunk σ dir_y recovers to 0.11-0.13 vs 0.020 full.
- 2026-11-29 cuts 10-13 (`probes/trigger_collapse_cause.md`): KL-stop starvation refuted (skip ≤ 0.08); collapse specific to the aim-mask lineage (557 s21 p_al 0.93 / 0.92 vs 558 0.19 / 0.18, 559 0.20 / 0.25); fire logit = readout of a cell lock state shared with canon σ and zoom (rank corr −0.97 / +0.85), locked share of aligned close rows 0.82 → 0.19; alignment still decodable from h at s21 (AUC 0.93): no information loss. Lead untested: lock decays with tank age (0.44 → 0.17 past 100 steps) in 558 s21 only.
- 2026-11-29 cuts 14-16: shadow checkpoint on identical observations — the p_al drop is half policy (s21 fires ≈ 0.5× s14) and half situations (s14's policy fires 0.5× on s21's aligned states); the lineage stops holding the gun on close enemies s14 → s21 (gun within 5° of a close enemy 0.16 → 0.086, σ canon ×3; 557 0.12 → 0.20): symptom = close-range engagement, not the trigger head. Trunk's view input = 3 values locating the target at R² 0.2-0.7 with a drifting gain; link to the symptom not established. Cause open.
- 2026-11-29 cuts 17-19: per-step gun credit within noise in 557 as in 558 / 559 (instrument floor); the gun parks beside close enemies (558 s21 −8.0° median, 559 s21 +3.5°, 557 s21 +0.6°) while the trunk input reads the offset (true +0.25, read +0.23): policy choice; chronology s12-s21: gun hold halves at s16 (432 k, D 900) with the parked trigger unchanged (0.70), σ canon ×9 and trigger closed at s17 — the hold breaks first. Cause of the σ rise open.
- 2026-11-29 cut 20 (per-term gradient attribution on the canon, `--scope actor`, s14-s17, 24 rollouts/save, twin 557): undecided on « close-row PG stops paying » and « mid / far canon PG leaks » — the canon head's own PG is unresolved (|t| ≤ 1.2, 557 passes the same threshold while holding). Established: entropy push on the on-target canon σ 6-7× 557's from s14 (α_canon_y 7-8e-4 rising vs 1.4e-4 falling), stable until the break; on-target log σ_x flat s14-s16 then −3.50 → −2.00 at s17; at s17 the close-row canon PG pulls σ back (−3.0 se). Post hoc leads, unreplicated: drive PG raises the on-target canon σ at s16 (+4.3 se, 20× the entropy push; 557 ≤ 0.7 se), far off-axis fire credit raises it at s14 / s15 / s17 (+4.7 / +2.3 / +2.7 se). Cause open.
