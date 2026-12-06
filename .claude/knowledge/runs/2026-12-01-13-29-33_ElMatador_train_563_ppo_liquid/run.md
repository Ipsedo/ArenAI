# train_563_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-01 13:29:33 |
| commit at launch | `594f8145` — docs(knowledge): record run 562 E4 nearest-target potential check |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_563_ppo_liquid` on ElMatador |

## Established facts

- Curriculum D identical to 562 up to 650 (400 at 114 k, 500 at 181 k, 600 at 233 k, 650 at
  267 k): both advanced at the maximum rate. Train window 230–281 k vs 562: hit 0.106 vs 0.163,
  fire 2.08 vs 0.87, kills / episode 26.7 vs 25.0.
- Game s10 vs 562 s10 (`matches/save_10.md`): gun within 5° of a target ×2.6 / ×4.6, but reserve
  emptied within ≈ 10 s (dry at 10 s 0.91–0.94 vs 0.30–0.31), all_dry 8/8, hit / shell 0.08 / 0.20
  vs 0.18 / 0.26: worse than 562; one seed, pieces 8 + 9 confounded.
- Trigger trend (CSV, 30 k windows): fire 1.29 → ≈ 2.0 from 60 k (562 flat ≈ 1.3 until 210 k, then
  0.82), hit 0.159 → 0.104 from 60 k to 265 k (562 0.14 → 0.185). Turn from 275 k (D 650 → 750,
  15 k windows): fire 2.04–2.21 → 1.61–1.76, hit 0.101 → 0.125 at 314 k. Developer's hypothesis
  (2026-12-01): the trigger had not yet learned under the new potential; the early dynamics differ
  from 562 from step 0 (reward and advantage changed), so 562's 210 k turn does not date 563's.
  Game re-read deferred to a later save (developer: « on attend plus longtemps »).
- Trigger turn continues to 423 k (CSV, 15 k windows, `cross_windows --at 400000`): fire 1.75 → 1.17–1.23,
  hit 0.143 → 0.176, miss 87 → 80 m from 340 k to 430 k; co-moving: Hd 0.36 → 0.25, `alpha_fire` /
  `alpha_zoom` on their 1e-4 floor from ≈ 400 k, π 0.008 → 0.016, clip 0.19 → 0.15; kill, ev, v, kl, skip
  flat. Curriculum still ≡ 562 (D 900 at 403 k both). At D 900 vs 562: hit 0.168 vs 0.233, fire 1.21 vs
  0.72, kill 25.2 vs 25.2, Hc −0.63 vs −0.45: gap closing, not closed. Train rules only (M7).
- Game s15 (≈ 405 k, D 900; `matches/save_15.md`): dump halved vs s10 (alive dry at 10 s 0.47 / 0.50 vs
  0.94 / 0.91, all_dry 5/8 / 5/8) but still above 562 s10 (0.30–0.31) beyond sds; kills / tank 0.10 vs 0.20 at
  side 1000; on-target armed time down to 0.11 / 0.17 (s10 0.18 / 0.32, 562 0.07). Worse than 562, one seed.
- Probe s15 (`probes/save_15.md`): turret still sweeps — μ canon_x one sign on 0.86 / 0.91 of decisions, median |μ|
  0.70 / 0.77 (562 s15 0.11 / 0.09, 0.82 / 0.80); brakes on the nearest within 5° up to 100 m (|μ| 0.06) vs < 60 m
  for 562; gun within 5° of nearest < 60 m 0.24 / 0.29 vs 0.19 / 0.22. p_off 0.09–0.12 (×2 vs 562), empty_s 5.7 / 6.9 s.
