# Hit pay credited to the fire step, replayed at the start (2026-12-22)

Lead « credit through flight time » of `2026-12-17_code-audit-leads.md`, option « landing pay credited to the fire
step »: the 3 δ of a hit and the kill leave the decision where the shell lands for the decision that fired it.
Never trained. Replay on untrained saves, start evaluator (`start_retest.Judge`: GAE(0.998, 0.95) on r / σ_R with
the exported critic, credit = slope of the fire noise, se robust within a tank life), script
`.claude/skills/rl-hypothesis/scripts/fire_step_pay_replay.py` as of `d76ea3dd` (it pairs by ballistics), 10 s.

Exports: `outputs/train_576_ppo_liquid/probes/save_0_side500_ep200_{nodecor,decor}` (200 episodes, north-facing
spawn), `outputs/train_582_ppo_liquid/probes/save_0_side{550,1000}_laid_drawn_32ep` (32 episodes, born-laid spawn).

## Verdict

No gain measured: the credit of the aligned shot moves by −0.3 to +0.6 se, two exports up, one down, one flat, and
the far cell (100–250 m, side 1000) stays under +2 se with either reward. The shot already receives 0.74–0.86 of
its hit pay through the λ-return; paying it at the shot raises the fired − held gap by −5 % to +12 %, inside its se.
Not judged: hits flying 8 decisions and more (0.06–0.17 of the hits here, none beyond 250 m).
`ev=95f4a33e on=reward,loss,hyperparams,probe,curriculum`

| export, cell (gun within 2° of the nearest enemy, ready) | n | event, se (all / even / odd) | fire-step, se | fired − held, event → fire-step | mean $(\gamma\lambda)^k$ of the hits |
|---|---|---|---|---|---|
| 576 s0 nodecor, side 500, < 100 m | 1 113 | +3.2 / +2.0 / +2.5 | +3.6 / +2.5 / +2.6 | +0.295 → +0.309 | 0.802 |
| 576 s0 decor, side 500, < 100 m | 1 149 | +4.7 / +4.2 / +2.6 | +4.4 / +4.0 / +2.6 | +0.376 → +0.358 | 0.812 |
| 582 s0 born-laid, side 550, < 100 m | 639 | +3.9 / +3.8 / +1.7 | +4.5 / +4.1 / +2.4 | +0.223 → +0.249 | 0.864 |
| 582 s0 born-laid, side 1000, 100–250 m | 490 | +0.8 / +0.8 / +0.4 | +0.8 / +1.1 / +0.1 | +0.035 → +0.033 | 0.739 |

$k$ = decisions of flight of a hit (median 3 / 3 / 2 / 5, p90 9 / 9 / 5 / 9). Within 5°, same order: +3.9 → +3.6,
+4.1 → +3.8, +3.7 → +4.2, +1.1 → +1.3 se.

## The probe's shot export gives a hit to an older shot

`_shots.csv` pairs a landing with the tank's oldest pending shot (`probe.cpp`, first in, first out). A tank fires
every 2 decisions, so a hit lands while older misses still fly. Against a pairing by ballistics (the shot whose
flight matches the range of the enemy the gun was laid on, ± 1 decision; 0.87–0.92 of the hit landings matched),
the export names the same shot for 0.53 / 0.58 / 0.80 / 0.77 of the single-shell hit landings and an older one for
0.35 / 0.30 / 0.16 / 0.09 (nodecor / decor / side 550 / side 1000, n 643 / 568 / 495 / 211). Read with the
export's pairing, the fire-step pay loses credit (+3.2 → +2.8, +4.7 → +3.5, +3.9 → +3.4, +0.8 → +0.7 se): an
artefact, the pay lands before the shot that earned it. Every reading of a hit's `fire_*` columns in `_shots.csv`
carries this error; the per-landing columns (`land_step`, `group_hits`) do not.
`ev=869578f9 on=probe`

2026-12-22, fixed: the tank names each landed shell by its fire rank (`RewardDetail::landed_shells`) and the
probe writes one row per shell with its own shot, `hit` and `miss` (`docs/decisions.md`, row 2026-12-22). Trial
export, 582 s0, side 550, born-laid, 4 episodes: 79 hits, none paired with an older shot, hits per landing
decision equal to the rewards file; 151 of 1 124 shells are overtaken by a younger shell of their tank. The
verdict above was not re-read on an exact export. The harness scripts refuse an export without the `hit` column.

## Limits

- Untrained policy and critic, sides 500–1000: says whether the start signal on the aligned shot changes, not what
  a trained critic does with the pay; the start evaluator's pass did not predict learning on 577.
- The 100–250 m cell has no positive control; no aligned decision beyond 250 m in these exports.
- 0.08–0.13 of the hit landings have no matching shot and keep their pay at the landing.
