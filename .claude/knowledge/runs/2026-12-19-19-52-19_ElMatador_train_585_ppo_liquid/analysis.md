# train_585_ppo_liquid — CSV reading at 252 k (save_9)

**Header.** ppo_liquid, launched 2026-12-19 19:52, last row 2026-12-20 02:04, running, index 252 k,
40.6 k steps/h, 32 tanks. Effective commit `14467c65` (clean tree, no commit after launch: certain).

**What it tests.** vs 584: config identical; one code change, death at empty reserve in training
(`docs/decisions.md` 2026-12-19). CSV `dry` → `starved`. Decision rule is probe-based
(10th shell after 3 s at two consecutive saves; armed aligned p_fire); stop point save_6, passed.
No probe has been run on this run.

**CSV.**

| index | starved | s (s) | fire (shots/s) | hit | kill/ep | frontier |
|---|---|---|---|---|---|---|
| 0–100 k | 0.94 | 8.8 → 5.3 | 0.44 → 0.65 | 0.04 → 0.08 | 0.03 → 0.45 | bin 1 |
| 100–142 k | 0.93 | 5.6 | 0.69 | 0.08 | 0.63 | bin 1 |
| 142–200 k | 0.94 | 6.2 | 0.65 | 0.07 | 0.61 | bin 2 |
| 200–252 k | 0.94 | 8.0 | 0.53 | 0.07 | 0.64 | bin 2 |

- `starved` flat 0.93–0.95 over the whole run: about 93 % of deaths are empty-reserve deaths.
- Lifetime `s` rises 5.6 → 8.0 s from 100–142 k to 200–252 k **at equal spawn bin** (side < 330:
  5.61 → 8.03), while `fire` falls 0.69 → 0.55: not a curriculum effect; within a 16-episode
  window, undecided between restraint and fewer engagements.
- Curriculum slower than 584: bin 2 opens at 142 k (584: 64 k), bin 3 not open at 252 k (584: 126 k).
- Trigger not lost: `fire` ≥ 0.30 throughout (stop rule < 0.1 not met).
- `hit` 0.07 vs 584 0.17–0.22 at frontier 1–2; `kill`, `r` not comparable (584 ended episodes all-dry).
- `ev` dip to −13 at 103 k, recovered by 126 k.

**Diagnosis.** Established: death at empty reserve does not stop tanks from running dry (starved
≈ 0.93 flat, 252 k). Undecided: whether the 10th shell moved past 3 s, and trigger selectivity
(CSV blind; probes needed).

**Options.** (a) probe saves 5–9 side 290 per the decision rule; (b) stop the run (stop point
save_6 passed). Marker: `starved` < 0.85 over two windows would be the first CSV sign of restraint.
