# The reward ideas of 2026-12-15 / 16 re-judged at the start of a training (2026-12-16)

**On an untrained policy, the only rewards that credit the flank turn while keeping the aligned shot are aim terms
added to the event reward at a small weight: the nearest-enemy real-trajectory potential at c = 1–3 (turn +20 to +30
se) and the aim income at b = 0.01–0.03 (turn +4.0 to +7.5 se). Every whole dense reward (rounds 1 and 2), the hit pay
handed back to the turn, and A ½ fail the turn. Every shot term, at a weight that changes anything, lowers the
aligned-shot credit; none raises it.**

Plan `2026-12-16_start-evaluator-retest`: every idea judged since 2026-12-15 by the removal test on 570's saves, read
again with the start evaluator (`start_evaluator_validation.md`), on the cells its positive control keeps
(`start_positive_control.md`).

## Setup

- Exports: 576 save_0 (untrained actor and critic), side 500, 200 episodes, `nodecor` / `decor`; event reward
  3 hit + received + death (kill fitted at 0.0, residual 1e-15).
- Advantage: GAE(0.998, 0.95) on r / σ_R with the untrained critic. Cells: aligned shot < 2°, < 100 m; flank turn
  0–60 and 60–100 m (or held).
- Rule written before: a candidate passes iff, on both exports, the aligned shot and its idea's target cells are
  > +2 se on all episodes with both halves > 0. Target: the aligned shot for ideas 1, 2, 3, 10; the two turn cells
  for ideas 4–9. A shot idea that passes only keeps the event reward's credit: event alone passes.
- Each idea's reward is built by its script's `start_rewards`, on `event` where the script used the run's reward;
  idea 1 rebuilt from 570's `save_36_reward_ideas.md`. Script: `.claude/skills/rl-hypothesis/scripts/start_retest.py`
  (14 min for ideas 2–10).

## Credit (se: all episodes / even / odd), nodecor | decor

| idea, candidate | aligned shot | turn 0–60 m | turn 60–100 m | verdict |
|---|---|---|---|---|
| event (known answer) | +3.2 / +2.0 / +2.5 \| +4.6 / +4.1 / +2.6 | −0.8 \| −0.3 | −1.9 \| +0.8 | shot only |
| 1 $f(2q-1)$, whole | −5.5 \| −3.3 | −0.1 \| −0.3 | +1.2 \| −1.9 | fails |
| 1 $aD$, whole | +2.5 / +2.2 / +1.5 \| +2.1 / +2.1 / +0.8 | +0.3 \| −0.4 | −0.5 \| −0.1 | keeps the shot |
| 2 muzzle shot, w 0.05 | +1.8 \| +3.7 | −0.9 \| −0.3 | −1.0 \| −0.3 | fails |
| 2 muzzle shot, w ∞ | −5.5 \| −3.3 | | | fails |
| 3 dense note 2–8 m, w ≤ 0.03 | +2.6 to +3.2 \| +3.6 to +4.6 | ≤ −0.1 \| ≤ −0.1 | | keeps the shot |
| 3 dense note, w ∞ | −0.4 to +0.6 \| −0.9 to +0.4 | | | fails |
| 3 shell cost, A 0.1–0.3, c ≤ 0.05 | +2.5 to +3.1 \| +3.9 to +4.5 | | | keeps the shot |
| 3 shell cost, c ∞ | −3.1 \| −3.2 | | | fails |
| 4 round 1 (held, seconds, who), best turn | | +2.4 / +1.5 / +1.8 \| +1.5 | +1.3 \| +3.8 / +3.3 / +2.1 | all fail |
| 5 round 2 (A–E), best turn | | +1.5 \| +1.0 | +0.7 \| +2.8 / +2.0 / +1.9 | all fail |
| 6 hit pay handed back (A, A flat) | +0.8 \| −0.5 | −0.5 \| −0.1 | −1.5 \| +1.1 | fail |
| 7 A ½ | +2.7 \| +3.7 | −0.7 \| −0.2 | −1.8 \| +1.0 | fails |
| 7 / 8 / 9 event + c F, c = 1 | **+3.5 / +1.6 / +3.3 \| +4.0 / +3.9 / +2.1** | **+20.4 \| +21.1** | **+24.2 \| +25.2** | passes |
| c = 2 | +3.0 / +1.2 / +3.0 \| +2.9 / +3.0 / +1.4 | +24.9 \| +24.9 | +29.0 \| +28.0 | passes |
| c = 3 | +2.5 / +0.8 / +2.7 \| +2.1 / +2.2 / +0.9 | +25.8 \| +25.6 | +30.0 \| +28.2 | passes |
| c = 5 | +2.0 \| +1.2 | +26.0 \| +25.7 | +30.5 \| +28.1 | fails |
| c = 7 (576) | +1.7 \| +0.7 | +26.0 \| +25.7 | +30.6 \| +27.9 | fails |
| 8 event − b $\lvert y_{t+1}\rvert$/180, b 0.01 | +3.0 / +1.9 / +2.3 \| +4.0 / +3.2 / +2.5 | +4.0 \| +4.1 | +4.8 \| +6.3 | passes |
| b 0.03 | +2.1 / +1.6 / +1.2 \| +2.4 / +1.3 / +2.0 | +6.3 \| +5.5 | +7.5 \| +7.4 | passes |
| b ≥ 0.1 | ≤ +0.8 \| | ≈ +7 | ≈ +8 | fail |
| 8 event + b Φ(t+1), b 0.01 | +2.7 / +1.7 / +2.1 \| +3.9 / +3.2 / +2.4 | +3.9 \| +3.7 | +3.8 \| +5.3 | passes |
| 8 event + b Φ(t+1) + c F, b ≥ 0.01 and c ≥ 3 | | | | all fail |
| 10 561 | +3.2 \| +4.6 | | | keeps the shot |
| 10 574 | +0.6 \| +0.8 | | | fails |
| 10 575 | +1.4 \| +2.2 | | | fails |

F = γΦ′(1 − end) − Φ, Φ the nearest-enemy real-trajectory potential (terrain only). Ideas 7 « run+near c », 8 « b 0 c
c » and 9 « reward c » are the same reward. Idea 9's potential in the advantage is not a reward: not read. The fit of
c* in idea 7 (slope of the event return on Φ, refitted per export) gives a weight too small to move the turn.

## Reading

- Established at the start: the aligned shot and the flank turn are both credited only by event + a small aim term.
  The potential's turn credit saturates at c = 1 (+20 se, 4× the oracle income's); from c = 5 it removes the shot.
- Established at the start: no whole dense reward credits the turn; the hit pay handed back to the turn removes the
  shot credit (+0.8 / −0.5).
- No shot term adds aligned-shot credit at the start; whether they charge the shot fired off-axis or at nothing is not
  readable (no `_centre.csv`, the off-axis cell has no positive control).
- Limits: one export per arena, one untrained network; 576's coded potential tracks the replayed one at corr 0.67
  (`start_evaluator_validation.md`); constants fitted on 570 kept where they are part of an idea (idea 4 effective
  range 60 m, idea 5 hit-chance table). No training label yet for c ≤ 3 or for the aim income.

## Potential and real-trajectory income combined, finer grid (2026-12-16)

Asked by the developer (« mesure les différentes configurations des deux, dis-moi lequel est le meilleur »), the flat
income dropped (it ignores the real trajectory and the turret / gun axes). Reward event + b Φ(t+1) + c F, same judge;
b ∈ {0, 0.003, 0.01, 0.02, 0.03}, c ∈ {0, 0.5, …, 3}. Ranking written before: among the candidates that pass, the
largest margin = the lowest all-episodes credit of the aligned shot and the turn cells, worst arena.

| margin (se), worst arena | c 0 | c 0.5 | c 1 | c 1.5 | c 2 | c 2.5 | c 3 |
|---|---|---|---|---|---|---|---|
| b 0 | −0.8 ✗ | **+3.5** | **+3.5** | +3.2 | +2.9 | +2.5 | +2.1 |
| b 0.003 | +0.8 ✗ | +3.4 | +3.4 | +3.2 | +2.9 | +2.4 | +2.1 |
| b 0.01 | +2.7 | +3.0 | +3.1 | +2.9 | +2.7 | +2.3 | +1.9 ✗ |
| b 0.02 | +2.1 | +2.4 | +2.5 | +2.4 | +2.3 | +2.0 ✗ | +1.7 ✗ |
| b 0.03 | +1.6 ✗ | +1.8 ✗ | +1.9 ✗ | +2.0 ✗ | +1.8 ✗ | +1.6 ✗ | +1.4 ✗ |

- The margin is the aligned shot everywhere it passes; the turn is ≥ +12.6 se from c = 0.5 (c 0.5: +12.6, c 1:
  +21.9, c 3: +29.5).
- Best: the potential alone, c = 0.5 (shot +3.5 / +4.5, halves ≥ +1.9; turn +12.6) and c = 1 (shot +3.5 / +4.0,
  halves ≥ +1.6; turn +21.9), tied on the rule. The income never raises the margin at a given c.
- Script: disposable, `start_retest.Judge` on this grid (2 min).

## 576's coded potential rescaled (2026-12-16)

The decor export's own shaping (reward − event, the coded potential at c = 7, decor and wreck clearance included)
scaled by c / 7, same judge, decor export only. Script: disposable (30 s).

| coded c | aligned shot | turn 0–60 m | turn 60–100 m | verdict |
|---|---|---|---|---|
| 0.5 | +4.29 / +3.77 / +2.53 | +13.01 | +15.56 | passes |
| 1 | **+3.70 / +3.00 / +2.32** | **+20.49** | **+22.06** | passes |
| 3 | +1.55 / +0.80 / +1.38 | +25.21 | +24.86 | fails |
| 7 | +0.16 / −0.31 / +0.57 | +25.31 | +24.63 | fails |

- The coded potential agrees with the replayed one at c = 1 (shot +3.70 vs +4.02 se, turn +20.5 vs +21.1); at c = 3
  it fails where the replayed one passed (+1.55 vs +2.1): the decor and wreck clearance cost the shot more.
